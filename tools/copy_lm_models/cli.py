# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
r"""Expand a pretrained checkpoint to more LMs by copying LMs' object models.

Training several identical LMs separately (e.g., the seven 2D LMs of a
hexagonal sensor array) takes a long time and gives near-identical models.
This tool builds the larger checkpoint directly: each LM of the new checkpoint
gets a copy of one LM of the source checkpoint.

IDs must follow the convention of the configs, where sensor `patch_k` feeds
`learning_module_k`, one SM per LM, and any SMs without an LM (e.g.,
`view_finder`) come last. When source LM `i` becomes new LM `j`, its sensor
input channel `patch_i` is renamed to `patch_j`. Input channels from other LMs
(`learning_module_c`) are kept as they are, which requires LM `c` to keep its
index.

The connectivity matrices stored in the checkpoint are replaced with those of
the target connectivity config. Monty only loads the LMs from a checkpoint, but
this keeps the checkpoint consistent with the model it is for.

Example, for the hex cows_small configs, voting and no_voting (LM 0: 3D child,
LMs 1-7: 2D children, LM 8: parent):

    V16=$MONTY_MODELS/pretrained_compositional_objects_v16
    CONNECTIVITY=src/tbp/monty/conf/monty/connectivity
    uv run python -m tools.copy_lm_models.cli \
        --src $V16/supervised_pre_training_cows_small_2d_children/pretrained \
        --dst $V16/supervised_pre_training_cows_small_2d_children_hex7/pretrained \
        --lm-sources 0 1 1 1 1 1 1 1 2 \
        --connectivity $CONNECTIVITY/9lm_9sm_heterarchy_hex_voting.yaml
"""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import OmegaConf

SENSOR_CHANNEL = re.compile(r"patch_(\d+)")
LM_CHANNEL = re.compile(r"learning_module_(\d+)")
MATRIX_KEYS = ("sm_to_lm_matrix", "lm_to_lm_matrix", "lm_to_lm_vote_matrix")


def checkpoint_file(path: Path) -> Path:
    """Return the `model.pt` file for a checkpoint file or directory path.

    Args:
        path: Either a `model.pt` file or the directory containing it, as
            accepted by `model_name_or_path`.

    Returns:
        The path of the `model.pt` file.
    """
    return path if path.name == "model.pt" else path / "model.pt"


def rename_channel(
    channel: str, src_lm: int, dst_lm: int, lm_sources: list[int]
) -> str:
    """Rename one input channel of source LM `src_lm` for new LM `dst_lm`.

    Args:
        channel: The input channel, i.e., the sender ID of the LM's inputs.
        src_lm: Index of the LM in the source checkpoint.
        dst_lm: Index of the LM in the new checkpoint.
        lm_sources: For each new LM, the index of its source LM.

    Returns:
        The channel name for the new LM.

    Raises:
        ValueError: If the channel doesn't follow the naming convention, or it
            is an input from an LM that changes index.
    """
    if match := SENSOR_CHANNEL.fullmatch(channel):
        if int(match.group(1)) != src_lm:
            raise ValueError(
                f"LM {src_lm} has input channel {channel!r}; expected "
                f"'patch_{src_lm}' (sensor patch_k must feed learning_module_k)."
            )
        return f"patch_{dst_lm}"
    if match := LM_CHANNEL.fullmatch(channel):
        child = int(match.group(1))
        if child >= len(lm_sources) or lm_sources[child] != child:
            raise ValueError(
                f"LM {src_lm} has input channel {channel!r}, but LM {child} "
                "doesn't keep its index in the new checkpoint."
            )
        return channel
    raise ValueError(
        f"LM {src_lm} has an input channel with an unknown ID: {channel!r}"
    )


def copy_lm(
    lm_state: dict[str, Any], src_lm: int, dst_lm: int, lm_sources: list[int]
) -> dict[str, Any]:
    """Deep-copy one LM's state, renaming the input channels of its models.

    Args:
        lm_state: The source LM's state dict.
        src_lm: Index of the LM in the source checkpoint.
        dst_lm: Index of the LM in the new checkpoint.
        lm_sources: For each new LM, the index of its source LM.

    Returns:
        The new LM's state dict. It shares no objects with `lm_state`.
    """
    new_state = copy.deepcopy(lm_state)
    new_state["graph_memory"] = {
        graph_id: {
            rename_channel(channel, src_lm, dst_lm, lm_sources): model
            for channel, model in channels.items()
        }
        for graph_id, channels in new_state["graph_memory"].items()
    }
    return new_state


def expand_checkpoint(
    checkpoint: dict[str, Any],
    lm_sources: list[int],
    connectivity: dict[str, Any],
) -> dict[str, Any]:
    """Build the new checkpoint.

    Args:
        checkpoint: The source checkpoint, as saved by `MontyBase.state_dict`.
        lm_sources: For each new LM, the index of its source LM.
        connectivity: The target connectivity config, with `sm_to_lm_matrix`,
            `lm_to_lm_matrix` and `lm_to_lm_vote_matrix`.

    Returns:
        The new checkpoint.

    Raises:
        ValueError: If the source or the target doesn't have one SM per LM with
            SM `k` feeding LM `k`, if a source index is out of range, or if the
            connectivity doesn't match the number of new LMs.
    """
    old_lms = checkpoint["lm_dict"]
    n_old, n_new = len(old_lms), len(lm_sources)
    if sorted(old_lms) != list(range(n_old)):
        raise ValueError(f"Source LM keys are not 0..{n_old - 1}: {list(old_lms)}")
    if bad := [i for i in lm_sources if not 0 <= i < n_old]:
        raise ValueError(f"Source LM indices out of range 0..{n_old - 1}: {bad}")
    if checkpoint["sm_to_lm_matrix"] != [[i] for i in range(n_old)]:
        raise ValueError(
            "Source must connect SM k to LM k only; got sm_to_lm_matrix="
            f"{checkpoint['sm_to_lm_matrix']}"
        )
    if connectivity["sm_to_lm_matrix"] != [[j] for j in range(n_new)]:
        raise ValueError(
            "Target must connect SM k to LM k only; got sm_to_lm_matrix="
            f"{connectivity['sm_to_lm_matrix']}"
        )
    for key in ("lm_to_lm_matrix", "lm_to_lm_vote_matrix"):
        matrix = connectivity[key]
        if matrix is not None and len(matrix) != n_new:
            raise ValueError(f"{key} has {len(matrix)} rows, expected {n_new}.")

    # SMs follow their LMs. SMs that feed no LM (e.g., view_finder) come last
    # and are kept in order.
    old_sms = checkpoint["sm_dict"]
    sm_sources = list(lm_sources) + list(range(n_old, len(old_sms)))

    new_checkpoint = dict(checkpoint)
    new_checkpoint["lm_dict"] = {
        j: copy_lm(old_lms[i], i, j, lm_sources) for j, i in enumerate(lm_sources)
    }
    new_checkpoint["sm_dict"] = {
        j: copy.deepcopy(old_sms[i]) for j, i in enumerate(sm_sources)
    }
    for key in MATRIX_KEYS:
        new_checkpoint[key] = copy.deepcopy(connectivity[key])
    return new_checkpoint


def describe(checkpoint: dict[str, Any]) -> str:
    """Summarize each LM's objects and input channels.

    Returns:
        One line per LM.
    """
    lines = []
    for i, lm in checkpoint["lm_dict"].items():
        graphs = lm["graph_memory"]
        channels = sorted({c for channels in graphs.values() for c in channels})
        lines.append(f"  LM {i}: {len(graphs)} objects, input channels {channels}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--src", type=Path, required=True, help="source model.pt or its directory"
    )
    parser.add_argument(
        "--dst", type=Path, required=True, help="new model.pt or its directory"
    )
    parser.add_argument(
        "--lm-sources",
        type=int,
        nargs="+",
        required=True,
        help="for each new LM, in order, the index of the source LM to copy",
    )
    parser.add_argument(
        "--connectivity",
        type=Path,
        required=True,
        help="target connectivity config (conf/monty/connectivity/*.yaml)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing new checkpoint"
    )
    args = parser.parse_args()

    src = checkpoint_file(args.src.expanduser())
    dst = checkpoint_file(args.dst.expanduser())
    if dst.exists() and not args.overwrite:
        parser.error(f"{dst} exists; pass --overwrite to replace it")

    checkpoint = torch.load(src, weights_only=False)
    connectivity = cast(
        "dict[str, Any]", OmegaConf.to_container(OmegaConf.load(args.connectivity))
    )
    new_checkpoint = expand_checkpoint(checkpoint, args.lm_sources, connectivity)

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_checkpoint, dst)
    print(f"source {src}:\n{describe(checkpoint)}")
    print(f"wrote {dst}:\n{describe(new_checkpoint)}")


if __name__ == "__main__":
    main()
