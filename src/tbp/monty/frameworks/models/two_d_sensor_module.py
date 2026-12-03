# Copyright 2025-2026  Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
import quaternion as qt

from tbp.monty.cmp import Message
from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.models.abstract_monty_classes import (
    SensorModule,
)
from tbp.monty.frameworks.models.motor_system_state import (
    AgentState,
    SensorState,
)
from tbp.monty.frameworks.models.sensor_modules import (
    DefaultMessageNoise,
    FeatureChangeFilter,
    MessageNoise,
    NoMessageNoise,
    ObservationProcessor,
    PassthroughPerceptFilter,
    PerceptFilter,
    SnapshotTelemetry,
)
from tbp.monty.frameworks.sensors import SensorID
from tbp.monty.frameworks.utils.edge_detection import (
    EdgeDetector,
    _angle_to_pose_2d,
)
from tbp.monty.frameworks.utils.sensor_processing import (
    arc_length_corrected_displacement,
)
from tbp.monty.frameworks.utils.spatial_arithmetics import (
    TangentFrame,
    normalize,
    project_onto_tangent_plane,
)
from tbp.monty.geometry import SurfacePoseVectors
from tbp.monty.math import DEFAULT_TOLERANCE
from tbp.monty.memento import Memento
from tbp.monty.observations import SensorObservation

logger = logging.getLogger(__name__)


class TwoDSensorModule(SensorModule):
    """Sensor Module that extracts edges and movements on an object's surface.

    Extends the base sensor module to detect edges on an object's surface (e.g.
    edges of a logo on a cup). Every output is in world coordinates:

    - Location: the observed 3D world location, unchanged from the base SM.
    - Displacement: the step since the last observation as it would be on the
      unrolled surface. The 3D step is projected onto the local tangent plane
      and arc-length corrected with the principal curvatures, then rotated
      back to world.
    - Pose vectors: the surface normal, the edge direction and its in-plane
      perpendicular, computed in the tangent frame and rotated to world.
    - Sensor-to-world rotation: the tangent frame (u, v, n) as columns.

    The tangent frame is carried from one observation to the next by parallel
    transport along the surface normals, so the 2D axes stay consistent as the
    sensor moves.
    """

    def __init__(
        self,
        sensor_module_id: str,
        features: list[str],
        save_raw_obs: bool = False,
        pc1_is_pc2_threshold: int = 10,
        is_surface_sm: bool = False,
        edge_detector: EdgeDetector | None = None,
        noise_params: dict[str, Any] | None = None,
        delta_thresholds: dict[str, Any] | None = None,
    ) -> None:
        """Initialize 2D Sensor Module.

        Args:
            sensor_module_id: Name of sensor module.
            features: Which features to extract.
            save_raw_obs: Whether to save raw sensory input for logging.
            pc1_is_pc2_threshold: Maximum difference between pc1 and pc2 to be
                classified as being roughly the same (ignore curvature directions).
                Defaults to 10.
            is_surface_sm: Surface SMs do not require that the central pixel is
                "on object" in order to process the observation (i.e., extract
                features). Defaults to False.
            edge_detector: Feature extractor for edges.
            noise_params: Dictionary of noise amount for each feature.
            delta_thresholds: If given, a FeatureChangeFilter will be used to
                check whether the current state's features are significantly different
                from the previous with tolerances set according to `delta_thresholds`.
                Defaults to None.
        """
        self._observation_processor = ObservationProcessor(
            features=features,
            sensor_module_id=sensor_module_id,
            pc1_is_pc2_threshold=pc1_is_pc2_threshold,
            is_surface_sm=is_surface_sm,
        )
        if noise_params:
            self._message_noise: MessageNoise = DefaultMessageNoise(
                noise_params=noise_params
            )
        else:
            self._message_noise = NoMessageNoise()
        if delta_thresholds:
            self._percept_filter: PerceptFilter = FeatureChangeFilter(
                delta_thresholds=delta_thresholds
            )
        else:
            self._percept_filter = PassthroughPerceptFilter()
        self._snapshot_telemetry = SnapshotTelemetry()

        self._extract_edges = any(
            feature in features for feature in ("edge_strength", "coherence")
        )
        if self._extract_edges and edge_detector is None:
            edge_detector = EdgeDetector()

        self.features = features
        self.processed_obs = []
        self.sensor_module_id = sensor_module_id
        self.save_raw_obs = save_raw_obs
        self.edge_detector = edge_detector
        self.state: SensorState | None = None

        self._previous_3d_location: np.ndarray | None = None
        self._tangent_frame: TangentFrame | None = None

    def reset(self) -> None:
        self._snapshot_telemetry.reset()
        self._percept_filter.reset()
        self.processed_obs = []
        self._previous_3d_location = None
        self._tangent_frame = None

    def update_state(self, agent: AgentState) -> None:
        sensor = agent.sensors[SensorID(self.sensor_module_id)]
        self.state = SensorState(
            position=agent.position
            + qt.rotate_vectors(agent.rotation, sensor.position),
            rotation=agent.rotation * sensor.rotation,
        )

    def state_dict(self) -> Memento:
        state_dict = self._snapshot_telemetry.state_dict()
        state_dict.update(processed_observations=self.processed_obs)
        return state_dict

    def step(
        self,
        ctx: RuntimeContext,
        observation: SensorObservation,
        motor_only_step: bool = False,
    ) -> Message:
        """Turn raw observations into dict of features at location.

        Args:
            ctx: The runtime context.
            observation: Raw observations.
            motor_only_step: If True, mark the resulting Message as not to be
                passed to an LM.

        Returns:
            Message with features and morphological features. Noise may be added.
            The `pass_message` and `process_features_in_lm` flags may be set.
        """
        if self.state and self.save_raw_obs:
            self._snapshot_telemetry.raw_observation(
                observation, self.state.rotation, self.state.position
            )

        observed_state = self._observation_processor.process(observation)

        # Only edges define pose for 2D sensor; reset curvature-based flag.
        observed_state.morphological_features["pose_fully_defined"] = False

        curvature_pose_vectors = None
        true_surface_normal = None
        if observed_state.process_features_in_lm and observed_state.get_on_object():
            # pose_vectors are only present when the patch center is on the object.
            curvature_pose_vectors = observed_state.get_pose_vectors()
            true_surface_normal = observed_state.surface_normal().copy()

            self._update_tangent_frame(true_surface_normal)
            if self._extract_edges:
                observed_state = self._extract_2d_edge(
                    observed_state,
                    observation,
                    true_surface_normal,
                )

        observed_state = self._message_noise(observed_state, rng=ctx.rng)

        if motor_only_step:
            observed_state.pass_message = False

        observed_state = self._update_displacement(
            observed_state, curvature_pose_vectors, true_surface_normal
        )

        # No frame before the first on-object step: send none, not identity.
        if self._tangent_frame is not None:
            observed_state.set_sensor_to_world(self._frame_matrix())

        observed_state = self._percept_filter(observed_state)

        self.processed_obs.append(observed_state.__dict__)

        return observed_state

    def _frame_matrix(self) -> npt.NDArray[np.float64]:
        """Tangent-to-world rotation; its columns are u, v, n in world.

        Returns:
            (3, 3) rotation matrix with the tangent frame's axes as columns.
        """
        return np.column_stack(
            [
                self._tangent_frame.basis_u,
                self._tangent_frame.basis_v,
                self._tangent_frame.normal,
            ]
        )

    def _extract_2d_edge(
        self,
        state: Message,
        observation: SensorObservation,
        surface_normal_3d: np.ndarray,
    ) -> Message:
        """Extract 2D edge-based pose if edge is detected.

        This method attempts to create a fully-defined pose (normal + 2 tangents)
        using edge detection, replacing the standard curvature-based tangents.

        Args:
            state: Message with standard features from ObservationProcessor
            observation: Sensor observation.
            surface_normal_3d: True surface normal from curvature estimation,
                saved before edge detection may overwrite pose_vectors.

        Returns:
            Message with edge-based pose vectors if an edge is detected.
            When no edge is detected, pose vectors are left unchanged and
            `edge_strength`/`coherence` (if listed in features) are set to 0.0.

        Raises:
            RuntimeError: If edge features were requested but no edge detector
                is configured.
        """
        if self.edge_detector is None:
            raise RuntimeError(
                "edge_detector is required when edge_strength or coherence is in "
                "features."
            )

        edge = self.edge_detector(observation)
        edge_detected = edge.has_edge and not (edge.strength and edge.is_geometric_edge)

        if "edge_strength" in self.features:
            state.non_morphological_features["edge_strength"] = (
                edge.strength if edge_detected else 0.0
            )
        if "coherence" in self.features:
            state.non_morphological_features["coherence"] = (
                edge.coherence if edge_detected else 0.0
            )

        if not edge_detected:
            return state

        pose_2d = _angle_to_pose_2d(
            edge.angle,
            observation["cam_to_world"],
            surface_normal=surface_normal_3d,
            tangent_frame=self._tangent_frame,
        )
        # Pose rows from tangent-frame coordinates to world.
        pose_2d = SurfacePoseVectors(pose_2d.value @ self._frame_matrix().T)

        state.morphological_features["pose_vectors"] = pose_2d
        state.morphological_features["pose_fully_defined"] = True
        return state

    def _update_tangent_frame(self, surface_normal_3d: np.ndarray) -> None:
        """Keep the local 2D frame aligned with the current surface normal."""
        surface_normal_3d = normalize(surface_normal_3d)
        if self._tangent_frame is None:
            self._tangent_frame = TangentFrame(surface_normal_3d)
        else:
            self._tangent_frame.transport(surface_normal_3d)

    def _update_displacement(
        self,
        observed_state: Message,
        pose_3d: SurfacePoseVectors | None,
        surface_normal_3d: np.ndarray | None,
    ) -> Message:
        """Set the displacement to the 3D step unrolled onto the tangent plane.

        The 3D step since the previous observation is projected onto the
        tangent plane, arc-length corrected, and rotated back to world. The
        location is left unchanged.

        Args:
            observed_state: Message to update with the displacement.
            pose_3d: Real pose vectors based on 3D object used for
                arc-length correction. If None, chord length is used as-is.
            surface_normal_3d: True surface normal from curvature estimation,
                saved before edge detection may overwrite pose_vectors.

        Returns:
            The updated state with the world-frame displacement.
        """
        if not observed_state.get_on_object():
            observed_state.set_displacement(np.zeros(3))
            return observed_state

        current_3d_location = observed_state.location.copy()

        if self._previous_3d_location is None or surface_normal_3d is None:
            self._previous_3d_location = current_3d_location
            return observed_state

        displacement_3d = current_3d_location - self._previous_3d_location
        d_tan = project_onto_tangent_plane(displacement_3d, surface_normal_3d)

        if np.linalg.norm(d_tan) < DEFAULT_TOLERANCE:
            self._previous_3d_location = current_3d_location
            observed_state.set_displacement(np.zeros(3))
            return observed_state

        du = np.dot(d_tan, self._tangent_frame.basis_u)
        dv = np.dot(d_tan, self._tangent_frame.basis_v)

        principal_curvatures = observed_state.get_feature_by_name(
            "principal_curvatures"
        )

        if principal_curvatures is not None and pose_3d is not None:
            du, dv = arc_length_corrected_displacement(
                du,
                dv,
                self._tangent_frame.basis_u,
                self._tangent_frame.basis_v,
                principal_curvatures,
                pose_3d,
            )

        self._previous_3d_location = current_3d_location
        # The arc-corrected tangent step, in world.
        observed_state.set_displacement(self._frame_matrix() @ np.array([du, dv, 0.0]))
        return observed_state
