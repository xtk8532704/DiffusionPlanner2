"""Convert a T4Scene window into NumPy inputs for the vehicle Diffusion Planner."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import numpy as np
from t4scene import T4Scene
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore, t4_scene_pb2

from . import _native
from ._native import TrafficLightFuture

__all__ = ["SceneInput", "SceneInputBuilder", "TrafficLightFuture", "window_profile"]


def window_profile() -> Path:
    """Return the installed offline sampling profile for training and evaluation."""
    return Path(__file__).with_name("window.yaml")


class SceneInput(TypedDict):
    tensors: dict[str, np.ndarray]
    selected_track_ids: list[str]
    ego_to_map: np.ndarray


class SceneInputBuilder:
    """Reuse one native map context for windows that share the same immutable geometry."""

    def __init__(
        self, map_data: MapData, *, map_resource: t4_scene_pb2.MapResource | None = None
    ):
        """Use a supplied OSM resource only when it represents this exact geometry."""
        if not isinstance(map_data, MapData):
            raise ValueError("SceneInputBuilder requires loaded Lanelet2 geometry")
        self._geometry = map_data.lanelet_map
        self._resources = MapResourceStore(max_maps=1)
        if map_resource is None:
            map_resource = self._resources.export_map(map_data)
        else:
            if not isinstance(map_resource, t4_scene_pb2.MapResource):
                raise TypeError("map_resource must be a T4Scene MapResource")
            if map_resource.encoding != t4_scene_pb2.MapResource.LANELET2_OSM:
                raise ValueError("map_resource must use LANELET2_OSM encoding")
            self._resources.adopt(map_data, map_resource)
        self._builder = _native.SceneInputBuilder(map_resource.SerializeToString())

    def build(
        self,
        scene: T4Scene,
        *,
        traffic_light_future: TrafficLightFuture = TrafficLightFuture.INFER,
        traffic_light_timeout_s: float = 0.2,
        normalize: bool = True,
        validate: bool = True,
    ) -> SceneInput:
        """Build one window's features. Keep recorded signal futures opt-in."""
        return self.build_batch(
            (scene,),
            traffic_light_future=traffic_light_future,
            traffic_light_timeout_s=traffic_light_timeout_s,
            normalize=normalize,
            validate=validate,
        )[0]

    def build_batch(
        self,
        scenes: Sequence[T4Scene],
        *,
        traffic_light_future: TrafficLightFuture = TrafficLightFuture.INFER,
        traffic_light_timeout_s: float = 0.2,
        normalize: bool = True,
        validate: bool = True,
    ) -> list[SceneInput]:
        """Build windows in input order using this builder's shared map geometry."""
        return self._builder.build_batch(
            [self._observations(scene, validate) for scene in scenes],
            self._encode,
            traffic_light_future,
            traffic_light_timeout_s,
            normalize,
            None,
        )

    def build_training(
        self,
        scene: T4Scene,
        *,
        traffic_light_timeout_s: float = 0.2,
        neighbor_observation_timeout_s: float = 0.3,
        validate: bool = True,
    ) -> SceneInput:
        """Build raw model inputs and recorded 80-step labels in anchor ego coordinates."""
        return self._builder.build_batch(
            [self._observations(scene, validate)],
            self._encode,
            TrafficLightFuture.RECORDED,
            traffic_light_timeout_s,
            False,
            neighbor_observation_timeout_s,
        )[0]

    def _observations(self, scene: T4Scene, validate: bool) -> T4Scene:
        if (
            not isinstance(scene.map, MapData)
            or scene.map.lanelet_map is not self._geometry
        ):
            raise ValueError("Scene must use the builder's Lanelet2 map geometry")
        if not validate:
            return scene
        observations = replace(scene, cameras=None, lidar=None, model_data=None)
        observations.validate()
        return observations

    def _encode(self, scene: T4Scene) -> bytes:
        return (
            replace(scene, cameras=None, lidar=None, model_data=None)
            .to_proto(map_resources=self._resources, validate=False)
            .SerializeToString()
        )
