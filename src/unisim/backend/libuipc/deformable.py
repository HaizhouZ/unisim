"""Standalone soft meshes simulated by libuipc's CUDA finite-element engine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from unisim.backend.deformable import DeformableBackend, DeformableState
from unisim.backend.subprocess_ipc.cuda_ipc import CudaIpcError, get_device_identity
from unisim.scene.deformables import DeformableSceneCfg

from .dependencies import LibuipcDependencyError, load_libuipc_dependencies
from .fem import FemBatch


def make_workspace(workspace: str | Path | None) -> TemporaryDirectory[str]:
    parent = Path(workspace or Path.home() / ".cache" / "unisim" / "libuipc")
    parent.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(prefix="worlds-", dir=parent)


def require_device(device_id: int) -> None:
    if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
        raise ValueError("device_id must be a nonnegative integer")
    try:
        get_device_identity(device_id)
    except CudaIpcError as exc:
        raise LibuipcDependencyError(f"libuipc cannot use CUDA device {device_id}: {exc}") from exc


def make_world(sdk: Any, native_scene: Any, device_id: int, workspace: str) -> tuple[Any, Any]:
    engine_cfg = sdk.Engine.default_config()
    engine_cfg["gpu"]["device"] = device_id
    engine_cfg["extras"]["gui"]["enable"] = False
    engine = sdk.Engine("cuda", workspace, engine_cfg)
    world = sdk.World(engine)
    world.init(native_scene)
    if not world.is_valid():
        raise RuntimeError("libuipc failed to initialize the CUDA world")
    return engine, world


class LibuipcDeformableBackend(DeformableBackend):
    """One CUDA world with collision-isolated native subscenes."""

    backend_type = "libuipc"

    def __init__(
        self,
        scene: DeformableSceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        device_id: int = 0,
        workspace: str | Path | None = None,
    ) -> None:
        super().__init__(scene, num_envs, sim_dt)
        self._uipc = load_libuipc_dependencies()
        require_device(device_id)
        self._device_id = device_id
        self._workspace = make_workspace(workspace)
        self._engine: Any = None
        self._world: Any = None
        self._native_scene: Any = None
        self._fem = FemBatch(self._uipc, scene.meshes, num_envs)
        try:
            self._create_world()
        except BaseException:
            self.close()
            raise

    def _create_world(self) -> None:
        sdk = self._uipc
        config = sdk.Scene.default_config()
        config["dt"] = self.sim_dt
        config["gravity"] = [[0.0], [0.0], [self.scene.gravity]]
        self._native_scene = sdk.Scene(config)
        subscenes = self._native_scene.subscene_tabular()
        shared = subscenes.default_element()
        for row in range(self.num_envs):
            group = subscenes.create(f"env_{row}")
            if self.scene.ground:
                subscenes.insert(shared, group, True)
            self._fem.add_world(self._native_scene, group, row)
        if self.scene.ground:
            floor = sdk.geometry.ground(0.0, np.array([0.0, 0.0, 1.0]))
            self._native_scene.objects().create("__ground").geometries().create(floor)
        self._engine, self._world = make_world(
            sdk, self._native_scene, self._device_id, self._workspace.name
        )
        self._fem.bind(self._world)

    def _read_state(self, name: str) -> DeformableState:
        return self._fem.read(name)

    def get_deformable_state_tensor(self, name: str) -> Mapping[str, Any]:
        """Return independent float32 CUDA snapshots using native D2D copies."""
        with self._lock:
            self._require_open()
            if name not in self._meshes:
                raise KeyError(name)
            try:
                import torch
            except (ImportError, OSError) as exc:
                raise LibuipcDependencyError(
                    "CUDA tensor snapshots require CUDA-enabled Torch in the libuipc environment"
                ) from exc
            if not torch.cuda.is_available() or self._device_id >= torch.cuda.device_count():
                raise LibuipcDependencyError(
                    f"Torch cannot access libuipc CUDA device {self._device_id}"
                )
            device = torch.device(f"cuda:{self._device_id}")
            try:
                self._fem.bind_device(device)
                self._fem.publish_device()
                return {key: value.clone() for key, value in self._fem.device_views(name).items()}
            except BaseException:
                self._faulted = True
                raise

    def set_deformable_nodal_force(
        self, name: str, forces: np.ndarray, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> None:
        """Overwrite persistent host nodal forces in newtons for selected environments."""
        with self._lock:
            self._require_open()
            rows = self._rows(env_ids)
            shape = (len(rows), len(self._meshes[name].vertices), 3)
            values = np.asarray(forces)
            if values.shape != shape or values.dtype.kind not in "fi":
                raise ValueError(f"nodal forces must contain real numbers with shape {shape}")
            values = np.ascontiguousarray(values, dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("nodal forces must be finite float32 values")
            try:
                self._fem.set_force(name, rows, values)
            except BaseException:
                self._faulted = True
                raise

    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None:
        self._fem.write(rows, states)
        if not self._world.is_valid():
            raise RuntimeError("libuipc state commit failed")

    def _advance(self, nsteps: int) -> None:
        for _ in range(nsteps):
            self._world.advance()
            if not self._world.is_valid() or not self._engine.frame_stats()["converged"]:
                raise RuntimeError("libuipc failed to converge a deformable substep")

    def _close_native(self) -> None:
        self._fem.close()
        self._world = self._native_scene = self._engine = None
        self._workspace.cleanup()
