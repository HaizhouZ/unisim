"""Soft meshes simulated by libuipc's CUDA finite-element engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from unisim.backend.deformable import DeformableBackend, DeformableState
from unisim.backend.subprocess_ipc.cuda_ipc import CudaIpcError, get_device_identity
from unisim.errors import OptionalDependencyError
from unisim.scene.deformables import DeformableSceneCfg


@dataclass
class _World:
    engine: Any
    world: Any
    scene: Any
    accessor: Any
    geometry: Any
    positions: Any
    velocities: Any
    slices: dict[str, slice]


class LibuipcDeformableBackend(DeformableBackend):
    """Independent CUDA worlds with explicit finite-element host state access."""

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
        if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
            raise ValueError("device_id must be a nonnegative integer")
        try:
            import uipc
            import uipc.constitution
            import uipc.core
            import uipc.geometry
            from uipc.core import FiniteElementStateAccessorFeature
        except (ImportError, OSError) as exc:
            raise OptionalDependencyError(
                "libuipc requires its CUDA-enabled Python package 'uipc' with "
                "FiniteElementStateAccessorFeature; install the libuipc runtime"
            ) from exc
        try:
            get_device_identity(device_id)
        except CudaIpcError as exc:
            raise OptionalDependencyError(
                f"libuipc cannot use CUDA device {device_id}: {exc}"
            ) from exc
        self._uipc = uipc
        self._feature_type = FiniteElementStateAccessorFeature
        parent = Path(workspace or Path.home() / ".cache" / "unisim" / "libuipc")
        parent.mkdir(parents=True, exist_ok=True)
        self._workspace = TemporaryDirectory(prefix="worlds-", dir=parent)
        self._worlds: list[_World] = []
        try:
            for row in range(num_envs):
                self._worlds.append(self._create_world(row, device_id))
        except BaseException:
            self.close()
            raise

    def _create_world(self, row: int, device_id: int) -> _World:
        sdk = self._uipc
        geo = sdk.geometry
        material = sdk.constitution
        config = sdk.Scene.default_config()
        config["dt"] = self.sim_dt
        config["gravity"] = [[0.0], [0.0], [self.scene.gravity]]
        native_scene = sdk.Scene(config)
        slots = {}
        for mesh in self.scene.meshes:
            vertices = mesh.vertices.astype(np.float64)
            if mesh.is_volume:
                native = geo.tetmesh(vertices, mesh.elements)
                geo.label_surface(native)
                geo.label_triangle_orient(native)
                material.StableNeoHookean().apply_to(
                    native,
                    material.ElasticModuli.youngs_poisson(mesh.youngs_modulus, mesh.poisson_ratio),
                    mesh.density,
                )
            else:
                native = geo.trimesh(vertices, mesh.elements)
                geo.label_surface(native)
                material.NeoHookeanShell().apply_to(
                    native,
                    material.ElasticModuli2D.youngs_poisson(
                        mesh.youngs_modulus, mesh.poisson_ratio
                    ),
                    mesh.density,
                    mesh.thickness,
                )
                material.DiscreteShellBending().apply_to(
                    native, mesh.youngs_modulus, mesh.poisson_ratio
                )
            slots[mesh.name], _ = (
                native_scene.objects().create(mesh.name).geometries().create(native)
            )
        if self.scene.ground:
            floor = geo.ground(0.0, np.array([0.0, 0.0, 1.0]))
            native_scene.objects().create("__ground").geometries().create(floor)
        engine_cfg = sdk.Engine.default_config()
        engine_cfg["gpu"]["device"] = device_id
        engine_cfg["extras"]["gui"]["enable"] = False
        engine = sdk.Engine("cuda", str(Path(self._workspace.name) / str(row)), engine_cfg)
        world = sdk.World(engine)
        world.init(native_scene)
        if not world.is_valid():
            raise RuntimeError("libuipc failed to initialize a deformable world")
        accessor = world.features().find(self._feature_type)
        if accessor is None:
            raise RuntimeError("libuipc did not expose finite-element nodal state access")
        state = accessor.create_geometry()
        attrs = state.vertices()
        positions = attrs.create(sdk.builtin.position, np.zeros(3, dtype=np.float64))
        velocities = attrs.create(sdk.builtin.velocity, np.zeros(3, dtype=np.float64))
        accessor.copy_to(state)
        slices = {}
        for mesh in self.scene.meshes:
            meta = slots[mesh.name].geometry().meta()
            dof_offset = int(np.asarray(sdk.view(meta.find(sdk.builtin.dof_offset))).item())
            if dof_offset < 0 or dof_offset % 3:
                raise RuntimeError(f"libuipc returned an invalid DOF offset for {mesh.name!r}")
            start = dof_offset // 3
            part = slice(start, start + len(mesh.vertices))
            slices[mesh.name] = part
            if not np.allclose(sdk.view(positions).reshape(-1, 3)[part], mesh.vertices):
                raise RuntimeError(f"libuipc did not preserve nodal ordering for {mesh.name!r}")
        return _World(engine, world, native_scene, accessor, state, positions, velocities, slices)

    def _read_state(self, name: str) -> DeformableState:
        positions, velocities = [], []
        for native in self._worlds:
            native.accessor.copy_to(native.geometry)
            part = native.slices[name]
            positions.append(self._uipc.view(native.positions).reshape(-1, 3)[part].copy())
            velocities.append(self._uipc.view(native.velocities).reshape(-1, 3)[part].copy())
        return DeformableState(
            np.asarray(positions, dtype=np.float32), np.asarray(velocities, dtype=np.float32)
        )

    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None:
        for index, row in enumerate(rows):
            native = self._worlds[int(row)]
            native.accessor.copy_to(native.geometry)
            positions = self._uipc.view(native.positions).reshape(-1, 3)
            velocities = self._uipc.view(native.velocities).reshape(-1, 3)
            for name, state in states.items():
                part = native.slices[name]
                positions[part] = state.positions[index]
                velocities[part] = state.velocities[index]
            native.accessor.copy_from(native.geometry)
            if not native.world.is_valid():
                raise RuntimeError(f"libuipc state commit failed in environment {row}")

    def _advance(self, nsteps: int) -> None:
        for native in self._worlds:
            for _ in range(nsteps):
                native.world.advance()
                if not native.world.is_valid() or not native.engine.frame_stats()["converged"]:
                    raise RuntimeError("libuipc failed to converge a deformable substep")

    def _close_native(self) -> None:
        self._worlds.clear()
        self._workspace.cleanup()
