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
from unisim.scene.deformables import DeformableMesh, DeformableSceneCfg


@dataclass
class _StateBinding:
    geometry: Any
    positions: np.ndarray
    velocities: np.ndarray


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
        self._engine: Any = None
        self._world: Any = None
        self._native_scene: Any = None
        self._accessor: Any = None
        self._all_state: _StateBinding | None = None
        self._patches: dict[str, list[_StateBinding]] = {}
        self._indices: dict[str, np.ndarray] = {}
        try:
            self._create_world(device_id)
        except BaseException:
            self.close()
            raise

    def _build_mesh(self, mesh: DeformableMesh) -> Any:
        geo = self._uipc.geometry
        material = self._uipc.constitution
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
                material.ElasticModuli2D.youngs_poisson(mesh.youngs_modulus, mesh.poisson_ratio),
                mesh.density,
                mesh.thickness,
            )
            material.DiscreteShellBending().apply_to(
                native, mesh.youngs_modulus, mesh.poisson_ratio
            )
        return native

    def _bind_state(self, offset: int, count: int) -> _StateBinding:
        sdk = self._uipc
        state = self._accessor.create_geometry(offset, count)
        attrs = state.vertices()
        positions = attrs.create(sdk.builtin.position, np.zeros(3, dtype=np.float64))
        velocities = attrs.create(sdk.builtin.velocity, np.zeros(3, dtype=np.float64))
        return _StateBinding(
            state, sdk.view(positions).reshape(-1, 3), sdk.view(velocities).reshape(-1, 3)
        )

    def _create_world(self, device_id: int) -> None:
        sdk = self._uipc
        config = sdk.Scene.default_config()
        config["dt"] = self.sim_dt
        config["gravity"] = [[0.0], [0.0], [self.scene.gravity]]
        self._native_scene = sdk.Scene(config)
        subscenes = self._native_scene.subscene_tabular()
        shared = subscenes.default_element()
        slots: dict[str, list[Any]] = {mesh.name: [] for mesh in self.scene.meshes}
        templates = {mesh.name: self._build_mesh(mesh) for mesh in self.scene.meshes}
        for row in range(self.num_envs):
            group = subscenes.create(f"env_{row}")
            if self.scene.ground:
                subscenes.insert(shared, group, True)
            # Distinct subscene IDs disable cross-environment collision even
            # when objects have identical coordinates in different environments.
            for mesh in self.scene.meshes:
                native = templates[mesh.name].copy()
                group.apply_to(native)
                obj = self._native_scene.objects().create(f"env_{row}/{mesh.name}")
                slot, _ = obj.geometries().create(native)
                slots[mesh.name].append(slot)
        if self.scene.ground:
            floor = sdk.geometry.ground(0.0, np.array([0.0, 0.0, 1.0]))
            self._native_scene.objects().create("__ground").geometries().create(floor)
        engine_cfg = sdk.Engine.default_config()
        engine_cfg["gpu"]["device"] = device_id
        engine_cfg["extras"]["gui"]["enable"] = False
        self._engine = sdk.Engine("cuda", self._workspace.name, engine_cfg)
        self._world = sdk.World(self._engine)
        self._world.init(self._native_scene)
        if not self._world.is_valid():
            raise RuntimeError("libuipc failed to initialize a deformable world")
        self._accessor = self._world.features().find(self._feature_type)
        if self._accessor is None:
            raise RuntimeError("libuipc did not expose finite-element nodal state access")
        vertex_count = sum(len(mesh.vertices) for mesh in self.scene.meshes) * self.num_envs
        if self._accessor.vertex_count() != vertex_count:
            raise RuntimeError("libuipc changed the total deformable vertex count")
        self._all_state = self._bind_state(0, vertex_count)
        self._accessor.copy_to(self._all_state.geometry)
        for mesh in self.scene.meshes:
            self._patches[mesh.name] = []
            indices = []
            for slot in slots[mesh.name]:
                meta = slot.geometry().meta()
                dof_offset = int(np.asarray(sdk.view(meta.find(sdk.builtin.dof_offset))).item())
                if dof_offset < 0 or dof_offset % 3:
                    raise RuntimeError(f"libuipc returned an invalid DOF offset for {mesh.name!r}")
                start = dof_offset // 3
                part = np.arange(start, start + len(mesh.vertices), dtype=np.int64)
                if not np.allclose(self._all_state.positions[part], mesh.vertices):
                    raise RuntimeError(f"libuipc changed the nodal ordering of {mesh.name!r}")
                indices.append(part)
                self._patches[mesh.name].append(self._bind_state(start, len(mesh.vertices)))
            self._indices[mesh.name] = np.stack(indices)
        addresses = np.concatenate([indices.ravel() for indices in self._indices.values()])
        if not np.array_equal(np.sort(addresses), np.arange(vertex_count)):
            raise RuntimeError("libuipc returned overlapping or incomplete vertex ranges")

    def _read_state(self, name: str) -> DeformableState:
        assert self._all_state is not None
        self._accessor.copy_to(self._all_state.geometry)
        indices = self._indices[name]
        return DeformableState(
            self._all_state.positions[indices].astype(np.float32),
            self._all_state.velocities[indices].astype(np.float32),
        )

    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None:
        for name, state in states.items():
            for index, row in enumerate(rows):
                patch = self._patches[name][int(row)]
                patch.positions[:] = state.positions[index]
                patch.velocities[:] = state.velocities[index]
                self._accessor.copy_from(patch.geometry)
        if not self._world.is_valid():
            raise RuntimeError("libuipc state commit failed")

    def _advance(self, nsteps: int) -> None:
        for _ in range(nsteps):
            self._world.advance()
            if not self._world.is_valid() or not self._engine.frame_stats()["converged"]:
                raise RuntimeError("libuipc failed to converge a deformable substep")

    def _close_native(self) -> None:
        self._patches.clear()
        self._all_state = None
        self._accessor = self._world = self._native_scene = self._engine = None
        self._workspace.cleanup()
