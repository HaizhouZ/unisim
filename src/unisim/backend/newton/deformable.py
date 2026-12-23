"""Newton VBD adapter for triangle shells and tetrahedral solids."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from unisim.backend.deformable import DeformableBackend, DeformableState
from unisim.scene.deformables import DeformableSceneCfg, _positive

from .dependencies import load_newton_dependencies
from .runtime import get_bound_newton_process_device


class NewtonDeformableBackend(DeformableBackend):
    """Replicated Newton worlds integrated together by SolverVBD."""

    backend_type = "newton"

    def __init__(
        self,
        scene: DeformableSceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        device: str | None = None,
        iterations: int = 10,
        contact_radius: float = 0.001,
        contact_margin: float = 0.05,
    ) -> None:
        super().__init__(scene, num_envs, sim_dt)
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
            raise ValueError("iterations must be a positive integer")
        radius = _positive(contact_radius, "contact_radius")
        margin = _positive(contact_margin, "contact_margin")
        if margin < 2 * radius:
            raise ValueError("contact_margin must cover twice contact_radius")
        self._deps = load_newton_dependencies()
        newton, wp = self._deps.newton, self._deps.warp
        selected = device or get_bound_newton_process_device()
        if selected is None:
            raise ValueError("newton deformables require explicit device placement")
        self._device = wp.get_device(selected)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, scene.gravity))
        if scene.ground:
            builder.add_ground_plane()
        indices: dict[str, list[np.ndarray]] = {mesh.name: [] for mesh in scene.meshes}
        for row in range(num_envs):
            builder.begin_world(label=f"env_{row}")
            for mesh in scene.meshes:
                start = builder.particle_count
                mu, lam = mesh.lame_parameters
                arguments = dict(
                    pos=wp.vec3(0.0),
                    rot=wp.quat_identity(),
                    vel=wp.vec3(0.0),
                    scale=1.0,
                    vertices=mesh.vertices.tolist(),
                    indices=mesh.elements.ravel().tolist(),
                    label=mesh.name,
                    particle_radius=radius,
                )
                if mesh.is_volume:
                    builder.add_soft_mesh(
                        **arguments,
                        density=mesh.density,
                        k_mu=mu,
                        k_lambda=lam,
                    )
                else:
                    assert mesh.thickness is not None
                    # Plane-stress membrane moduli integrated through thickness.
                    thickness = mesh.thickness
                    plane_lambda = (
                        mesh.youngs_modulus * mesh.poisson_ratio / (1 - mesh.poisson_ratio**2)
                    )
                    builder.add_cloth_mesh(
                        **arguments,
                        density=mesh.density * thickness,
                        tri_ke=mu * thickness,
                        tri_ka=plane_lambda * thickness,
                        edge_ke=mesh.youngs_modulus
                        * thickness**3
                        / (12 * (1 - mesh.poisson_ratio**2)),
                    )
                end = builder.particle_count
                if end - start != len(mesh.vertices):
                    raise RuntimeError(f"Newton changed the vertex count of {mesh.name!r}")
                indices[mesh.name].append(np.arange(start, end, dtype=np.int64))
            builder.end_world()
        builder.color(include_bending=True)
        self._indices = {name: np.stack(parts) for name, parts in indices.items()}
        self._model: Any = builder.finalize(device=self._device)
        self._pipeline: Any = newton.CollisionPipeline(self._model, soft_contact_margin=margin)
        self._contacts: Any = self._pipeline.contacts()
        self._solver: Any = newton.solvers.SolverVBD(
            self._model,
            iterations=iterations,
            particle_enable_self_contact=True,
            particle_self_contact_radius=2 * radius,
            particle_self_contact_margin=margin,
        )
        self._state: Any = self._model.state()
        self._out: Any = self._model.state()
        self._control: Any = self._model.control()
        for mesh in scene.meshes:
            initial = self._read_state(mesh.name)
            if not np.allclose(initial.positions, mesh.vertices[None, :, :]):
                raise RuntimeError(f"Newton changed the vertex order of {mesh.name!r}")

    def _read_state(self, name: str) -> DeformableState:
        indices = self._indices[name]
        return DeformableState(
            self._state.particle_q.numpy()[indices], self._state.particle_qd.numpy()[indices]
        )

    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None:
        wp = self._deps.warp
        positions = self._state.particle_q.numpy()
        velocities = self._state.particle_qd.numpy()
        for name, state in states.items():
            indices = self._indices[name][rows]
            positions[indices] = state.positions
            velocities[indices] = state.velocities
        self._state.particle_q.assign(positions)
        self._state.particle_qd.assign(velocities)
        self._out.particle_q.assign(positions)
        self._out.particle_qd.assign(velocities)
        mask = np.zeros(self.num_envs + 1, dtype=bool)
        mask[rows] = True
        world_mask = wp.array(mask, dtype=wp.bool, device=self._device)
        self._solver.reset(self._state, world_mask=world_mask, flags=0)
        self._pipeline.reset_contact_matching(world_mask)
        self._solver.rebuild_bvh(self._state)

    def _advance(self, nsteps: int) -> None:
        for _ in range(nsteps):
            self._state.clear_forces()
            self._pipeline.collide(self._state, self._contacts)
            self._solver.step(self._state, self._out, self._control, self._contacts, self.sim_dt)
            self._state, self._out = self._out, self._state
        self._deps.warp.synchronize_device(self._device)

    def _close_native(self) -> None:
        self._contacts = self._pipeline = self._solver = None
        self._state = self._out = self._control = self._model = None
