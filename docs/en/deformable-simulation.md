# Deformable simulation

[English](deformable-simulation.md) | [中文](../zh/deformable-simulation.md)

UniSim provides a finite-element scene contract for meshes simulated by Newton VBD, Isaac Sim PhysX, or libuipc. Use `create_deformable_backend()` for deformable scenes, or pass `DeformableSceneCfg` to the standard `create_backend()` factory. Both return the `DeformableBackend` contract. A coupled articulation/deformable scene is currently unsupported by the portable finite-element contract.

## Construct and step a scene

```python
import numpy as np
from unisim import DeformableMesh, DeformableSceneCfg, create_deformable_backend

solid = DeformableMesh(
    name="solid",
    vertices=np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
    elements=np.array([[0, 1, 2, 3]]),
    youngs_modulus=1e4,
    poisson_ratio=0.3,
    density=1000.0,
)
scene = DeformableSceneCfg(meshes=(solid,), gravity=-9.81, ground=True)
with create_deformable_backend("newton", scene, num_envs=2, sim_dt=0.01, device="cuda:0") as sim:
    sim.step(2)
    state = sim.get_deformable_state("solid")
    sim.reset([1])
```

Each mesh declares immutable vertices in metres, integer triangle or tetrahedron connectivity, Young's modulus in pascals, Poisson's ratio in `[0, 0.5)`, and mass density in kg/m³. Triangle shells additionally require full material `thickness` in metres. All tetrahedra must have positive signed volume. The declared vertex ordering is the public nodal ordering. Gravity acts along the Z axis, and the optional ground plane is at Z=0.

`get_deformable_state(name)` returns independent, float32 NumPy positions and velocities, both shaped `(num_envs, num_vertices, 3)`. State is measured in environment-local world coordinates (metres and metres/second). There are no clone offsets in the public state.

`set_deformable_state({name: DeformableState(positions, velocities)}, env_ids)` writes selected rows in the supplied selector order. Omit `env_ids` for all environments. Multiple object writes are validated in full before native submission. A failure during the native submission faults the backend. `reset(env_ids)` restores all declared meshes to their rest positions with zero nodal velocities. Readback after a successful reset is authoritative without an extra physics step.

## Runtime profiles

| Runtime | Setup | Simulation and data plane |
|---|---|---|
| Newton 1.5.1 | `uv sync --extra newton`; explicit `device="cuda:0"` or process binding | One VBD model with native world grouping; explicit Warp-to-host nodal snapshots |
| Isaac Sim 5.1 | Dedicated Python 3.11 Isaac Sim/IsaacLab runtime discovered by `UNISIM_ISAACSIM_PYTHON` or `UNISIM_ISAACSIM_HOME` | Experimental PhysX beta volume and surface deformables; one external Kit worker, packed host shared-memory state |
| libuipc | Install the CUDA-enabled `pyuipc` Python distribution (import `uipc`) in the host environment; `libuipc` is an empty UniSim extra | Native stable Neo-Hookean tetrahedra, Neo-Hookean shells and discrete shell bending; one CUDA world with native collision-isolated subscenes, finite-element state accessor |

Newton accepts `iterations`, `contact_radius` and `contact_margin` on its deformable factory path. The contact radius defaults to 0.001 m and the collision search margin defaults to 0.05 m. Choose a margin large enough for expected displacement per step and at least twice the radius. The native stiffness and damping defaults govern contact response. libuipc accepts `device_id` and `workspace`; it creates an owned working directory below the supplied workspace or `~/.cache/unisim/libuipc` and removes it at close. Isaac Sim accepts `device_id`, `python` and `worker_timeout_s`.

`DEFORMABLE_BACKEND_SPECS` lists the SDK-free identities. `get_deformable_capabilities(name)` returns feature declarations for volume, shell, host state, selected reset and the native material model. Pass `SemanticRequirements(profile="deformable", features=(...))` to either factory for SDK-free feature preflight. Different constitutive laws, solver tolerances and contact models produce different trajectories even for the same material parameters. The material declaration is approximate. Tensor aliases, vertex forces, articulated coupling, and render projections are currently outside this portable lifecycle.

## Verification

`assert_deformable_backend_conformance(backend)` exercises named mesh ordering, state shapes, selected state writes, independent host snapshots, and reset isolation. The runtime-gated test `tests/adapters/test_deformable_backends.py` also exercises falling, deformation from nonuniform vertex velocity, and ground contact with the real solvers. Run that test in each optional runtime environment; the base suite exercises SDK-free contract validation and does not install engine SDKs. The Isaac Sim source integration and worker IPC are covered independently of the SDK. The real-solver test passed locally on an NVIDIA RTX 4090 with Newton 1.5.1, Isaac Sim 5.1.0 / IsaacLab 2.3.0, and pyuipc 1.0.1, including the Isaac clone-overlap isolation check.
