"""Real CUDA libuipc FEM force and device snapshot coverage."""

from __future__ import annotations

import numpy as np
import pytest

from unisim import DeformableMesh, DeformableSceneCfg
from unisim.backend.libuipc.deformable import LibuipcDeformableBackend
from unisim.backend.subprocess_ipc.cuda_ipc import CudaIpcError, get_device_identity


@pytest.fixture
def native_sdk():
    sdk = pytest.importorskip("uipc")
    try:
        get_device_identity(0)
    except CudaIpcError as exc:
        pytest.skip(f"libuipc CUDA runtime requires an available GPU: {exc}")
    return sdk


@pytest.fixture
def backend(tmp_path, native_sdk):
    solid = DeformableMesh(
        "solid",
        np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
        np.array([[0, 1, 2, 3]]),
    )
    shell = DeformableMesh(
        "shell",
        np.array([[0.3, 0, 0.3], [0.4, 0, 0.3], [0.4, 0.1, 0.3], [0.3, 0.1, 0.3]]),
        np.array([[0, 1, 2], [0, 2, 3]]),
        thickness=0.002,
    )
    scene = DeformableSceneCfg((solid, shell), gravity=0.0, ground=False)
    with LibuipcDeformableBackend(scene, 2, 0.01, workspace=tmp_path) as sim:
        yield sim


@pytest.mark.parametrize("name", ["solid", "shell"])
def test_host_nodal_force_selected_rows_persists_and_clears(backend, name):
    start = backend.get_deformable_state(name)
    force = np.zeros_like(start.positions[1:])
    force[..., 0] = 0.1
    backend.set_deformable_nodal_force(name, force, [1])
    backend.step(2)
    loaded = backend.get_deformable_state(name)
    np.testing.assert_allclose(loaded.positions[0], start.positions[0], atol=1e-6)
    np.testing.assert_allclose(loaded.velocities[0], 0, atol=1e-6)
    assert loaded.velocities[1, :, 0].mean() > 1e-3
    backend.step()
    assert backend.get_deformable_state(name).velocities[1, :, 0].mean() > (
        loaded.velocities[1, :, 0].mean()
    )

    # As with generalized force, a reset changes state, not persistent loads.
    backend.reset([1])
    backend.step()
    assert backend.get_deformable_state(name).velocities[1, :, 0].mean() > 1e-3
    backend.set_deformable_nodal_force(name, np.zeros_like(force), [1])
    backend.reset([1])
    backend.step(2)
    cleared = backend.get_deformable_state(name)
    np.testing.assert_allclose(cleared.positions, start.positions, atol=1e-6)
    np.testing.assert_allclose(cleared.velocities, 0, atol=1e-6)


def test_device_snapshots_match_host_order_and_are_independent(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA-enabled Torch is required for libuipc device snapshots")
    for name in backend.get_deformable_names():
        host = backend.get_deformable_state(name)
        force = np.zeros_like(host.positions[1:])
        force[:, :, 0] = 0.1
        backend.set_deformable_nodal_force(name, force, [1])
    backend.step(2)
    for name in backend.get_deformable_names():
        host = backend.get_deformable_state(name)
        state = backend.get_deformable_state_tensor(name)
        for field in ("positions", "velocities"):
            snapshot = state[field]
            assert snapshot.device == torch.device("cuda:0")
            assert snapshot.dtype == torch.float32
            np.testing.assert_allclose(snapshot.cpu().numpy(), getattr(host, field), atol=1e-6)
            snapshot.fill_(42)
        reread = backend.get_deformable_state_tensor(name)
        np.testing.assert_allclose(reread["positions"].cpu().numpy(), host.positions, atol=1e-6)
        np.testing.assert_allclose(reread["velocities"].cpu().numpy(), host.velocities, atol=1e-6)


def test_native_device_buffer_is_vector_strided(backend):
    """Pin the native BufferView ABI independently of optional Torch wheels."""
    warp = pytest.importorskip("warp")
    if not warp.is_cuda_available():
        pytest.skip("CUDA-enabled Warp is required for this BufferView check")
    from uipc.backend import BufferView

    count = backend._fem.accessor.vertex_count()
    for name in backend.get_deformable_names():
        host = backend.get_deformable_state(name)
        force = np.zeros_like(host.positions[1:])
        force[:, :, 0] = 0.1
        backend.set_deformable_nodal_force(name, force, [1])
    backend.step(2)
    for field, method in (
        ("positions", backend._fem.accessor.copy_position_to),
        ("velocities", backend._fem.accessor.copy_velocity_to),
    ):
        values = warp.empty((count, 3), dtype=warp.float64, device="cuda:0")
        warp.synchronize_device(values.device)
        method(BufferView(values.ptr, 0, count, 24, 24, "cuda"))
        warp.synchronize_device(values.device)
        native = values.numpy()
        for name in backend.get_deformable_names():
            host = backend.get_deformable_state(name)
            np.testing.assert_allclose(
                native[backend._fem.indices[name]], getattr(host, field), atol=1e-6
            )


def test_native_affine_fem_contact_transfers_impulse(tmp_path, native_sdk):
    """Exercise the same native engine's two-way contact before articulation import."""
    sdk = native_sdk
    config = sdk.Scene.default_config()
    config["dt"] = 0.01
    config["gravity"] = [[0.0], [0.0], [0.0]]
    scene = sdk.Scene(config)
    vertices = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    elements = np.array([[0, 1, 2, 3]], dtype=np.int32)
    rigid = sdk.geometry.tetmesh(vertices, elements)
    soft = sdk.geometry.tetmesh(vertices + [0.13, 0.0, 0.0], elements)
    for mesh in (rigid, soft):
        sdk.geometry.label_surface(mesh)
        sdk.geometry.label_triangle_orient(mesh)
    sdk.constitution.AffineBodyConstitution().apply_to(rigid, 1e8, 1000.0)
    sdk.constitution.StableNeoHookean().apply_to(
        soft, sdk.constitution.ElasticModuli.youngs_poisson(1e4, 0.3), 1000.0
    )
    scene.objects().create("affine").geometries().create(rigid)
    scene.objects().create("fem").geometries().create(soft)
    engine = sdk.Engine("cuda", str(tmp_path))
    world = sdk.World(engine)
    world.init(scene)
    assert world.is_valid()
    fem = world.features().find(sdk.core.FiniteElementStateAccessorFeature)
    affine = world.features().find(sdk.core.AffineBodyStateAccessorFeature)
    fem_state = fem.create_geometry()
    fem_state.vertices().create(sdk.builtin.position, np.zeros(3))
    velocities = sdk.view(fem_state.vertices().create(sdk.builtin.velocity, np.zeros(3)))
    fem.copy_to(fem_state)
    velocities.reshape(-1, 3)[:] = [-1.0, 0.0, 0.0]
    fem.copy_from(fem_state)
    affine_state = affine.create_geometry()
    rigid_velocity = sdk.view(
        affine_state.instances().create(sdk.builtin.velocity, np.zeros((4, 4)))
    )
    affine.copy_to(affine_state)
    np.testing.assert_allclose(rigid_velocity, 0.0, atol=1e-6)
    for _ in range(8):
        world.advance()
        assert world.is_valid() and engine.frame_stats()["converged"]
    fem.copy_to(fem_state)
    affine.copy_to(affine_state)
    assert velocities.reshape(-1, 3)[:, 0].mean() > -0.9
    assert rigid_velocity[0, 0, 3] < -0.1
