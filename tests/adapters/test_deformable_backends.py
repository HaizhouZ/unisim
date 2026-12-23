"""Shared real-runtime checks for the three finite-element adapters."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from unisim import (
    DeformableMesh,
    DeformableSceneCfg,
    DeformableState,
    assert_deformable_backend_conformance,
    create_deformable_backend,
)
from unisim.backend.isaacsim.dependencies import isaacsim_runtime_available
from unisim.backend.newton.dependencies import newton_dependencies_available


@pytest.fixture(params=["newton", "isaacsim", "libuipc"])
def native_backend(request, tmp_path):
    name = request.param
    if name == "newton":
        if not newton_dependencies_available():
            pytest.skip("Newton optional runtime is unavailable")
        warp = pytest.importorskip("warp")
        if not warp.is_cuda_available():
            pytest.skip("Newton deformable CUDA test requires a GPU")
        options = {"device": "cuda:0"}
    elif name == "isaacsim":
        if not isaacsim_runtime_available():
            pytest.skip("Isaac Sim 5.1 external worker is unavailable")
        options = {"worker_timeout_s": 900.0}
    else:
        if importlib.util.find_spec("uipc") is None:
            pytest.skip("libuipc CUDA Python package is unavailable")
        options = {"workspace": tmp_path}
    return name, options


def test_native_deformable_lifecycle(native_backend):
    engine, options = native_backend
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
    scene = DeformableSceneCfg((solid, shell))
    with create_deformable_backend(engine, scene, 2, 0.01, **options) as backend:
        if engine == "libuipc":
            from uipc import builtin, view

            from unisim.backend.libuipc.fem import build_fem_mesh

            native_shell = build_fem_mesh(backend._uipc, shell)
            radius = view(native_shell.vertices().find(builtin.thickness))
            np.testing.assert_allclose(radius, shell.thickness / 2)
        assert_deformable_backend_conformance(backend)
        backend.reset()
        backend.step(2)
        for mesh in scene.meshes:
            state = backend.get_deformable_state(mesh.name)
            assert (state.positions[..., 2] < mesh.vertices[None, :, 2]).all()
            assert (state.velocities[..., 2] < 0).all()
            np.testing.assert_allclose(state.positions[0], state.positions[1], atol=2e-5)
        # A selected nonuniform nodal velocity produces a real shape change.
        original = backend.get_deformable_state("solid")
        velocities = original.velocities[1:].copy()
        velocities[0, 0, 0] = -0.5
        backend.set_deformable_state(
            {"solid": DeformableState(original.positions[1:], velocities)}, [1]
        )
        backend.step(2)
        state = backend.get_deformable_state("solid")
        lengths = np.linalg.norm(state.positions[:, 1] - state.positions[:, 0], axis=1)
        assert abs(lengths[1] - lengths[0]) > 1e-5
        if engine == "isaacsim":
            # Force physical overlap of two clones. Authored collision groups must
            # isolate them even when spacing no longer separates their meshes.
            backend.reset()
            spacing = max(
                1.0,
                3
                * float(
                    np.ptp(np.concatenate([mesh.vertices for mesh in scene.meshes]), axis=0).max()
                ),
            )
            shifted = {}
            for mesh in scene.meshes:
                state = backend.get_deformable_state(mesh.name)
                shifted[mesh.name] = DeformableState(
                    state.positions[1:] - [spacing, 0.0, 0.0], state.velocities[1:]
                )
            backend.set_deformable_state(shifted, [1])
            backend.step(2)
            for mesh in scene.meshes:
                state = backend.get_deformable_state(mesh.name)
                np.testing.assert_allclose(state.velocities[0], state.velocities[1], atol=1e-3)
        backend.reset()
        backend.step(32)
        # A ground collider must arrest the fall instead of allowing a free body
        # to travel through z=0. Different native contact margins are permitted.
        for mesh in scene.meshes:
            state = backend.get_deformable_state(mesh.name)
            assert state.positions[..., 2].min() > -0.03
            assert state.positions[..., 2].min() < 0.15
