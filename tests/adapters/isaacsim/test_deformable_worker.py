"""SDK-free host IPC tests for the dedicated deformable worker."""

import subprocess
import sys
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import pytest

from unisim import DeformableMesh, DeformableSceneCfg, DeformableState, create_deformable_backend
from unisim.backend.isaacsim import deformable
from unisim.backend.isaacsim.dependencies import IsaacSimRuntime
from unisim.errors import OptionalDependencyError

_FAKE_WORKER = """
import runpy
import sys
from multiprocessing import resource_tracker, shared_memory
import numpy as np

protocol = runpy.run_path(sys.argv[2])
receive, send = protocol['recv_message'], protocol['send_message']
while True:
    message = receive(sys.stdin.buffer)
    cmd, data = message['cmd'], message['payload']
    if cmd == 'INIT':
        assert isinstance(data['meshes'][0]['vertices'], list)
        handle = shared_memory.SharedMemory(name=data['shm'])
        resource_tracker.unregister(handle._name, 'shared_memory')
        slot = np.ndarray(data['shape'], dtype=np.float32, buffer=handle.buf)
        offset = 0
        for mesh in data['meshes']:
            vertices = np.asarray(mesh['vertices'], dtype=np.float32)
            slot[:, offset:offset + len(vertices), :3] = vertices
            offset += len(vertices)
        slot[..., 3:] = 0
    elif cmd == 'STEP':
        slot[..., 2] -= 0.01 * data
        slot[..., 5] = -1
    elif cmd == 'SET_STATE':
        assert isinstance(data['rows'], list)
        assert data['names'] == ('tet',)
    elif cmd == 'SHUTDOWN':
        del slot
        handle.close()
        break
    else:
        raise RuntimeError(cmd)
    send(sys.stdout.buffer, 'READY')
"""


def _scene():
    mesh = DeformableMesh(
        "tet", np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 2]]), np.array([[0, 1, 2, 3]])
    )
    return DeformableSceneCfg((mesh,))


def test_deformable_worker_missing_runtime_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv("UNISIM_ISAACSIM_PYTHON", str(tmp_path / "missing-python"))
    with pytest.raises(OptionalDependencyError, match="worker interpreter"):
        create_deformable_backend("isaacsim", _scene())


def test_host_shared_nodal_plane_preserves_selected_rows(monkeypatch, tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(_FAKE_WORKER)
    monkeypatch.setattr(
        deformable, "resolve_isaacsim_runtime", lambda _: IsaacSimRuntime(Path(sys.executable))
    )
    popen = subprocess.Popen

    def fake_spawn(args, **kwargs):
        return popen([args[0], str(script), *args[2:]], **kwargs)

    monkeypatch.setattr(deformable.subprocess, "Popen", fake_spawn)
    with create_deformable_backend("isaacsim", _scene(), 2) as backend:
        handle_name = backend._handle.name
        backend.step(2)
        before = backend.get_deformable_state("tet")
        state = DeformableState(before.positions[1:] + 0.1, before.velocities[1:] * 2)
        backend.set_deformable_state({"tet": state}, [1])
        after = backend.get_deformable_state("tet")
        np.testing.assert_array_equal(after.positions[0], before.positions[0])
        np.testing.assert_array_equal(after.velocities[0], before.velocities[0])
        np.testing.assert_allclose(after.positions[1], state.positions[0])
        np.testing.assert_allclose(after.velocities[1], state.velocities[0])
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(name=handle_name)


def test_native_view_mapping_handles_permuted_rows_and_clone_origins():
    torch = pytest.importorskip("torch")
    from unisim.backend.isaacsim.deformable_worker import _Worker

    class View:
        def __init__(self):
            self.positions = torch.tensor([[[10.1, 0.0, 0.0]], [[0.2, 0.0, 0.0]]])
            self.velocities = torch.zeros_like(self.positions)

        def get_simulation_nodal_positions(self):
            return self.positions

        def get_simulation_nodal_velocities(self):
            return self.velocities

        def set_simulation_nodal_positions(self, values, rows):
            self.positions[rows.long()] = values[rows.long()]

        def set_simulation_nodal_velocities(self, values, rows):
            self.velocities[rows.long()] = values[rows.long()]

    view = View()
    worker = _Worker()
    worker.torch = torch
    worker.device = "cpu"
    worker.origins = np.array([[[0, 0, 0]], [[10, 0, 0]]], dtype=np.float32)
    worker.views = {"mesh": (view, np.array([1, 0], dtype=np.int32), slice(0, 1))}
    worker.slot = np.zeros((2, 1, 6), dtype=np.float32)
    worker.publish()
    np.testing.assert_allclose(worker.slot[:, 0, 0], [0.2, 0.1], atol=1e-6)
    worker.slot[1, 0] = [0.3, 0.4, 0.5, 1.0, 2.0, 3.0]
    worker.write({"rows": [1], "names": ("mesh",)})
    np.testing.assert_allclose(view.positions.numpy()[:, 0], [[10.3, 0.4, 0.5], [0.2, 0, 0]])
    np.testing.assert_allclose(worker.slot[0, 0], [0.2, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(worker.slot[1, 0], [0.3, 0.4, 0.5, 1, 2, 3], atol=1e-6)
