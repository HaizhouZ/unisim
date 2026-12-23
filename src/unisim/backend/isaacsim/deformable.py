"""Host-side adapter for the Isaac Sim 5.1 deformable worker."""

from __future__ import annotations

import atexit
import math
import subprocess
import time
from collections.abc import Mapping
from multiprocessing import shared_memory
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, BinaryIO, cast

import numpy as np

from unisim.backend.deformable import DeformableBackend, DeformableState
from unisim.backend.subprocess_ipc import protocol
from unisim.backend.subprocess_ipc.backend import (
    SubprocessWorkerError,
    _read_exactly_with_deadline,
    _release_worker,
)
from unisim.scene.deformables import DeformableMesh, DeformableSceneCfg, _positive

from .dependencies import IsaacSimDependencyError, build_worker_env, resolve_isaacsim_runtime


def deformable_mesh_payload(meshes: tuple[DeformableMesh, ...]) -> list[dict[str, Any]]:
    """SDK-free frozen mesh declarations sent to either PhysX worker profile."""
    return [
        {
            "name": mesh.name,
            "vertices": mesh.vertices.tolist(),
            "elements": mesh.elements.tolist(),
            "youngs_modulus": mesh.youngs_modulus,
            "poisson_ratio": mesh.poisson_ratio,
            "density": mesh.density,
            "thickness": mesh.thickness,
        }
        for mesh in meshes
    ]


class IsaacSimDeformableBackend(DeformableBackend):
    """PhysX deformables in a dedicated Kit interpreter, with a packed host plane."""

    backend_type = "isaacsim"

    def __init__(
        self,
        scene: DeformableSceneCfg,
        num_envs: int,
        sim_dt: float,
        *,
        device_id: int = 0,
        worker_timeout_s: float = 300.0,
        python: str | None = None,
    ) -> None:
        super().__init__(scene, num_envs, sim_dt)
        if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
            raise ValueError("device_id must be a nonnegative integer")
        self._timeout = _positive(worker_timeout_s, "worker_timeout_s")
        runtime = resolve_isaacsim_runtime(python)
        self._slices = {}
        offset = 0
        for mesh in scene.meshes:
            self._slices[mesh.name] = slice(offset, offset + len(mesh.vertices))
            offset += len(mesh.vertices)
        shape = (num_envs, offset, 6)
        self._handle = shared_memory.SharedMemory(
            create=True, size=math.prod(shape) * np.dtype(np.float32).itemsize
        )
        self._slot: np.ndarray | None = np.ndarray(shape, dtype=np.float32, buffer=self._handle.buf)
        self._stderr = TemporaryFile()
        self._proc: subprocess.Popen[bytes] | None = None
        payload = {
            "num_envs": num_envs,
            "sim_dt": self.sim_dt,
            "device_id": device_id,
            "gravity": scene.gravity,
            "ground": scene.ground,
            "shm": self._handle.name,
            "shape": shape,
            "meshes": deformable_mesh_payload(scene.meshes),
        }
        try:
            self._proc = subprocess.Popen(
                [
                    str(runtime.python),
                    str(Path(__file__).with_name("deformable_worker.py")),
                    "--protocol",
                    str(Path(protocol.__file__).resolve()),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                bufsize=0,
                env=build_worker_env(runtime),
            )
            self._request(protocol.CMD_INIT, payload)
            for mesh in scene.meshes:
                if not np.allclose(self._read_state(mesh.name).positions, mesh.vertices[None]):
                    raise RuntimeError(f"Isaac Sim changed the vertex order of {mesh.name!r}")
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def _request(self, cmd: str, payload: Any = None) -> None:
        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        try:
            protocol.send_message(cast(BinaryIO, proc.stdin), cmd, payload)
            deadline = time.monotonic() + self._timeout
            header = _read_exactly_with_deadline(proc.stdout, protocol.HEADER_SIZE, deadline)
            body = _read_exactly_with_deadline(
                proc.stdout, protocol.unpack_header(header), deadline
            )
            response = protocol.decode_message(body)
        except (EOFError, OSError, TimeoutError) as exc:
            if proc.poll() is None:
                proc.kill()
            self._stderr.seek(0, 2)
            self._stderr.seek(max(0, self._stderr.tell() - 4096))
            stderr = self._stderr.read().decode(errors="replace")
            raise SubprocessWorkerError(
                f"Isaac Sim deformable worker failed to answer {cmd}: {exc}\n{stderr}"
            ) from exc
        if response["cmd"] == protocol.CMD_ERROR:
            error = response["payload"]
            message = protocol.format_worker_error(error, "Isaac Sim deformable")
            if cmd == protocol.CMD_INIT and error.get("type") in {
                "ImportError",
                "ModuleNotFoundError",
            }:
                raise IsaacSimDependencyError(
                    f"{message}\nInstall Isaac Sim 5.1 and IsaacLab "
                    "in the dedicated worker environment."
                )
            raise SubprocessWorkerError(message, worker_traceback=error.get("traceback"))
        if response["cmd"] != protocol.CMD_READY:
            raise SubprocessWorkerError(f"unexpected Isaac Sim reply to {cmd}: {response['cmd']}")

    def _read_state(self, name: str) -> DeformableState:
        assert self._slot is not None
        if self._proc is None or self._proc.poll() is not None:
            raise SubprocessWorkerError("Isaac Sim deformable worker has exited")
        state = self._slot[:, self._slices[name]]
        return DeformableState(state[..., :3], state[..., 3:])

    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None:
        assert self._slot is not None
        for name, state in states.items():
            part = self._slices[name]
            self._slot[rows, part, :3] = state.positions
            self._slot[rows, part, 3:] = state.velocities
        self._request(protocol.CMD_SET_STATE, {"rows": rows.tolist(), "names": tuple(states)})

    def _advance(self, nsteps: int) -> None:
        self._request(protocol.CMD_STEP, nsteps)

    def _close_native(self) -> None:
        atexit.unregister(self.close)
        self._slot = None
        _release_worker(self._proc, [self._handle], self._stderr)
        self._proc = None
