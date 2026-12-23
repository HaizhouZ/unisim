"""Shared lifecycle and host nodal state contract for deformable backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import RLock
from typing import Any

import numpy as np

from unisim.capabilities.declarations import CapabilityReport
from unisim.capabilities.deformables import get_deformable_capabilities
from unisim.scene.deformables import DeformableSceneCfg, _positive


@dataclass(frozen=True)
class DeformableState:
    """Nodal positions and velocities, in metres and metres/second.

    Both arrays have shape (num_envs, num_vertices, 3) in environment world
    coordinates, using the vertex ordering of the declared mesh.
    """

    positions: np.ndarray
    velocities: np.ndarray


class DeformableBackend(ABC):
    """A replicated soft-body simulation with explicit host state boundaries."""

    backend_type: str

    def __init__(self, scene: DeformableSceneCfg, num_envs: int, sim_dt: float) -> None:
        if not isinstance(scene, DeformableSceneCfg):
            raise TypeError("scene must be DeformableSceneCfg")
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        self._scene = scene
        self._num_envs = num_envs
        self._sim_dt = _positive(sim_dt, "sim_dt")
        self._lock = RLock()
        self._meshes = {mesh.name: mesh for mesh in scene.meshes}
        self._closed = False
        self._faulted = False

    @property
    def scene(self) -> DeformableSceneCfg:
        return self._scene

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def sim_dt(self) -> float:
        return self._sim_dt

    def _require_open(self) -> None:
        if self._closed or self._faulted:
            raise RuntimeError("deformable backend is closed or faulted")

    def _rows(self, env_ids: Sequence[int] | np.ndarray | None) -> np.ndarray:
        if env_ids is None:
            return np.arange(self.num_envs, dtype=np.int64)
        if not isinstance(env_ids, np.ndarray) and any(
            isinstance(index, (bool, np.bool_)) for index in env_ids
        ):
            raise ValueError("env_ids must contain integer indices")
        rows = np.asarray(env_ids)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows):
            raise ValueError("env_ids must be a nonempty one-dimensional integer sequence")
        if rows.min() < 0 or rows.max() >= self.num_envs or len(np.unique(rows)) != len(rows):
            raise ValueError("env_ids must be unique valid environment indices")
        return rows.astype(np.int64)

    def get_capabilities(self) -> CapabilityReport:
        return get_deformable_capabilities(self.backend_type)

    def get_deformable_names(self) -> tuple[str, ...]:
        return tuple(self._meshes)

    def get_deformable_state_tensor(self, name: str) -> Mapping[str, Any]:
        """Return fresh device snapshots of the named nodal positions and velocities."""
        raise NotImplementedError(f"{self.backend_type} does not support tensor nodal snapshots")

    def set_deformable_nodal_force(
        self, name: str, forces: np.ndarray, env_ids: Sequence[int] | np.ndarray | None = None
    ) -> None:
        """Set persistent host nodal forces for selected environments in newtons."""
        raise NotImplementedError(f"{self.backend_type} does not support host nodal forces")

    def get_deformable_state(self, name: str) -> DeformableState:
        """Return an independent host snapshot of authoritative nodal state."""
        with self._lock:
            self._require_open()
            if name not in self._meshes:
                raise KeyError(name)
            try:
                state = self._validated_state(name, self._read_state(name), self.num_envs)
            except BaseException:
                self._faulted = True
                raise
            return DeformableState(state.positions.copy(), state.velocities.copy())

    def _validated_state(self, name: str, state: DeformableState, count: int) -> DeformableState:
        mesh = self._meshes[name]
        if not isinstance(state, DeformableState):
            raise TypeError("state must be DeformableState")
        shape = (count, len(mesh.vertices), 3)
        arrays = []
        for values in (state.positions, state.velocities):
            values = np.asarray(values)
            if values.shape != shape or values.dtype.kind not in "fi":
                raise ValueError(f"nodal arrays must contain real numbers with shape {shape}")
            values = np.ascontiguousarray(values, dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("nodal arrays must be finite float32 values")
            arrays.append(values)
        return DeformableState(*arrays)

    def set_deformable_state(
        self,
        states: Mapping[str, DeformableState],
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Commit selected environments atomically or fault the native backend."""
        with self._lock:
            self._require_open()
            rows = self._rows(env_ids)
            if not states:
                raise ValueError("states must contain at least one named deformable")
            validated = {
                name: self._validated_state(name, state, len(rows))
                for name, state in states.items()
            }
            try:
                self._write_states(rows, validated)
            except BaseException:
                self._faulted = True
                raise

    def reset(self, env_ids: Sequence[int] | np.ndarray | None = None) -> None:
        """Restore declared rest positions and zero nodal velocities."""
        with self._lock:
            self._require_open()
            rows = self._rows(env_ids)
            states = {}
            for mesh in self.scene.meshes:
                positions = np.broadcast_to(mesh.vertices, (len(rows), *mesh.vertices.shape))
                states[mesh.name] = DeformableState(positions, np.zeros_like(positions))
            self.set_deformable_state(states, rows)

    def step(self, nsteps: int = 1) -> None:
        """Advance a positive number of fixed-duration substeps."""
        with self._lock:
            self._require_open()
            if isinstance(nsteps, bool) or not isinstance(nsteps, int) or nsteps <= 0:
                raise ValueError("nsteps must be a positive integer")
            try:
                self._advance(nsteps)
            except BaseException:
                self._faulted = True
                raise

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._close_native()

    def __enter__(self) -> DeformableBackend:
        self._require_open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @abstractmethod
    def _read_state(self, name: str) -> DeformableState: ...

    @abstractmethod
    def _write_states(self, rows: np.ndarray, states: Mapping[str, DeformableState]) -> None: ...

    @abstractmethod
    def _advance(self, nsteps: int) -> None: ...

    @abstractmethod
    def _close_native(self) -> None: ...
