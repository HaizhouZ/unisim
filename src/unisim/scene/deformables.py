"""Portable finite-element mesh declarations for deformable simulations."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from unisim.scene.entities import _entity_name, _vector


def _positive(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _freeze(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class DeformableMesh:
    """Named rest mesh with SI material parameters and fixed vertex ordering.

    Vertices are local environment coordinates in metres. Elements are oriented
    triangles (shell) or positively oriented tetrahedra (volume). Density is in
    kg/m³, Young's modulus in Pa, and full shell thickness in metres.
    """

    name: str
    vertices: np.ndarray
    elements: np.ndarray
    youngs_modulus: float = 1e4
    poisson_ratio: float = 0.3
    density: float = 1000.0
    thickness: float | None = None

    def __post_init__(self) -> None:
        _entity_name(self.name)
        vertices = np.asarray(self.vertices)
        elements = np.asarray(self.elements)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype.kind not in "fi":
            raise ValueError("vertices must have shape (V, 3) and contain real numbers")
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must be finite")
        if (
            elements.ndim != 2
            or elements.shape[1] not in (3, 4)
            or elements.shape[0] == 0
            or elements.dtype.kind not in "iu"
        ):
            raise ValueError("elements must contain triangle or tetrahedron integer indices")
        if elements.min() < 0 or elements.max() >= len(vertices):
            raise ValueError("elements contain an out-of-range vertex")
        if len(np.unique(elements)) != len(vertices):
            raise ValueError("every vertex must belong to an element")
        ordered = np.sort(elements, axis=1)
        if np.any(np.diff(ordered, axis=1) == 0) or len(np.unique(ordered, axis=0)) != len(
            elements
        ):
            raise ValueError("elements must be unique and reference distinct vertices")
        vertices = np.asarray(vertices, dtype=np.float32)
        if not np.isfinite(vertices).all():
            raise ValueError("vertices exceed float32 range")
        edges = (
            vertices.astype(np.float64)[elements[:, 1:]]
            - vertices.astype(np.float64)[elements[:, :1]]
        )
        if elements.shape[1] == 4:
            if self.thickness is not None:
                raise ValueError("thickness applies only to triangle shells")
            if np.any(np.linalg.det(edges) <= 0):
                raise ValueError("tetrahedra must have positive signed volume")
        else:
            if self.thickness is None:
                raise ValueError("triangle shells require thickness")
            object.__setattr__(self, "thickness", _positive(self.thickness, "thickness"))
            if np.any(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) == 0):
                raise ValueError("triangles must have positive area")
        object.__setattr__(self, "youngs_modulus", _positive(self.youngs_modulus, "youngs_modulus"))
        object.__setattr__(self, "density", _positive(self.density, "density"))
        if (
            isinstance(self.poisson_ratio, (bool, np.bool_))
            or not isinstance(self.poisson_ratio, Real)
            or not 0 <= self.poisson_ratio < 0.5
        ):
            raise ValueError("poisson_ratio must be in [0, 0.5)")
        object.__setattr__(self, "poisson_ratio", float(self.poisson_ratio))
        object.__setattr__(self, "vertices", _freeze(vertices))
        object.__setattr__(self, "elements", _freeze(elements.astype(np.int32)))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # Reload persisted declarations through validation and immutable storage.
        return type(self), (
            self.name,
            self.vertices,
            self.elements,
            self.youngs_modulus,
            self.poisson_ratio,
            self.density,
            self.thickness,
        )

    @property
    def is_volume(self) -> bool:
        return bool(self.elements.shape[1] == 4)

    @property
    def lame_parameters(self) -> tuple[float, float]:
        """Three-dimensional shear and first Lamé moduli in pascals."""
        young, poisson = self.youngs_modulus, self.poisson_ratio
        return (
            young / (2 * (1 + poisson)),
            young * poisson / ((1 + poisson) * (1 - 2 * poisson)),
        )


@dataclass(frozen=True)
class DeformableSceneCfg:
    """Replicated deformable meshes, gravity, and an optional z=0 ground plane."""

    meshes: tuple[DeformableMesh, ...]
    gravity: float = -9.81
    ground: bool = True

    def __post_init__(self) -> None:
        validate_deformable_meshes(self.meshes, allow_empty=False)
        if isinstance(self.gravity, (bool, np.bool_)) or not isinstance(self.gravity, Real):
            raise TypeError("gravity must be a real number")
        gravity = _vector((0.0, 0.0, self.gravity), 3, "gravity")[-1]
        object.__setattr__(self, "gravity", gravity)
        if not isinstance(self.ground, bool):
            raise TypeError("ground must be bool")


def validate_deformable_meshes(meshes: tuple[DeformableMesh, ...], *, allow_empty: bool) -> None:
    """Validate names and types shared by standalone and coupled scenes."""
    if (
        not isinstance(meshes, tuple)
        or (not allow_empty and not meshes)
        or any(not isinstance(mesh, DeformableMesh) for mesh in meshes)
    ):
        expected = "a tuple" if allow_empty else "a nonempty tuple"
        raise TypeError(f"meshes must be {expected} of DeformableMesh")
    if len({mesh.name for mesh in meshes}) != len(meshes):
        raise ValueError("deformable mesh names must be unique")
