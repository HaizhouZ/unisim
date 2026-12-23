"""Lazy optional-runtime boundary for libuipc's Python bindings."""

from __future__ import annotations

import importlib
from typing import Any

from unisim.errors import OptionalDependencyError


class LibuipcDependencyError(OptionalDependencyError):
    """The installed libuipc Python runtime lacks the required CUDA FEM API."""


def load_libuipc_dependencies() -> Any:
    """Resolve the native FEM state and subscene API before scene creation."""
    hint = "Install a CUDA-enabled libuipc Python build (pyuipc, imported as uipc)."
    try:
        sdk = importlib.import_module("uipc")
        constitution = importlib.import_module("uipc.constitution")
        core = importlib.import_module("uipc.core")
        geometry = importlib.import_module("uipc.geometry")
        required = (
            sdk.Engine.frame_stats,
            sdk.Scene.subscene_tabular,
            core.FiniteElementStateAccessorFeature.create_geometry,
            core.FiniteElementStateAccessorFeature.copy_from,
            core.FiniteElementStateAccessorFeature.copy_to,
            core.FiniteElementStateAccessorFeature.vertex_count,
            constitution.StableNeoHookean,
            constitution.NeoHookeanShell,
            constitution.DiscreteShellBending,
            geometry.tetmesh,
            geometry.trimesh,
        )
        if not all(callable(item) for item in required):
            raise AttributeError("required finite-element entry point is not callable")
    except (ImportError, OSError, AttributeError) as exc:
        raise LibuipcDependencyError(
            f"libuipc requires its CUDA finite-element state and subscene API: {exc}. {hint}"
        ) from exc
    return sdk
