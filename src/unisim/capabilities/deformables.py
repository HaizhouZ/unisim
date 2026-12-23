"""SDK-free declarations for the finite-element scene lifecycle."""

from __future__ import annotations

from unisim.capabilities.declarations import (
    CapabilityDeclaration,
    CapabilityReport,
    CapabilityScope,
    SupportLevel,
)
from unisim.manifest import DEFORMABLE_BACKEND_SPECS


def get_deformable_capabilities(backend_type: str) -> CapabilityReport:
    """Describe the declared soft-body features without loading any runtime."""
    if backend_type not in {spec.name for spec in DEFORMABLE_BACKEND_SPECS}:
        raise ValueError(f"unknown UniSim deformable backend: {backend_type!r}")
    features = (
        ("deformable.volume", SupportLevel.EXACT, "Authored tetrahedral simulation mesh"),
        ("deformable.surface", SupportLevel.EXACT, "Authored triangle shell simulation mesh"),
        ("deformable.state.host", SupportLevel.EXACT, "Ordered float32 host nodal snapshots"),
        ("deformable.reset.selected", SupportLevel.EXACT, "Selected-environment nodal commits"),
        ("deformable.material", SupportLevel.APPROXIMATE, "Native constitutive law and solver"),
        ("deformable.state.tensor", SupportLevel.UNSUPPORTED, "Only explicit host state I/O"),
        ("deformable.articulation", SupportLevel.UNSUPPORTED, "Standalone finite-element scene"),
    )
    return CapabilityReport(
        CapabilityScope(backend_type, "deformable"),
        tuple(CapabilityDeclaration(*feature) for feature in features),
    )
