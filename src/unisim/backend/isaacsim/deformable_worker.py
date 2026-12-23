"""Isolated Isaac Sim 5.1 PhysX deformable worker.

The host sends immutable mesh descriptors once; a packed shared-memory plane
carries the runtime positions and velocities. Kit is imported only on INIT.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
from multiprocessing import resource_tracker, shared_memory
from typing import Any

import numpy as np


def _load_protocol(path: str) -> Any:
    spec = importlib.util.spec_from_file_location("unisim_worker_protocol", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load worker protocol from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def author_deformable_meshes(
    stage: Any, meshes: list[dict[str, Any]], env_paths: list[str], origins: np.ndarray
) -> None:
    """Author the same native beta schemas in standalone and coupled scenes."""
    from omni.physx.scripts import deformableUtils
    from pxr import Usd, UsdGeom, UsdShade, Vt

    for mesh in meshes:
        mesh["vertices"] = np.asarray(mesh["vertices"], dtype=np.float32)
        mesh["elements"] = np.asarray(mesh["elements"], dtype=np.int32)
    for column, mesh in enumerate(meshes):
        elements = mesh["elements"]
        volume = elements.shape[1] == 4
        material = UsdShade.Material.Define(stage, f"/World/unisim_deformable_material_{column}")
        material_prim = material.GetPrim()
        for schema in ("OmniPhysicsBaseMaterialAPI", "OmniPhysicsDeformableMaterialAPI"):
            if not material_prim.ApplyAPI(schema):
                raise RuntimeError(f"PhysX deformable beta schema is unavailable: {schema}")
        material_prim.GetAttribute("omniphysics:density").Set(mesh["density"])
        material_prim.GetAttribute("omniphysics:youngsModulus").Set(mesh["youngs_modulus"])
        material_prim.GetAttribute("omniphysics:poissonsRatio").Set(mesh["poisson_ratio"])
        if not volume:
            if not material_prim.ApplyAPI("OmniPhysicsSurfaceDeformableMaterialAPI"):
                raise RuntimeError("PhysX surface deformable material schema is unavailable")
            material_prim.GetAttribute("omniphysics:surfaceThickness").Set(mesh["thickness"])
            bending = mesh["youngs_modulus"] / (12 * (1 - mesh["poisson_ratio"] ** 2))
            material_prim.GetAttribute("omniphysics:surfaceBendStiffness").Set(bending)
        for row, env_path in enumerate(env_paths):
            path = f"{env_path}/unisim_deformable_{column}"
            world_vertices = mesh["vertices"] + origins[row]
            points = Vt.Vec3fArray.FromNumpy(world_vertices)
            if volume:
                native = UsdGeom.TetMesh.Define(stage, path)
                native.GetPointsAttr().Set(points)
                native.GetTetVertexIndicesAttr().Set(Vt.Vec4iArray.FromNumpy(elements))
                native.GetSurfaceFaceVertexIndicesAttr().Set(
                    UsdGeom.TetMesh.ComputeSurfaceFaces(native, Usd.TimeCode.Default())
                )
                ok = deformableUtils.set_physics_volume_deformable_body(stage, native.GetPath())
            else:
                native = UsdGeom.Mesh.Define(stage, path)
                native.GetPointsAttr().Set(points)
                native.GetFaceVertexCountsAttr().Set([3] * len(elements))
                native.GetFaceVertexIndicesAttr().Set(elements.ravel().tolist())
                ok = deformableUtils.set_physics_surface_deformable_body(stage, native.GetPath())
            if not ok:
                raise RuntimeError(f"failed to author deformable body {path}")
            native.SetResetXformStack(True)
            native.GetExtentAttr().Set(
                Vt.Vec3fArray.FromNumpy(
                    np.stack(
                        (
                            world_vertices.min(axis=0),
                            world_vertices.max(axis=0),
                        )
                    )
                )
            )
            UsdShade.MaterialBindingAPI.Apply(native.GetPrim()).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics"
            )


def bind_deformable_meshes(
    meshes: list[dict[str, Any]], env_paths: list[str], origins: np.ndarray
) -> tuple[Any, dict[str, tuple[Any, np.ndarray, slice]]]:
    """Audit the frozen native node/element ordering before exposing a view."""
    import omni.physics.tensors as tensors

    count = len(env_paths)
    views: dict[str, tuple[Any, np.ndarray, slice]] = {}
    sim_view = tensors.create_simulation_view("torch")
    offset = 0
    for column, mesh in enumerate(meshes):
        volume = mesh["elements"].shape[1] == 4
        pattern = f"/World/envs/env_*/unisim_deformable_{column}"
        make_view = (
            sim_view.create_volume_deformable_body_view
            if volume
            else sim_view.create_surface_deformable_body_view
        )
        view = make_view(pattern)
        paths = tuple(str(path) for path in view.prim_paths)
        expected = tuple(f"{env}/unisim_deformable_{column}" for env in env_paths)
        if len(paths) != count or set(paths) != set(expected):
            raise RuntimeError(f"PhysX did not bind the expected bodies for {mesh['name']}")
        index = np.asarray([paths.index(path) for path in expected], dtype=np.int32)
        vertices = len(mesh["vertices"])
        if view.max_simulation_nodes_per_body != vertices:
            raise RuntimeError(f"PhysX changed the vertex count of {mesh['name']}")
        rest = view.get_rest_nodal_positions().detach().cpu().numpy()[index]
        if rest.shape != (count, vertices, 3) or not np.allclose(
            rest, mesh["vertices"][None] + origins, atol=1e-6
        ):
            raise RuntimeError(f"PhysX changed the rest node ordering of {mesh['name']}")
        elements = view.get_simulation_element_indices().detach().cpu().numpy()
        expected_elements = {tuple(sorted(element)) for element in mesh["elements"]}
        if elements.shape[1:] != mesh["elements"].shape or any(
            {tuple(sorted(element)) for element in row} != expected_elements for row in elements
        ):
            raise RuntimeError(f"PhysX changed the element connectivity of {mesh['name']}")
        part = slice(offset, offset + vertices)
        views[mesh["name"]] = view, index, part
        offset += vertices
    return sim_view, views


class _Worker:
    def __init__(self) -> None:
        self.app: Any = None
        self.shm: Any = None
        self.slot: Any = None
        self.views: dict[str, tuple[Any, np.ndarray, slice]] = {}

    def initialize(self, payload: dict[str, Any]) -> None:
        from isaaclab.app import AppLauncher

        device = f"cuda:{payload['device_id']}"
        os.environ.update(HEADLESS="1", ENABLE_CAMERAS="0", LIVESTREAM="0", XR="0")
        self.app = AppLauncher(
            {
                "headless": True,
                "enable_cameras": False,
                "device": device,
                "multi_gpu": False,
                "kit_args": "--/persistent/physics/enableDeformableBeta=true",
            }
        ).app
        import carb
        import isaaclab.sim as sim_utils
        import torch
        from isaacsim.core.cloner import GridCloner
        from pxr import UsdGeom

        carb.settings.get_settings().set_bool("/persistent/physics/enableDeformableBeta", True)
        self.torch = torch
        self.device = device
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=payload["sim_dt"],
                device=device,
                gravity=(0.0, 0.0, payload["gravity"]),
            )
        )
        stage = self.sim.get_initial_stage()
        if payload["ground"]:
            floor = sim_utils.GroundPlaneCfg()
            floor.func("/World/ground", floor)
        meshes = payload["meshes"]
        for mesh in meshes:
            mesh["vertices"] = np.asarray(mesh["vertices"], dtype=np.float32)
        count = payload["num_envs"]
        # Physical clone positions reduce broadphase work. Collision groups
        # provide isolation even if an object is reset far outside its clone.
        extent = np.ptp(np.concatenate([mesh["vertices"] for mesh in meshes]), axis=0)
        self.origins = np.zeros((count, 1, 3), dtype=np.float32)
        spacing = max(1.0, 3 * float(extent.max()))
        width = math.ceil(math.sqrt(count))
        self.origins[:, 0, 0] = (np.arange(count) % width) * spacing
        self.origins[:, 0, 1] = (np.arange(count) // width) * spacing
        env_paths = [f"/World/envs/env_{row}" for row in range(count)]
        for env in env_paths:
            UsdGeom.Xform.Define(stage, env)
        author_deformable_meshes(stage, meshes, env_paths, self.origins)
        if count > 1:
            cloner = GridCloner(spacing=spacing, stage=stage)
            cloner.filter_collisions(
                self.sim.cfg.physics_prim_path,
                "/World/collisions",
                env_paths,
                global_paths=["/World/ground"] if payload["ground"] else [],
            )
        self.sim.reset()
        self.sim_view, self.views = bind_deformable_meshes(meshes, env_paths, self.origins)
        self.shm = shared_memory.SharedMemory(name=payload["shm"], create=False)
        resource_tracker.unregister(self.shm._name, "shared_memory")
        self.slot = np.ndarray(tuple(payload["shape"]), dtype=np.float32, buffer=self.shm.buf)
        # Kit initialization can advance a warm-up frame. Restore the audited
        # rest shape and zero velocities before acknowledging materialization.
        for mesh in meshes:
            _, _, part = self.views[mesh["name"]]
            self.slot[:, part, :3] = mesh["vertices"]
            self.slot[:, part, 3:] = 0.0
        self.write({"rows": list(range(count)), "names": tuple(self.views)})

    def publish(self) -> None:
        for view, index, part in self.views.values():
            positions = view.get_simulation_nodal_positions().detach().cpu().numpy()[index]
            velocities = view.get_simulation_nodal_velocities().detach().cpu().numpy()[index]
            self.slot[:, part, :3] = positions - self.origins
            self.slot[:, part, 3:] = velocities
        if not np.isfinite(self.slot).all():
            raise RuntimeError("PhysX produced non-finite deformable state")

    def write(self, payload: dict[str, Any]) -> None:
        rows = np.asarray(payload["rows"], dtype=np.int64)
        for name in payload["names"]:
            view, index, part = self.views[name]
            native_rows = index[rows]
            indices = self.torch.as_tensor(native_rows, dtype=self.torch.int32, device=self.device)
            # Native setters accept full-length buffers and selected native indices.
            positions = view.get_simulation_nodal_positions().clone()
            velocities = view.get_simulation_nodal_velocities().clone()
            positions[indices.long()] = self.torch.as_tensor(
                self.slot[rows, part, :3] + self.origins[rows], device=self.device
            )
            velocities[indices.long()] = self.torch.as_tensor(
                self.slot[rows, part, 3:].copy(), device=self.device
            )
            view.set_simulation_nodal_positions(positions, indices)
            view.set_simulation_nodal_velocities(velocities, indices)
        self.publish()

    def step(self, nsteps: int) -> None:
        for _ in range(nsteps):
            self.sim.step(render=False)
        self.publish()

    def close(self) -> None:
        self.slot = None
        if self.shm is not None:
            self.shm.close()
        if self.app is not None:
            self.app.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    protocol = _load_protocol(parser.parse_args().protocol)
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    worker = _Worker()
    try:
        while True:
            try:
                message = protocol.recv_message(sys.stdin.buffer)
            except EOFError:
                return 0
            command, payload = message["cmd"], message.get("payload")
            if command == protocol.CMD_SHUTDOWN:
                protocol.send_message(output, protocol.CMD_READY)
                return 0
            try:
                if command == protocol.CMD_INIT:
                    worker.initialize(payload)
                elif command == protocol.CMD_STEP:
                    worker.step(payload)
                elif command == protocol.CMD_SET_STATE:
                    worker.write(payload)
                else:
                    raise ValueError(f"unknown deformable worker command {command}")
            except Exception as exc:
                protocol.send_message(output, protocol.CMD_ERROR, protocol.serialize_exception(exc))
                return 1
            protocol.send_message(output, protocol.CMD_READY)
    finally:
        worker.close()
        output.close()


if __name__ == "__main__":
    sys.exit(main())
