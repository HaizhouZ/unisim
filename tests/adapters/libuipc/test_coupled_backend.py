"""Native SimBackend CUDA policy controls, FEM state and selected episode reset."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from unisim import DeformableMesh, create_backend
from unisim.backend.base import TensorExecution
from unisim.scene import SceneCfg

from .test_articulation import _GRIPPER


@pytest.mark.parametrize("direct", [False, True])
def test_coupled_simbackend_selected_reset_and_gpu_control(tmp_path, direct):
    sdk = pytest.importorskip("uipc")
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if (
        direct
        and not hasattr(sdk.core, "AffineBodyDeviceStateFeature")
        and (importlib.util.find_spec("_uipc_training_device") is None)
    ):
        pytest.skip("extended libuipc training SDK required")
    xml = _GRIPPER.replace(
        "</mujoco>",
        """<actuator>
        <position name="lift_motor" joint="lift" kp="80" kv="4"/>
        <position name="left_motor" joint="left_slide" kp="40" kv="2"/>
        <position name="right_motor" joint="right_slide" kp="40" kv="2"/>
        </actuator></mujoco>""",
    )
    model_file = tmp_path / "gripper.xml"
    model_file.write_text(xml)
    solid = DeformableMesh(
        "solid",
        np.array([[-0.03, -0.03, 0.01], [0.03, -0.03, 0.01], [0, 0.03, 0.01], [0, 0, 0.07]]),
        np.array([[0, 1, 2, 3]]),
        density=500.0,
    )
    scene = SceneCfg(model_file=str(model_file), deformable_meshes=(solid,))
    backend = create_backend(
        "libuipc",
        scene,
        2,
        0.005,
        libuipc_device_io=direct,
        libuipc_device_id=0,
        workspace=tmp_path,
    )
    try:
        assert backend.get_tensor_execution() is (
            TensorExecution.DEVICE_RESIDENT if direct else TensorExecution.HOST_BRIDGE
        )
        state = backend.get_state_views(device="cuda:0")
        nodes = backend.get_deformable_views("solid")
        initial = nodes["positions"].clone()
        ptr = nodes["positions"].data_ptr()
        before = backend.get_tensor_transfer_stats()
        force = torch.zeros_like(nodes["positions"]).contiguous()
        force[1, :, 2] = 0.05
        backend.set_deformable_force_tensor("solid", force)
        ctrl = torch.zeros_like(state["ctrl"])
        ctrl[1, 1:] = 0.03
        backend.step_tensor(ctrl, 4)
        after = backend.get_tensor_transfer_stats()
        assert after["d2d_count"] > before["d2d_count"]
        if direct:
            assert after["d2h_count"] == before["d2h_count"]
        else:
            assert after["d2h_count"] > before["d2h_count"]
        assert abs(float(state["qpos"][1, 1])) > 1e-5
        other = nodes["positions"][1].clone()
        rigid_other = state["qpos"][1].clone()
        mask = torch.tensor([True, False], device="cuda:0")
        backend.set_state_tensor_mask(
            mask, torch.zeros_like(state["qpos"]), torch.zeros_like(state["qvel"])
        )
        assert nodes["positions"].data_ptr() == ptr
        torch.testing.assert_close(nodes["positions"][0], initial[0])
        torch.testing.assert_close(nodes["positions"][1], other)
        torch.testing.assert_close(
            state["qpos"][0], torch.zeros(3, device="cuda:0"), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(state["qpos"][1], rigid_other)
    finally:
        backend.close()
