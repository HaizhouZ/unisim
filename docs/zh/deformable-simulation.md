# 软体仿真

[English](../en/deformable-simulation.md) | [中文](deformable-simulation.md)

UniSim 为 Newton VBD、Isaac Sim PhysX 和 libuipc 提供有限元网格场景契约。通过 `create_deformable_backend()` 创建软体场景，或将 `DeformableSceneCfg` 传入标准 `create_backend()` 工厂。两者均返回 `DeformableBackend` 契约。当前可移植有限元契约尚不支持关节体与软体耦合场景。

## 构建和推进场景

```python
import numpy as np
from unisim import DeformableMesh, DeformableSceneCfg, create_deformable_backend

solid = DeformableMesh(
    name="solid",
    vertices=np.array([[0, 0, 0.3], [0.1, 0, 0.3], [0, 0.1, 0.3], [0, 0, 0.4]]),
    elements=np.array([[0, 1, 2, 3]]),
    youngs_modulus=1e4,
    poisson_ratio=0.3,
    density=1000.0,
)
scene = DeformableSceneCfg(meshes=(solid,), gravity=-9.81, ground=True)
with create_deformable_backend("newton", scene, num_envs=2, sim_dt=0.01, device="cuda:0") as sim:
    sim.step(2)
    state = sim.get_deformable_state("solid")
    sim.reset([1])
```

每个网格声明不可变的节点坐标（米）、整数三角形或四面体连接关系、杨氏模量（帕斯卡）、泊松比 `[0, 0.5)` 以及体密度（kg/m³）。三角形薄壳还需要以米为单位的材料完整厚度 `thickness`。所有四面体必须具有正的有向体积。声明的节点顺序即公共状态的节点顺序。重力沿 Z 轴作用，可选地面位于 Z=0。

`get_deformable_state(name)` 返回独立的 float32 NumPy 位置和速度，形状均为 `(num_envs, num_vertices, 3)`。状态使用环境局部世界坐标（米及米/秒），公共状态中没有克隆环境的偏移量。

`set_deformable_state({name: DeformableState(positions, velocities)}, env_ids)` 按选择器给出的顺序写入指定环境。省略 `env_ids` 表示所有环境。多个对象的写入在提交给引擎前全部验证；原生提交过程中失败会将后端置为故障状态。`reset(env_ids)` 将所有已声明网格恢复到静止位置，并将节点速度置零。成功重置后可直接读取权威状态，无需额外的物理步进。

## 运行时配置

| 运行时 | 配置 | 仿真和数据通道 |
|---|---|---|
| Newton 1.5.1 | `uv sync --extra newton`；显式指定 `device="cuda:0"` 或绑定进程设备 | 一个 VBD 模型，使用原生世界分组；显式 Warp 到主机的节点快照 |
| Isaac Sim 5.1 | 独立 Python 3.11 Isaac Sim/IsaacLab 运行时，通过 `UNISIM_ISAACSIM_PYTHON` 或 `UNISIM_ISAACSIM_HOME` 发现 | 实验性 PhysX beta 体积及表面软体；单个外置 Kit worker，主机共享内存打包状态 |
| libuipc | 在主机环境安装支持 CUDA 的 `pyuipc` Python 发行包（导入 `uipc`）；`libuipc` 是 UniSim 空 extra | 原生稳定 Neo-Hookean 四面体、Neo-Hookean 薄壳及离散薄壳弯曲；一个 CUDA 世界中的原生碰撞隔离子场景，有限元状态访问器 |

Newton 的软体工厂支持 `iterations`、`contact_radius` 和 `contact_margin`。默认接触半径为 0.001 米，碰撞搜索余量为 0.05 米。应根据每步预期位移选择余量，且余量至少是半径的两倍。接触响应使用原生刚度和阻尼默认值。libuipc 支持 `device_id` 和 `workspace`，会在指定目录或 `~/.cache/unisim/libuipc` 下创建独占工作目录，在关闭时清理。Isaac Sim 支持 `device_id`、`python` 和 `worker_timeout_s`。

`DEFORMABLE_BACKEND_SPECS` 列出无需 SDK 的后端标识。`get_deformable_capabilities(name)` 返回体积、薄壳、主机状态、选定环境重置和原生材料模型的能力声明。两个工厂均可传入 `SemanticRequirements(profile="deformable", features=(...))` 进行无需 SDK 的能力预检查。不同的本构模型、求解器容差和接触模型即使使用相同的材料参数，也可能产生不同的轨迹。材料语义声明为近似支持。设备张量别名、节点力、关节体耦合和渲染投影当前不在此可移植生命周期范围内。

## 验证

`assert_deformable_backend_conformance(backend)` 验证具名网格顺序、状态形状、选定状态写入、独立主机快照和重置隔离。按运行时启用的测试 `tests/adapters/test_deformable_backends.py` 还通过真实求解器验证下落、非均匀节点速度产生的形变及地面接触。请在各个可选运行时环境执行该测试；基础测试套件覆盖无需 SDK 的契约验证，不会安装引擎 SDK。Isaac Sim 源码接入和 worker IPC 可独立于 SDK 测试。真实求解器测试已在本地 NVIDIA RTX 4090 上通过，使用 Newton 1.5.1、Isaac Sim 5.1.0 / IsaacLab 2.3.0 和 pyuipc 1.0.1，包含 Isaac 环境物理重叠时的碰撞隔离检查。
