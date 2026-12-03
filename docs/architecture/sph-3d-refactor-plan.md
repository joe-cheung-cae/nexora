# 三维 WCSPH 求解器架构

## 现行单求解器契约

内部 `BasicWcsphParticipant3D<ExecSpace>` 在选定的 Kokkos 实例上同步推进三维流体。`WcsphParticipant3D` 是所选 CPU 配置的入口。CUDA 构建可在应用装配时显式实例化 `Kokkos::Cuda`，流体状态留在设备，规定壁运动在主机采样，读回使用有预算的镜像并等待复制完成。调用方按输入粒子顺序给出流体粒子的初始位置、质量、稳定 ID、速度和密度。流体输入须全部为 owned 粒子，可另设固定壁或规定运动壁。应用经 `Simulation::initialize()`、`run(steps)`（或 `run(dt, count)`）和 `finalize()` 管理生命周期。每个请求与直接调用 `ParticipantIF::step(interval)` 共用同一准入检查。[参与者接口](../../src/participants/sph/WcsphParticipant3D.hpp) · [同步推进接口](../../include/nexora/participant/ParticipantIF.hpp)

### 步长与时间积分

调用方从 `time_constraint().maximum_step` 读取可请求的步长上限。初始化和每个成功步按 `real` 归约最大速度平方，由此计算声学 CFL 上限 $C h/(c_0 + v_{\max})$，其中 $C$ 是 CFL 系数，$c_0$ 是参考声速，$h$ 是平滑长度。空流体取 $v_{\max}=0$。float 构建中，声学上限小于最小正次正规数时求值失败，大于最大有限 float 时封顶。若转成 float 会向上舍入，则将上限取为该 float 向零的相邻值。最终上限取声学上限与各运动壁组上限的最小值。积分使用的请求时长转为 `real` 后须仍为正。[声学上限](../../src/methods/sph/Verlet3D.cpp) · [步长校验](../../include/nexora/participant/TimeConstraint.hpp)

| 阶段 | 数据与计算 |
|---|---|
| 初始化 | 在初始几何上求连续性密度变化率和压力加速度。平滑长度 $h$ 在算例内固定，格宽与 M₄ 核的支持半径均为 $2h$。 |
| 从已接受状态推进 | 用已接受的速度和总加速度更新位置，以端点壁位姿更新格网。按稳定 ID 将各时间层对齐到新的流体行。速度和密度首步用前向 Euler，连续等步长用中心差分。变步长或已连续完成 39 个中心差分步时用两步 Adams–Bashforth。 |
| 求步末导数 | 用端点几何、流体速度和壁速度计算连续性密度变化率，用端点密度和壁加速度计算压力加速度。发布的压力加速度仅含压力项，积分时另加恒定重力。 |

步内保持粒子的稳定 ID、质量和归属。格网用当前坐标判定邻居。流体跨格时，速度、密度及对应导数按同一粒子取回历史值。[格索引](../../validation/sph/cell-begin-serial.md) · [步进实现](../../src/participants/sph/WcsphStep3D.cpp) · [积分公式与验证](../../validation/sph/central-difference-serial.md)

### 压力与壁面

流体压力由 Tait 状态方程根据当前密度求得。对参与受力的壁粒子 $b$，Adami 外推使用同一时间层的邻近流体 $j$ 计算壁压。

$$
p_b=\frac{\sum_j W_{bj}[p_j+\rho_j(\mathbf g-\mathbf a_b)\cdot(\mathbf x_b-\mathbf x_j)]}{\sum_j W_{bj}}.
$$

对 $p_b$ 使用同一 Tait 关系反算壁密度 $\rho_b$，将 $p_b/\rho_b^2$ 代入对称压力加速度求和。固定壁的速度和加速度为零。[流体压力与压力力](../../src/methods/sph/Pressure3D.cpp) · [壁压计算](../../src/methods/sph/AdamiWallPressure3D.cpp) · [Tait 正逆关系](../../src/methods/sph/TaitEos.cpp)

调用方拥有壁运动。`PrescribedWallTrajectory3D::motion` 提供整组的绝对平移、绕参考中心的固定轴转角及物理导数，SPH 将它们作用于参考壁粒子。每个非空运动壁组在初始化和每次端点求值时各采样一次，同一时刻的样本须可重现。仅求几何时可省略运动导数。每个运动组给出对整段轨迹有效的有限正 `sample_step_limit`。[运动输入](../../src/methods/sph/PrescribedMovingWall3D.hpp)

各组从已接受的历时 $\tau_0$ 计算 $\tau_1=\tau_0+dt$。采样前要求端点在定义域内，实际跨度 $\delta=\tau_1-\tau_0$ 为正且不超过该组起点的上限，$|\delta-dt|$ 不大于 `time_resolution`（默认零）。有限轨迹的步长上限还受剩余历时约束。读回的相位取 `min(initial_phase + elapsed, last_phase)`，周期回调再对该值取模。到达右端点可以提交，此后可用步长为零。[时间域与采样实现](../../src/methods/sph/PrescribedMovingWall3D.cpp)

应用层私有 C++ 类 `PrescribedMotion` 用 Lepton 解析与求导。其四项表达式分别描述三个平移分量和固定轴转角，变量 `t` 从 `initial_time` 起按物理时间推进。`pose` 模式从二阶可微的位姿求端点位姿、速度、加速度。`velocity` 模式从初始位姿出发，用步初速率作前向 Euler 位姿更新，并从一阶可微的速率函数求端点速率及加速度。运动所有者须在借用它的轨迹存续期间保持有效。每次尝试前调用方 `prepare(dt)`，成功后 `commit()`，失败则 `discard()`。[运动装配接口](../../apps/prescribed_motion/PrescribedMotion.hpp) · [运动壁验证](../../validation/sph/velocity-driven-wall-serial.md)

### 发布与失败

`WcsphParticipant3D` 持有已接受状态。步末所有计算成功后，一次发布几何与行映射、速度、密度、压力、压力加速度、密度变化率、积分历史、各壁组相位及下一步上限。前一时间层的积分字段连同读权和预算一起保留。`Simulation` 随后推进时钟和步数。释放步进工作区后，已提交状态仍可读取，下一步可由该状态重建格网。[状态发布](../../src/participants/sph/WcsphParticipant3D.cpp) · [积分工作区与读回](../../validation/sph/wcsph-integration-workspace-serial.md)

失败保留上一已接受状态及其时钟。`Simulation::run` 返回首个失败状态并进入 failed。直接驱动参与者的调用方可丢弃候选壁运动，从同一已接受时刻准备较小步长并重试。[协调器](../../src/simulation/Simulation.cpp) · [失败重试与历史对照](../../tests/methods/sph/verlet_window_tests.cpp)
