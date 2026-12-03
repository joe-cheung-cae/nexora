# 三维 WCSPH 的积分工作区

## 工作区生命周期

`WcsphParticipant3D` 持有已接受状态，`WcsphStep3D` 持有可复用的位置缓冲和派生的 `CellGrid` 缓存。两者共用参与者的资源预算，并在同一 Kokkos Serial 实例上处理 HostSpace 数值字段。[状态与工作区声明](../../src/participants/sph/WcsphStep3D.hpp) · [参与者](../../src/participants/sph/WcsphParticipant3D.cpp)

1. 步进器从已接受的速度、压力加速度和重力计算候选流体位置，写入本步的壁位置，再更新邻域。如果输入已按新格序排列，候选几何使用格网字段，位置暂存可留给下一步。需要重排时，候选几何保留原输入槽序的位置缓冲与预算票据。[坐标与格网更新](../../src/participants/sph/WcsphStep3D.cpp)
2. 新的流体行通过行映射匹配同一稳定 ID 的当前和前一时间层。步进器写入步末密度、速度，再用步末邻域计算连续性密度率、Tait 压力、Adami 壁压和压力加速度。最大流速与壁组采样约束确定下一步上限。积分公式、启动和变步长处理见[中心差分积分](central-difference-serial.md)。
3. 通过全部检查后，参与者将前一时间层所需的字段读权和预算票据转入历史，并发布候选状态。预算或数值检查失败时，原已接受状态、历史和步长上限仍有效。直接驱动参与者时可从该状态重试。经 `Simulation::run` 失败后，协调器进入 failed，时钟停在最后成功的一步。[单步与失败契约](../../docs/architecture/sph-3d-refactor-plan.md#现行单求解器契约)

预算预留失败时，步进器可释放闲置的位置缓冲，再尝试本次预留。已初始化且空闲时，`release_workspace()` 可显式释放位置缓冲与格网缓存。已提交几何、行映射和积分历史继续存活，因此可以按行读回流体、按 ID 读回壁，并在下一步从已接受几何重建格网。[步进器实现](../../src/participants/sph/WcsphStep3D.cpp) · [工作区与读回接口](../../src/participants/sph/WcsphParticipant3D.hpp)

## Serial 回归

`ReusedWorkspaceIsReleasedWithoutChangingCommittedRows` 核对释放工作区前后的粒子读数。`CommittedNeighborsAndRatesSurviveGridEviction` 按稳定 ID 核对邻居与密度率。`RegularStepBudgetFailureAllowsShorterRetry` 检查同一起点的短步重试。可在已配置的 Serial 测试构建中单独运行这些用例。[回归实现](../../tests/methods/sph/verlet_window_tests.cpp)

```sh
cmake --build --preset cpu-debug --target nexora_sph_tests
ctest --preset cpu-debug --no-tests=error --output-on-failure \
  -R 'SphVerlet\.(ReusedWorkspaceIsReleasedWithoutChangingCommittedRows|CommittedNeighborsAndRatesSurviveGridEviction|RegularStepBudgetFailureAllowsShorterRetry)$'
```
