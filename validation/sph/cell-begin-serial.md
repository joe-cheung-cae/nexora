# SPH-002 三维 cellBegin 的 Serial 验证

私有 `nexora_methods_sph` 提供单进程、非周期的三维格搜索。每个算例使用固定平滑长度 `h`（默认 1 m），格宽和三维 M₄ 核的支持半径均为 `R = 2h`。静态构型可直接建格并用只读 `NeighborView3D` 求值。时间推进由 `Simulation::run` 驱动内部 `WcsphParticipant3D`，初始化显式提供流体初速和初始密度，格网随每步几何更新。[任务范围](../../docs/architecture/migration-roadmap.md#sph-cell-begin) · [现行 WCSPH 契约](../../docs/architecture/sph-3d-refactor-plan.md#现行单求解器契约) · [现行积分公式](central-difference-serial.md#时间离散与启动)

## 方法与对照

- 调用者提供指定的 `Kokkos::Serial` 实例、HostSpace 粒子字段和稠密格数预算。网格按 `floor(x/R)` 等三个轴向格号确定包围盒，检查容量，再按格号及完整 64 位稳定 ID 排序。设 `p = numeric_limits<real>::digits`，支持的坐标范围为 `−2^p R ≤ x < 2^p R`，超出时返回 `unsupported`。重复 ID、非有限坐标、非正或非有限质量、非法 ghost 标记及不够的格数预算均返回错误。[建格](../../src/methods/sph/neighbors/CellGrid.cpp)
- 独立建格或更新所得的 `CellGrid` 持有本构型的重排字段、只读格表、双向槽位置换及 owned 行映射。格表以源粒子数收尾，空格两端相等。`NeighborView3D` 对每个 owned 目标最多扫描 9 个连续 x 区间，覆盖裁剪后的 27 格。按当前坐标与闭支撑域筛选非自身粒子，ghost 只读。[遍历](../../src/methods/sph/neighbors/NeighborView3D.hpp)
- 对上述相邻格内的候选，两个精度均采用同一规则。以 `real` 计算分量差，沿 x、y、z 依次累加平方（y、z 使用 FMA），保留 `d² ≤ R²` 的非自身邻居。相隔两格的粒子不会进入候选集合。
- 输出行按 `owned_slots()` 映射回稳定 ID。密度包含一次自身贡献及各邻居的质量加权 M₄ 核贡献。无量纲核值按配置的 `real` 求值和累加，最后除以 `h³`。非有限或超过输出精度上限的结果使本次求值失败。[密度核](../../src/methods/sph/Density3D.cpp)
- 测试在原始输入上逐 owned 行扫描全部源，按舍入平方距离独立判断邻居，以稳定 ID 建立显式 CSR。逐行精确比较完整邻居集合并检查重复边，再沿 CSR 逐行用等价的截断幂形式计算参考密度。密度相对误差限为 `32 × (邻居数 + 1) × ε(real)`，涵盖输出舍入及不同累加顺序。[逐粒子测试](../../tests/methods/sph/cell_grid_tests.cpp)

## 跨步使用

首步调用 `CellGrid::build(exec, fields, max_cells)`。后续把本步全部粒子字段传给 `previous.update(exec, fields, max_cells)`，成功后按新格网的 owned 行数分配密度输出，并调用 `evaluate_density_3d(exec, next.neighbors(), output)`。相邻两步可同时保留，各自用本步的位置、质量重算密度。

| 本步变化 | 格表与槽位的处理 |
|---|---|
| 所有粒子均在原格，输入顺序相同 | 复用格表、ID、ghost 标记、owned 行及双向映射。按现有映射打包本步位置与质量。 |
| 只有输入顺序改变，或重排同时有格内移动 | 按新坐标定位格，在该格内按完整稳定 ID 查找旧槽位，验证一一对应并建立新的双向映射。格表与 owned 行仍共享。 |
| 任一 owned 或 ghost 粒子越格，成员或 ownership 改变 | 重新排序并构建格表、owned 行及双向映射。即使两个粒子交换了格子、各格计数相同，也会重建。 |

每次更新都校验字段及本次稠密格数预算。返回错误时旧快照仍可使用或重试。所有成功路径均在指定 Serial 实例上完成本步字段打包，再发布快照。邻居和密度按当前几何重新计算。[更新实现](../../src/methods/sph/neighbors/CellGrid.cpp)

## 复跑

使用已配置的 Kokkos Serial 测试构建。构建配置见[水箱诊断](hydrostatic-continuity-repair.md#复跑)。

```sh
cmake --build "$build" --target nexora_sph_tests
ctest --test-dir "$build" --no-tests=error -R 'Sph(CellGrid|Geometry3D|Verlet)[.]' --output-on-failure
```
