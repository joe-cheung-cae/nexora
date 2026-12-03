# 三维开顶静水箱的初始核插值与静水平衡

四组静态构型测量 M₄ 核求和密度、Tait 表压和固定壁压力作用在 $t=0$ 的离散误差。固定 $h/\Delta x=1$，从 $6^3$ 加密至 $24^3$，全箱压力误差 RMS 从约 254 kPa 降至 127 kPa，净加速度 RMS 却从 $25.7g$ 增至 $51.4g$。这些值来自密度求和诊断。静水箱时间积分则显式输入解析初始密度，随后按连续性方程推进。[初态测试](../../tests/methods/sph/hydrostatic_initial_tests.cpp) · [静水箱轨迹](hydrostatic-continuity-repair.md)

![四档分辨率的压力误差和净加速度中截面](hydrostatic-initial-fields.png)

## 算例与实现

边长 6 m 的立方水箱开顶，液面高度 $H=6$ m。重力为 $\mathbf g=(0,0,-9.81)$ m/s²，参考密度 $\rho_0=1000$ kg/m³，声速 $c_0=80$ m/s，Tait 指数 $\gamma=7$。流体和固定壁均位于格心，质量为 $m_i=\rho_*(z_i)\Delta x^3$。底部、四侧和交角铺满 $2h$ 厚的壁层。质量按格心高度取 Tait 静水解，底部以下沿用该解，液面处表压为零。

$$
\rho_*(z)=\rho_0\left[1+\frac{(\gamma-1)g(H-z)}{c_0^2}\right]^{1/(\gamma-1)},\qquad
p_*(z)=\frac{\rho_0 c_0^2}{\gamma}\left[\left(\frac{\rho_*}{\rho_0}\right)^\gamma-1\right].
$$

夹具将流体和标为 ghost 的壁粒子合为一组源，用 `CellGrid::build` 建格。对同一只读 `NeighborView3D`，先调用 `evaluate_density_3d` 求和密度，再调用固定壁版本的 `evaluate_pressure_3d`，传入零壁加速度和重力。两个算子的输出均按 owned 流体行排列。测试通过 `owned_slots()` 将结果行映射回排序源槽及稳定 ID。[建格与字段读取](../../tests/methods/sph/hydrostatic_initial_tests.cpp) · [Adami 固定壁](adami-hydrostatic-serial.md)

## 误差量及连续参照

- 常数场权重和 $S_i=\sum_j\Delta x^3W_{ij}$ 包括流体自身及支撑域内的其他流体和壁源。连续参照 $I_i$ 是同一核在这些格子代表的连续体积上的积分。$S_i-I_i$ 衡量粒子求积误差，$I_i-1$ 衡量自由面截断。填满侧壁和底部交角后，支撑球只可能被顶部截断。
- 令 $s=(H-z_i)/h$，$L_a=\max(a-s,0)$。积分核的球冠得到 $I(s)=1-[F(2)-4F(1)]/2$，其中 $F(a)=sL_a^5/20+L_a^6/60$。在自由面 $I(0)=0.5$，在 $s\ge2$ 时 $I=1$。另用线性场 $f=z$ 的核梯度估计和解析梯度 $\mathbf e_z$ 比较，检查一阶场再现误差。[分区、深度及探针汇总](../../tools/summarize_sph_initial.py)
- 表中压力误差以 $p_i-p_*(z_i)$ 计算，净加速度取 $\|\mathbf a_{p,i}+\mathbf g\|$，两项均按流体粒子质量加权求 RMS。归一化使用 $g=9.81$ m/s²。测试按整数格点独立枚举核支撑，逐行核对邻居数、核权重、线性场梯度和密度，并用独立 Tait 表达式核对压力。四档全箱压力及净加速度的回归容差分别为 2 Pa 和 $0.002g$。[逐粒子及全箱校验](../../tests/methods/sph/hydrostatic_initial_tests.cpp)

## 按分辨率及区域的实测值

以下取自 Kokkos 5.2.2 Serial、Release double 的四档初态输出，复核于 `2026-12-03T14:19:16+08:00`，使用 macOS 27.2.1 arm64 与 Apple Clang 21.0.0。

| 工况 | 流体 / 壁粒子数 | $\Delta x$ / $h$ (m) | 全箱压力误差 RMS (kPa) | 全箱净加速度 RMS / $g$ | 自由面区压力误差 RMS (kPa) |
|---|---:|---:|---:|---:|---:|
| $6^3$ | 216 / 584 | 1 / 1 | 253.97 | 25.698 | 440.55 |
| $12^3$ | 1,728 / 1,856 | 0.5 / 0.5 | 179.15 | 36.348 | 439.65 |
| $24^3$ | 13,824 / 6,560 | 0.25 / 0.25 | 126.52 | 51.405 | 439.20 |
| $24^3$ 固定 $h$ 对照 | 13,824 / 14,848 | 0.25 / 0.5 | 193.66 | 68.349 | 475.27 |

自由面区取 $H-z<2h$。前三档中，这一区域所占粒子数从 $1/3$ 降到 $1/12$，区内压力误差 RMS 仍约 440 kPa。全箱平均误差的下降因此不能替代自由面逐层检查。固定 $h=0.5$ m，从 $12^3$ 加密至 $24^3$，内部支撑格点从 33 增到 257（含自身及截止处的零权重点），最靠近自由面的粒子则从 $d/h=0.5$ 移到 $0.25$，连续核截断更强。相同物理位置的探针可单独比较粒子求积误差。[区域和分层汇总 CSV](hydrostatic-initial-regions.csv)

## 基线与复跑

从仓库根目录使用本地 Release Kokkos 5.2.2 Serial 和 GoogleTest 1.17.0 包，将 `Kokkos_DIR`、`GTest_DIR` 指向各自的 CMake 包目录。下面的 Release double 配置导出四组共 29,592 行流体数据，并从同一份逐粒子数据生成分区统计。探针另外按相同物理位置求和。

```sh
out=$(mktemp -d)
build="$out/build"
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DNEXORA_ENABLE_MPI=OFF -DNEXORA_ENABLE_DOUBLE_PRECISION=ON \
  -DKokkos_DIR="$Kokkos_DIR" -DGTest_DIR="$GTest_DIR"
cmake --build "$build" --target nexora_sph_tests
NEXORA_SPH_HYDROSTATIC_INITIAL_CSV="$out/particles.csv" \
  "$build/tests/methods/sph/nexora_sph_tests" \
  --gtest_filter=SphHydrostaticInitial.ConventionalMassFourCases
python3 tools/summarize_sph_initial.py "$out/particles.csv" "$out/regions.csv" \
  --matched-probes "$out/probes.csv"
```
