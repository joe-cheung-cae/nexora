# WCSPH 开顶静水箱轨迹诊断

轨迹驱动在单进程 Kokkos Serial 上推进三维 WCSPH，记录开顶水箱的压力误差、速度和穿墙事件。支持 `6³`、`12³` 和 `24³` 三档分辨率。**24³ 物理验收在 CTest 和 Serial CI 中暂停**，待高精度 SPH 算法引入后按原门限在 float Release 恢复。三档轨迹仍可手动运行和分析。[轨迹驱动](../../tests/methods/sph/hydrostatic_trajectory.cpp) · [验收配置](../../tests/methods/sph/CMakeLists.txt)

## 算例与推进

水箱边长 6 m，解析静水参考在顶面取零表压。粒距与 M₄ 核的平滑长度均为 $h = 6/n$，核支持半径为 $2h$。两层固定壁覆盖底部、四侧及交角。重力为 $(0,0,-9.81)$ m/s²，Tait 状态方程取参考密度 1,000 kg/m³、参考声速 80 m/s、指数 7。流体和壁均按各自格心高度的 Tait 静水密度赋质量 $m_i=\rho_*(z_i)h^3$。流体初速为零，并显式传入静水密度。[水箱几何与初态](../../tests/methods/sph/hydrostatic_tank_fixture.hpp)

`Simulation::initialize()` 初始化内部 `WcsphParticipant3D`。驱动通过 `Simulation::run(dt)` 逐步推进，每步取 $h/256$、声学步长上限的 90% 和下一输出时刻剩余时间中的最小值。声学 CFL 系数为 0.5。流体密度随连续性方程推进，Tait EOS 使用各步的粒子密度求表压，固定壁压力使用同期流体状态作 Adami 外推。解析静水剖面用于定义初态和评价误差。每次读取已提交状态时，驱动按稳定 ID 核对流体质量保持不变，完成最后一个输出时刻后调用 `Simulation::finalize()`。[积分公式](central-difference-serial.md) · [现行 WCSPH 契约](../../docs/architecture/sph-3d-refactor-plan.md#现行单求解器契约)

静水初态另有四组核插值诊断，直接调用 `CellGrid`、密度算子和 Adami 压力算子，测量建格后初始场的误差。[静水初态诊断](hydrostatic-initial-resolution.md) · [初态夹具](../../tests/methods/sph/hydrostatic_initial_tests.cpp)

## 输出与验收范围

| 文件 | 数据 |
| --- | --- |
| `steps.csv` | 初态及每个接受步的时间、步长、当步使用的 CFL 上限、全体流体的质量加权压力误差和速度 RMS、净加速度 RMS、箱内粒子数、累计穿墙粒子数和受控字节数 |
| `frames.csv` | 在 0、0.38671875、1.5625 和 2.34765625 s 记录所有流体粒子的稳定 ID、位置、密度、表压、速率、穿墙标记、质量和压力加速度 |
| `profiles.csv` | 四个输出时刻箱内粒子的六层分箱统计，包括质量加权的实测与解析平均表压 |
| `crossings.csv` | 相邻已接受位置之间判定的五个实体面向外穿越事件，记录稳定 ID、面及线段交点 |

汇总脚本从粒子帧重算箱内和逐层统计、从穿墙事件核对累计计数，并输出三份汇总 CSV。物理验收要求全体流体留在箱内并到达终点，终点箱内压力 RMS 误差不超过 2,943 Pa，全程流体速度 RMS 峰值不超过 $0.01\sqrt{9.81\times6}$ m/s（约 0.07672 m/s），五个实体面无向外穿越事件。常规 `nexora_sph_tank_trajectory_outputs` 测试用 `6³` 检查四种 CSV 的生成、已有数据保护和同目录并发写入保护。[汇总脚本](summarize_hydrostatic_trajectory.py) · [物理验收脚本](../../tests/methods/sph/HydrostaticTankAcceptance.cmake) · [输出回归](../../tests/methods/sph/TankTrajectoryOutputs.cmake)

## 复跑

从当前检出的仓库根目录执行。将 `Kokkos_DIR` 和 `GTest_DIR` 设为本地 Release Kokkos 5.2.2 Serial 和 GoogleTest 1.17.0 的 CMake 包配置目录。使用供应依赖时的同一编译器。下例生成 float Release 的 `6³` 轨迹与汇总，以新目录保存输出。[本地依赖供应](../../docs/architecture/serial-ci-validation.md#重跑)

```sh
out=$(mktemp -d)
build="$out/build"
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DNEXORA_ENABLE_MPI=OFF -DNEXORA_ENABLE_DOUBLE_PRECISION=OFF \
  -DKokkos_DIR="$Kokkos_DIR" -DGTest_DIR="$GTest_DIR"
cmake --build "$build" --target nexora_sph_tank_trajectory
ctest --test-dir "$build" --no-tests=error \
  -R '^nexora_sph_tank_trajectory_outputs$' --output-on-failure
trajectory="$build/tests/methods/sph/nexora_sph_tank_trajectory"
"$trajectory" 6 "$out/n6"
python3 validation/sph/summarize_hydrostatic_trajectory.py \
  "$out" --resolutions 6 --precision float --output-dir "$out"
```

另需对照分辨率时，运行 `"$trajectory" 12 "$out/n12"` 和 `"$trajectory" 24 "$out/n24"`，再将汇总脚本的参数改为 `--resolutions 6 12 24`。汇总文件位于 `$out`，名称为 `hydrostatic-trajectory-{summary,profiles,crossings}.csv`。

`2026-12-03T14:16:51+08:00` 在 macOS arm64、AppleClang 21.0.0、CMake 4.4.3、Ninja 1.13.2 和上述 Serial 依赖上执行了这段 float Release 命令。输出回归通过，`6³` 轨迹在 601 步到达 2.34765625 s，216 个流体粒子均留在箱内，实体面穿越为零。终点箱内压力 RMS 误差为 272.24 Pa，全程速度 RMS 峰值为 0.010715 m/s。
