# 开顶静水箱的三档轨迹对照

`nexora_sph_tank_trajectory` 支持 $6^3$、$12^3$ 和 $24^3$ 个流体粒子。三档共用边长 6 m 的开顶水箱、物理时间、固定壁和材料参数。粒距与平滑长度均取 $h=6/n$，分别为 1、0.5 和 0.25 m。流体和壁按各自格心高度赋质量 $m_i=\rho_*(z_i)h^3$。流体显式输入静水密度、初速为零。[水箱几何与初态](../../tests/methods/sph/hydrostatic_tank_fixture.hpp) · [轨迹驱动](../../tests/methods/sph/hydrostatic_trajectory.cpp)

## 同时刻关键帧

驱动通过 `Simulation::run(dt)` 推进内部 `WcsphParticipant3D`。在下一帧之前，每步取 $h/256$、已接受声学上限的 90% 和距该帧剩余时间中的最小值。三档在 0、0.38671875、1.5625 和 2.34765625 s 各写出一次完整的已提交粒子场。用 `frames.csv` 的稳定 ID 在同一工况内对齐粒子。跨分辨率比较使用相同的物理时刻和高度分区。[时间积分](central-difference-serial.md)

## 压力、速度及穿墙对照

- **压力与速度。** `steps.csv` 给出每个接受步全体流体粒子的压力误差 RMS、速度 RMS 与最大速度。两项 RMS 都按质量加权。解析压力取粒子实际高度的 Tait 静水值，高于开口处取零表压。终点仍在箱内的粒子另作统计。
- **穿墙。** `crossings.csv` 按稳定 ID 连接相邻两个已接受位置，记录与底面或四个有限侧面相交的向外穿越。事件的 `time` 是本步终点，`fraction` 是交点在线段上的比例。同一粒子可多次穿越，也可能返回箱内。比较分辨率时，累计穿墙粒子占比按 ID 去重，再除以该档的初始流体粒子数。
- **终点静水压力剖面。** `profiles.csv` 按相同的 1 m 高度区间汇总各帧箱内粒子的数量、质量、实测与解析平均表压、净加速度 RMS。对照剖面时同时读取各层的粒子数和质量。空层没有压力均值。[诊断实现](../../tests/methods/sph/hydrostatic_trajectory.cpp) · [汇总脚本](summarize_hydrostatic_trajectory.py)

## 复跑

按[静水箱轨迹复跑](hydrostatic-continuity-repair.md#复跑)构建驱动，为三档指定各自的新输出目录，再按相同精度汇总。当前 $24^3$ 物理验收在 CTest 和 Serial CI 中暂停，可显式运行作分辨率对照。[验收配置](../../tests/methods/sph/CMakeLists.txt)
