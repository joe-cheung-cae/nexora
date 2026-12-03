# 三维 WCSPH 的 Adami 固定壁

开顶静水箱用固定壁粒子覆盖底面、四侧及其交角。壁粒子提供邻域中的压力作用，位置保持在给定的参考坐标。流体粒子拥有密度、表压、压力加速度和速度结果行。[水箱夹具](../../tests/methods/sph/hydrostatic_tank_fixture.hpp)

## 算法与状态

仓内 C++ 调用方将固定壁的位置、质量和稳定 ID 组成 `FixedWallParticles3D`，传给 `WcsphParticipant3D`。流体全部为 owned 粒子，初速和显式初始密度按流体输入顺序排列。流体和壁粒子的稳定 ID 在两组之间也须互异。以下为水箱驱动的装配方式。[参与者接口](../../src/participants/sph/WcsphParticipant3D.hpp) · [完整驱动](../../tests/methods/sph/hydrostatic_trajectory.cpp)

```cpp
sph::WcsphVerletParameters parameters{
    {1000, 80, 7}, real{0.5}, {0, 0, real(-9.81)}, h};
sph::FixedWallParticles3D walls{wall_positions, wall_masses, wall_ids};
sph::WcsphParticipant3D water(fluid_fields, max_cells, parameters,
                              initial_velocity, initial_density, walls);
Simulation simulation(water);
```

初始化和每个步末都用该时间层的流体密度求 Tait 表压。对参与受力的固定壁粒子 $b$，以相邻流体粒子 $f$ 的核权重外推壁压，再由逆 Tait 关系求壁密度，

$$
p_b=\frac{\sum_f W_{bf}[p_f+\rho_f\,\mathbf g\cdot(\mathbf x_b-\mathbf x_f)]}
          {\sum_f W_{bf}},\qquad
\rho_b=\rho_0(1+p_b/B)^{1/\gamma},\qquad B=\rho_0 c_0^2/\gamma .
$$

壁源以 $p_b/\rho_b^2$ 参与流体的对称压力梯度求和。流体通过连续性方程推进密度，固定壁的速度和加速度均为零。积分时将恒定重力加到压力加速度上。`visit_committed_rows` 读出的 `pressure_acceleration` 只含压力项。若壁压无法得到有限正的壁密度，本次求值失败并保留已提交状态。[壁压和系数](../../src/methods/sph/AdamiWallPressure3D.cpp) · [压力求和](../../src/methods/sph/Pressure3D.cpp) · [时间积分](central-difference-serial.md)

## 验证与复跑

固定壁回归独立遍历流体和壁粒子，核对壁压、逆 Tait 系数与逐流体压力加速度。跨步用例按稳定 ID 比较受力。无正壁密度的用例检查失败后的已提交状态。[固定壁测试](../../tests/methods/sph/adami_wall_tests.cpp)

在已配置的 Serial 测试构建中运行固定壁回归。静水箱轨迹使用同一固定壁实现，其构建、运行及物理验收范围见[轨迹复跑](hydrostatic-continuity-repair.md#复跑)。

```sh
cmake --build --preset cpu-debug --target nexora_sph_tests
ctest --preset cpu-debug --no-tests=error -R 'SphAdamiWall\.' --output-on-failure
```
