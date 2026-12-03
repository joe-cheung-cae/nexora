# 三维 WCSPH 重构 Serial 验收

以下 M0–M5 与后续复审记录对应当时使用窗口接口的版本。现行单求解器的步长准入、有限轨迹终点和状态发布约定见[WCSPH 现行契约](../../docs/architecture/sph-3d-refactor-plan.md#现行单求解器契约)。

下文的一维固定 CSR 测试和 benchmark 是已移除夹具的历史记录。移除后的复验于 `2026-12-03T14:09:24+08:00` 完成。macOS arm64、AppleClang 21.0.0 和 Kokkos 5.2.2 Serial 的 Debug、Release 均通过 float 198 项、double 196 项 CTest，含搬迁安装消费、三维格网的独立 CSR 对照及通用拓扑的独立列重排。[三维格网测试](../../tests/methods/sph/cell_grid_tests.cpp) · [通用拓扑测试](../../tests/data/entity_topology_tests.cpp)

## M0 固定对照

实施起点为 `bbc301cad481ce6e85706f139398027dbf823e10`。集成分支从 `de1f36cade3a2b6208ef2c78449ffbe52041e92a` 创建。这两次提交的差异仅为重构计划。按计划所列路径复算原实施补丁，SHA-256 为 `12838aaebeac7c2200ee1e28ee16eeea7232125ba950c9734233371a0270424f`。[迁移计划](../../docs/architecture/sph-3d-refactor-plan.md#m0-固定对照)

在 Apple M2 Pro、macOS arm64、Apple Clang 21.0.0、C++20、CMake 4.4.3 和 Ninja 1.13.2 上执行。使用已校验的本地 Kokkos 5.2.2 Serial-only 和 GoogleTest 1.17.0，MPI 关闭，测试开启。源码由两个冻结提交分别导出，使用匹配构建类型的依赖。分别以 `ctest --show-only=json-v1` 保存发现列表，再按一维及三维 SPH 目标的完整前缀执行。

| 源码 | Serial 配置 | 一维 / 三维 | 完成时间 |
|---|---|---:|---|
| 历史数值对照 `ce54294` | Release double | 7/7 · 56/56 | 2026-11-24T14:24:19+08:00 |
| 实施起点 `de1f36c` | Debug float | 7/7 · 59/59 | 2026-11-24T14:24:37+08:00 |
| 实施起点 `de1f36c` | Release double | 7/7 · 58/58 | 2026-11-24T14:24:19+08:00 |

实施起点两份三维清单的唯一差异为 float 专用的 `nexora_sph_tests.SphVerletWindow.DriftJustAboveFloatRangeCannotRoundBackToLargestPosition`。快照调用分布在连续性、Adami、Verlet 窗口、静水初态和轨迹驱动。现有无密度入口由静水初态、未注册的旧水箱诊断及窗口初态测试调用。四组静水初态为 6³/h=1、12³/h=0.5、24³/h=0.25 和 24³/h=0.5，保留独立参考的邻居数、核矩、密度、压力 RMS 及归一化净加速度 RMS 判据。[静水初态记录](hydrostatic-initial-resolution.md)

两个源码起点分别用 Release double 运行 `nexora_sph_tank_trajectory 6 <目录>`。每次推进 601 步至 2.34765625 s，216 粒子均在箱内，穿墙事件为零。两次生成的四份文件与历史归档逐字节一致，`steps.csv` 的受控字节为初态 54,292 B、后续各步 101,076 B。

| 文件 | SHA-256 |
|---|---|
| `frames.csv` | `177a2246a90999b05a9efb8064914c14a392010339bcc8fb22e5eb2ef9632c0f` |
| `profiles.csv` | `336429a339f7809485c99e8f668c59031db9710383fa394b32e2fa27fe66afe0` |
| `crossings.csv` | `5958d4e75856c981c1518a2dbae5bfe07fd6d20ac9347eafc40a8b7b48694bba` |
| `steps.csv` | `9a83a2724f2fe5d4bf786eb44be96f1fc57c5d4af263b20364027a46ef04cfc3` |

使用同一驱动及生产库另行测量 Kokkos Tools 事件。下表的 Kokkos 峰值包含调用方输入和 Kokkos 内部 scratch。显式 fence 计入总数。六个积分缓冲均于首步各分配一次，第二步均复用。两份基线的分配、复制及峰值在所列采样点一致，自首步起总 fence 数有差异。历史双粒子同格窗口的原拒绝限为 170/290 B，原成功限为 290/514 B（float/double）。

| 采样 | 分配 / 释放 | 深拷贝次数 / 字节 | 总 fence 历史 / 实施 | Kokkos 峰值 B |
|---|---:|---:|---:|---:|
| 初始化 | 21 / 8 | 0 / 0 | 18 / 18 | 143,448 |
| 第 1 步 | 17 / 11 | 2 / 4,928 | 22 / 20 | 203,096 |
| 第 2 步 | 9 / 9 | 1 / 1,728 | 20 / 18 | 196,696 |

历史 6³ 轨迹的全程成功预算下界为 133,076 B，低 1 B 时首步预算拒绝。历史数值文件由独立代理从冻结提交复现，集成方复核 Git 摘要及两份运行清单。原始发现列表、构建及运行日志、CSV、Kokkos 事件和预算探测记录位于本机 `results/sph-refactor-execution/`。[历史轨迹](hydrostatic-continuity-repair.md#solver-cleanup-trajectory)

## M1 EOS 与固定壁采样

Tait EOS、Adami 外推和固定壁运动学进入方法目标。压力共享同一对称力核，普通 ghost 按自身支撑域重构。新增 `nexora_sph_tests.SphAdamiWall.WallPressureAndForcesMatchIndependentReference`，逐输入独立对照 double 壁压、窄化后系数、流体表压及加速度。依赖守卫和安装消费限制新私有头。

Serial 验证器在禁网环境执行。Debug float 在 2026-11-24T14:30:00+08:00 完成，常规 CTest 133/133，搬迁消费 1/1，三维发现 60 项。Release double 在 2026-11-24T14:29:44+08:00 完成，常规 CTest 131/131，搬迁消费 1/1，三维发现 59 项。两组一维均 7/7，依赖检查和 Reference Decimal oracle 均通过。Release double 的 6³ 轨迹复现三份完整 CSV 及 `steps.csv` 的所有数值列，受控字节逐步增加 23,360 B，对应 584 个固定壁记录各 40 B。

独立审查在 Release double 另跑 20 项 Adami、压力与连续性用例，未发现需修复问题。单独删去异 ID 重合流体的 `W(0)` 后，新用例在两份输入均检出壁压、系数和加速度误差。恢复原实现复测通过。验证器与审查日志位于本机 `results/sph-refactor-execution/m1/`。

## M2 查询视图与格网准入

密度、压力、连续性与 Adami 共用同阶段的只读邻域查询。格网在分配前分别预留排序字段、索引、探测排列及排序键。按 ID 的版本比较先预留两张 scratch 表。独立 CSR、显式回调原序、等质量与不等质量解析场和受控分配事件都进入回归。

合并 M1 与 M2 后两组依赖守卫均通过。Debug float 执行一维 7/7、三维 66/66，于 2026-11-24T14:35:41+08:00 完成。Release double 执行一维 7/7、三维 65/65，于 2026-11-24T14:35:28+08:00 完成。六项新增格网用例的完整名称均登记于 Serial 验证器。反转记录顺序的隔离负对照命中断言。八粒子重排仅余 63 B 时两张表均未分配，成功重建与比较的受控峰值为 float 880 B、double 1,136 B。

独立审查发现格网和查询默认赋值可能先释放旧票据，已改为交换整组所有权，逐条释放回调核实受控额度。合并预检发现压力反表仍引用旧格网类型，已接到查询索引型别，并补齐移除间接包含后的显式依赖。独立 Release double 复验通过 42 项相关用例。发现清单、两个配置的执行记录、审查复验及负对照位于本机 `results/sph-refactor-execution/m2/`。

## M3 步进、几何与同步读取

`WcsphStep3D` 持有派生格网及六个积分缓冲，`WcsphParticipant3D` 持有输入槽几何、受控行表、四字段和窗口。初始化与试算在建格后按同一行序签发写授权。读口同步复制粒子值，格网驱逐后按输入槽重建并核对源映射和 owned 行序。独立全扫描覆盖两端速度、邻居、密度率、半踢、校正和终踢，跨格发布和撤销后与直接运行逐行比较。

Debug float 和 Release double 分别通过 SPH 74/74 与 73/73，含一维 7/7。依赖守卫均通过，完成时间分别为 2026-11-24T14:41:06+08:00 与 2026-11-24T14:40:39+08:00。四组静水初态合计 29,592 粒子行与各自的旧路径 CSV 逐字节一致。Release double 6³ 固定壁三份完整 CSV 与 M0 相等，`steps.csv` 除受控字节列外逐字节相等。

| 双粒子同格，32 条记录，dt=0.125 | float B | double B |
|---|---:|---:|
| M0 初态 | 146 | 242 |
| 新初态 / 初始化峰值 | 154 / 170 | 250 / 266 |
| 首试算 / 热步峰值 | 290 / 290 | 498 / 498 |
| 主动恢复后再三次提交的最低额度 | 290 | 498 |
| 低 1 B 的拒绝额度 | 289 | 497 |
| 原成功额度 | 290 | 514 |

原拒绝额度 170/290 B 仍可初始化并在两次预算拒绝后恢复。原成功额度通过主动恢复及三次提交，完成后票据归零。宽裕预算的热步复用六个缓冲，格网及工作区驱逐后继续逐行读取。

首次集成检查发现初态和试算的签发次序不同，已按附录 A.3 分别核对。独立生命周期复核发现预提交失败时数值分配已释放而票据仍存续，已让票据跟随局部持有者并在失败清理时归还。两组 SPH、实际格网驱逐重建、初态 CSV、容量和恢复验收已复跑。原始日志与 GoogleTest 容量属性位于本机 `results/sph-refactor-execution/m3/`。

## M4 真实窗口与构建边界

两种同步读口覆盖正常结束、开窗期间拒绝、回调重入及异常后归还授权。直接驱动时回调内拒绝 finalize 后仍可提交。Simulation 驱动时同一调用使协调器转为 failed，外层读取完毕后再次 finalize 成功。真实预提交后的主动恢复、原步重放、缩步和合法发布均对照独立同起点运行。

在独立 CTest 进程中观测到预提交发起 21 次宿主内存申请，共 3,344 B。两配置逐点注入一次 `bad_alloc`，每个失败均回收候选四字段及行表并保留提交时钟、版本、CFL 和材料值。正常发布复用候选的五个分配地址，四份新授权重签，不增加 Kokkos 数值分配或复制。测试将宿主故障限制在真实预提交，不覆盖 Kokkos 析构时的内部标签分配。

固定壁预算拒绝用例实测初始化 / 试算峰值为 float 334/554 B、double 462/850 B。生效额度 342/590 B 下，两份 Verlet 缓冲完成分配，格网复用所需的 48/96 B 预留差 1 B，拒绝前未分配新格网字段。归还独立占额票据后，重试的真实起点和终点邻居、已提交流体与壁值均匹配直接运行。double 的晚期数值失败已完成候选写入及漂移至 128，CFL 拒绝使预提交调用为零，缩到 `2^-508` 后提交位置 2、速度 `2^510`、上限 `2^-511`。

分支复验的 Debug float 和 Release double 各通过 85/85 项，覆盖一维、三维、Simulation 及搬迁安装消费者，分别完成于 2026-11-24T14:44:02+08:00 和 2026-11-24T14:44:00+08:00。独立评审及隔离环境两组各通过 34 项相关回归。Release float 在独立源码目录关闭测试后，移走一维夹具 C++ 源和头并保留已配置的 CMake 清单，两个三维私有目标及默认构建均通过。还原夹具后显式构建并运行一维 benchmark，完成于 2026-11-24T14:41:38+08:00。执行日志、安装、宿主与受控字节计量位于本机 `results/sph-refactor-execution/m4/`。

## M5 指定轨迹壁

固定壁和规定轨迹壁可以分组共存，粒子质量始终按稳定 ID 取输入值。步进器用组内历时驱动平移及固定轴旋转，同时保留切向、向心加速度与实际采样速度。试算先核验未折返的组内跨度和误差，然后进行终点采样及下一步认证。相位、认证上限、几何和四字段同版提交，复合步长为声学 CFL 与各运动组上限的最小值。

混合壁及空流体用例复跑了 ID／组排列、真实两端邻居、连续性密度率、Adami 壁压与流体受力。绝对时钟 `2^52` 的窗口按原请求时长 0.75 推进，两种时钟的本地运动和场值一致。组内三个舍入反例均在终点取样前拒绝，有限域右端在成功取样后仍须认证正的后续时长。主动恢复和预提交后的恢复均核对实际提交壁位置、相位、认证上限、版本及重试结果。

独立审查复现了负初相位的周期折叠和有限域宽度向外舍入。修复后周期反例的采样相位为 0.75，有限域反例在采样前拒绝。复审同时核对了回调重入、非标准异常恢复、空函数指针、闭包计费和极端有限轴方向。轨迹回调支持可计量的平凡值捕获，外借参数须覆盖轨迹生命周期，同一时间的采样结果在重放中应一致。8 KiB 值捕获在 2,048 B 额度下于壁粒子分配前拒绝，额度全数回收。[独立复审证据](../../results/sph-refactor-execution/m5/independent/results.txt)

往返活塞拒绝整周期请求，按 1/32 连续提交 32 步。起点、中点和终点的实际邻居序列依次为空、ID 29、空。独立 binary64 RK4 以 1/8192 细步运行，1/4096 复算在这两个采样点与其差异低于 `4e-14`。实测最大绝对误差如下，double 两项误差随着步长减半逐次降低。

| 配置 | 步长 | 最大密度误差 | 最大速度误差 |
|---|---:|---:|---:|
| float | 1/32 | 1.40608e-6 | 1.15829e-6 |
| float | 1/64 | 6.90828e-7 | 3.06203e-7 |
| float | 1/128 | 8.34465e-7 | 7.83779e-8 |
| double | 1/32 | 1.43719e-6 | 1.14312e-6 |
| double | 1/64 | 3.59759e-7 | 2.78726e-7 |
| double | 1/128 | 8.93663e-8 | 7.23261e-8 |

### 最终固定壁对照与资源

Release double 6³ 轨迹于 2026-11-24T14:51:07+08:00 完成。601 步到 2.34765625 s，216 粒子全部在箱内。三份轨迹 CSV 逐字节复现 M0，`steps.csv` 仅剔除 `controlled_bytes` 后逐字节复现。正常额度下，六个积分缓冲在首步各分配一次，后续 600 步均复用。逐步受控字节已单列。

| 采样 | 受控峰值 M0 / M5 B | Kokkos 峰值 M0 / M5 B | 分配 / 释放 M0 → M5 | 深拷贝次数 / 字节 | fence M0 → M5 |
|---|---:|---:|---:|---:|---:|
| 初始化 | 73,268 / 141,044 | 143,448 / 191,896 | 21/8 → 24/5 | 0 / 0 | 18 → 22 |
| 第 1 步 | 157,300 / 229,332 | 203,096 / 280,184 | 17/11 → 19/17 | 2 / 4,928 | 22 → 35 |
| 第 2 步 | 150,900 / 190,132 | 196,696 / 240,984 | 9/9 → 11/11 | 1 / 1,728 | 20 → 28 |

初态常驻从 54,292 增至 111,444 B，增量对应壁记录 23,360 B、组配置 128 B、行表 864 B 和初态独立输入序几何 32,800 B。随后 601 个发布点从 101,076 增至 125,428 B，各步增量为壁记录、组配置与行表。首步还保活旧的独立初态几何，压力峰值同时持有 19,200 B 壁加速度、新行表与旧恢复点，终速 5,184 B 在其后才申请。宽裕额度下后续 600 步的受控峰值均为 190,132 B。全轨迹最低成功额度由 133,076 增至 201,748 B，两边低 1 B 均在首步预算拒绝。最终紧预算减少的 27,584 B 对应可驱逐的 stage、旧槽反表、两份率及校正密度。受控峰值来自隔离副本的预算记录探针，Kokkos 峰值同时计入调用方输入和运行时 scratch。

历史与最终可执行文件以相同配置交替做七对完整轨迹计时，各先预热一次。历史端到端中位数 247.648 ms，最终 274.980 ms，逐对差值中位数 26.591 ms，含 CSV I/O。计时完成于 2026-11-24T14:53:24+08:00。[逐步字节对照](../../results/sph-refactor-execution/final/trajectory-controlled.csv) · [七对计时原始值](../../results/sph-refactor-execution/final/paired-timing.csv)

### 最终全仓验证

同一工具链与离线依赖下，用 `tools/validate_serial.py verify --precisions float double --require-network-blocked` 分别运行 Debug 和 Release。四组均通过依赖守卫、Reference Decimal oracle、完整 CTest 和单独执行的搬迁安装消费。每组发现并执行一维 7 项与三维 87 项，必跑清单由 CTest JUnit 逐名核对。

| Serial 配置 | 常规 CTest | 搬迁安装 | 完成时间 |
|---|---:|---:|---|
| Debug float | 160/160 | 1/1 | 2026-11-24T14:51:39+08:00 |
| Debug double | 159/159 | 1/1 | 2026-11-24T14:52:40+08:00 |
| Release float | 160/160 | 1/1 | 2026-11-24T14:51:27+08:00 |
| Release double | 159/159 | 1/1 | 2026-11-24T14:52:16+08:00 |

最终源码的独立 Release float `BUILD_TESTING=OFF` 复跑也通过。暂移一维夹具 C++ 源和头后，两个三维私有目标及默认构建成功。还原后显式构建并执行一维 benchmark，完成于 2026-11-24T14:51:34+08:00。未登记到 CTest 的旧水箱源另做 Release double 语法编译检查。执行级证据位于本机 `results/sph-refactor-execution/`，其中 `final/` 保存四配置发现清单、JUnit、Decimal、安装、6³ CSV 与关闭测试的构建日志。

## 复审跟进一　有符号整格号

建格预检、重排和邻域查询使用同一坐标到格号转换。普通坐标用 FMA 修正商在非二进制格宽边界上的舍入。大坐标拆成整数块号和块内格号，以 `std::int64_t` 合成结果。格号范围为 `[-2^63, 2^63)`，用格宽的精确二次幂倍数检查坐标。

Release double 下，`h=0.75`、`x={2^54,2^54+4}` 与整体右移 4 的两组几何各占 4 格。两组均在额度 3 拒绝、额度 4 成功。回归还核对镜像后的负格、格偏移和源 ID 次序，以及有符号端点内外的准入和实际邻居。两项新用例登记到 Serial 验证器。

独立审查在 75,077 对 binary64 输入上用精确有理数对照，修复前的浮点格号路径出现 18,984 处差异，修复后差异为零。集成方另以 UBSan 运行 38,610 个输入，36,585 个整格号精确匹配，2,025 个越界坐标均按约定拒绝。原始探针与日志位于本机 `results/sph-refactor-followup/grid/`。

Kokkos 5.2.2 Serial 下 Debug float 和 Debug double 分别通过全部 27 项格网 CTest。独立 Release double 构建复跑了这 27 项及窗口用例。独立审查未发现需修复的问题。

## 复审跟进二　Simulation 窗口重入

保留已安装的 `SimulationState` 和 `state()` 接口。`created`、`initialized`、`prepared`、`window_open`、`trial_advanced` 分别允许初始化、准备、开窗、试算和提交。`failed` 仍允许转发 `finalize()` 做清理，`finalized` 拒绝再次转发。首次试算失败并按原步长重新开窗，与首次试算成功但尚未提交，可以有相同的 `TimeState` 和窗口区间，却只有后者可以提交。`ParticipantIF` 没有生命周期查询。CLI 通过返回状态与时间控制运行，真实参与者回归和协调器测试使用公开阶段查询。

协调器用一个作用域标记记录正在执行的生命周期操作。运动轨迹回调可读取公开阶段和时间，嵌套的恢复、关闭或试算会在修改协调器或调用参与者前返回 `invalid_state`。传播这一返回值时，外层试算恢复已提交检查点，保持已接受时间、步数和壁数据，随后缩步一半可成功提交。忽略嵌套拒绝时外层原步正常提交。真实参与者恢复返回相同错误码时，协调器仍进入 `failed`。已提交行读取回调从协调器操作外请求关闭，保留参与者拒绝、协调器进入 `failed`、读取结束后重试关闭成功的流程。

新增真实运动壁用例在基线出现嵌套恢复破坏外层回滚的失败。修复后 Debug float 通过 8 项相关回归，独立 Release double 构建通过格网和生命周期共 35 项，并另用真实运动壁驱动复核嵌套恢复和关闭的传播与忽略。独立审查未发现需修复的问题。日志和探针位于本机 `results/sph-refactor-followup/`。

### 两项改动的四配置验证

使用 macOS arm64、AppleClang 21.0.0.21000401、Ninja 和本地 Kokkos 5.2.2 Serial、GoogleTest 1.17.0。Debug 和 Release 均执行 `tools/validate_serial.py verify --precisions float double --require-network-blocked`。每组通过目标图依赖守卫、Reference Decimal oracle 和搬迁安装消费。各组 CTest 清单与两份 JUnit 逐名相符，其中三维 SPH 90 项、一维固定 CSR 7 项，三项新增回归均执行。

| Serial 配置 | 常规 CTest | 搬迁安装 | 完成时间 |
|---|---:|---:|---|
| Debug float | 163/163 | 1/1 | 2026-11-24T15:38:14+08:00 |
| Debug double | 162/162 | 1/1 | 2026-11-24T15:39:14+08:00 |
| Release float | 163/163 | 1/1 | 2026-11-24T15:38:00+08:00 |
| Release double | 162/162 | 1/1 | 2026-11-24T15:38:48+08:00 |

### 关闭测试的构建与固定壁轨迹

独立 Release float `BUILD_TESTING=OFF` 构建通过两个三维私有目标、Simulation、默认构建及目标图守卫，完成于 2026-11-24T15:38:41+08:00。Release double 6³ 固定壁轨迹于 2026-11-24T15:37:14+08:00 完成，601 步推进至 2.34765625 s。`frames.csv`、`profiles.csv`、`crossings.csv` 与 M0 基线逐字节相同。`steps.csv` 剔除 `controlled_bytes` 后逐字节相同，受控字节和 M5 记录一致。矩阵、关闭测试的构建、轨迹与 CSV 比对日志均位于本机 `results/sph-refactor-followup/`。

## 复审跟进三　私有头依赖守卫

守卫读取字面 include 的分隔符。绝对路径直接查找，引号包含先查引用文件所在目录，规范的 `methods/` 和 `participants/` 路径沿用 `src` 根。实际命中的私有头按仓内身份套用原有白名单。公开头、退役头和无法解析的相对遍历仍按原规则检查。依赖额外 `-I` 解析的非规范尖括号遍历仍由遍历规则拒绝。

在从 `86b39a0` 导出的隔离副本中生成 Debug Serial CMake 目标图，从实际 `adami_wall_tests.cpp` 调用完整 `tools/check_dependencies.py --graph`。独立审查用另一隔离副本和 Debug double 目标图复跑 15 项。

| 包含方式 | 基线退出码 | 修复后退出码 |
|---|---:|---:|
| 原始规范路径 | 0 | 0 |
| 引号相对路径引用获准的 `AdamiWallPressure3D.hpp` | 1 | 0 |
| 引号绝对路径引用禁止的 `WcsphStep3D.hpp` | 0 | 1 |
| 尖括号绝对路径引用同一头 | 0 | 1 |

分别停用相对路径例外和绝对路径查找后，完整入口均因内置回归退出 1。隔离复验于 2026-11-24T16:54:23+08:00 完成。四种 Serial 目标图、Release `BUILD_TESTING=OFF` 构建与目标图守卫、Release double 搬迁安装消费（1/1）均通过。执行记录位于本机 `results/sph-refactor-followup/private-include-guard/compact/`。

## 非有限值检查清理

运动壁按实际分支求运动学，纯平移允许未使用的旋转轴和中心含 NaN。WCSPH 在数值写入处报告窄化失败，密度校正统一拒绝两端非有限率造成的无效密度，终速写入同时归约声学 CFL 所需的最大速度平方。Reference 的候选值检查并入更新归约，纯置换去除逐元素复查。`TimeConstraint::available` 表示约束可用性，可用约束的零上限表示有限时间域已耗尽。[现行 WCSPH 契约](../../docs/architecture/sph-3d-refactor-plan.md#现行单求解器契约) · [步长契约](../../include/nexora/participant/TimeConstraint.hpp)

Apple M2 Pro arm64，macOS 27.2.1，AppleClang 21.0.0，CMake 4.4.3，Ninja 1.13.2。使用本地 Kokkos 5.2.2 Serial 和 GoogleTest 1.17.0，Debug、Release 使用各自配套安装。四套均通过依赖守卫、Reference 80 位 Decimal 对照和 CTest，其中包含搬迁安装消费和 CLI 测试。

| Serial 配置 | CTest 通过 | 失败或跳过 | 完成时间 |
|---|---:|---:|---|
| Debug float | 165/165 | 0 | `2026-11-25T10:47:15+08:00` |
| Debug double | 164/164 | 0 | `2026-11-25T10:47:15+08:00` |
| Release float | 165/165 | 0 | `2026-11-25T10:47:01+08:00` |
| Release double | 164/164 | 0 | `2026-11-25T10:47:09+08:00` |

Release 配对计时从 `2026-11-25T10:47:22+08:00` 至 `2026-11-25T10:48:16+08:00`。基线取自本轮改动前的本地源码副本。两边使用同一工具链、Kokkos 安装和 `-O3 -DNDEBUG`，每个工况 7 对，交替执行前后顺序。建格和可复用的独立 `CellGrid::update` 使用 32³ 个源槽，预热 10 次后每次计量 500 个操作。完整步用 20³ 流体粒子，混合壁另有固定壁与规定轨迹壁各 800 粒子。预热 3 步后每次计量 40 个 `Simulation::run` 完整步，排除初始化、结束和 I/O。在各工况与精度内，前后格索引和字段或已提交数值状态的校验值全部相同。

| 工况 | float 前 → 后，ms | float 成对变化 | double 前 → 后，ms | double 成对变化 |
|---|---:|---:|---:|---:|
| 从输入建格 | 1.460 → 1.309 | −10.4% | 1.331 → 1.259 | −5.5% |
| 独立格网更新 | 0.570 → 0.522 | −9.8% | 0.575 → 0.512 | −11.5% |
| 无壁完整步 | 8.687 → 8.654 | −0.9% | 8.171 → 7.979 | −2.3% |
| 混合壁完整步 | 11.803 → 12.302 | +2.3% | 11.377 → 11.134 | −1.6% |

耗时为每操作的批次平均值取中位数。成对变化为每对后／前耗时比例的中位数减一。此平台测量未固定 CPU affinity 或频率。

float 混合壁另于 `2026-11-25T10:48:44+08:00` 至 `2026-11-25T10:49:19+08:00` 用相同二进制重复 9 对，每批 160 步。前后耗时中位数为 12.230 → 11.412 ms，成对变化 −1.8%，各对变化范围 −6.7% 至 +4.4%，18 次校验值一致。该工况在两组测量中的成对变化方向不同。

记录和测量程序位于本机 `results/nan-cleanup-serial/`。

## 第二轮数值检查清理

本轮以第一次清理后的当前源码重新建立基线。Apple M2 Pro 上 Kokkos 5.2.2 Serial 的 Debug/Release 四组全套回归于 `2026-11-25T11:42:27+08:00` 完成。float 每组 172/172。double 每组 171/171。依赖策略、搬迁安装消费和 80 位 Decimal 对照全部通过。

32³ 格网仅位置更新的配对耗时变化为 float -10.0%、double -8.6%。20³ 流体加固定壁和运动壁时，完整步分别为 11.461 → 9.721 ms、11.144 → 9.612 ms。每个场景和精度的已提交数值校验值一致。初次建格、通用更新、无壁步、各对波动和运行参数见[第二轮完整测量记录](../../results/nan-cleanup-round2-serial/report.md)。

## 第三轮数值检查清理

本轮以第二轮清理后的当前源码重新建立基线。Apple M2 Pro 上 Kokkos 5.2.2 Serial 的 Debug/Release 四组全套回归于 `2026-11-25T13:38:44+08:00` 完成。float 每组 178/178。double 每组 177/177。依赖策略、搬迁安装消费和 80 位 Decimal 对照全部通过。

32³ 格网仅位置更新的配对耗时变化为 float −0.2%、double 约 0.0%。20³ 流体加固定壁和运动壁时，完整步分别为 9.538 → 9.358 ms、9.181 → 8.940 ms。每个场景和精度的已提交数值校验值一致。初次建格、通用更新、无壁步、各对波动和运行参数见[第三轮完整测量记录](../../results/nan-cleanup-round3-serial/report.md)。

## 固定壁检查简化

初始化按已有壁组与组内粒子顺序写入独立输入数组：固定组直接复制，运动组保留位置计算失败归约。固定壁坐标、质量及组合 ID 集合仍由初始格网检查。纯固定壁的起点连续性先写入零壁速，再调用普通阶段率计算；终点预测所需的就绪缓冲、运动壁按需取样和数值失败回滚保持原有流程。数组归属、预算和初始化末尾的 fence 不变。

macOS 27.2.1 arm64、AppleClang 21.0.0.21000401、CMake 4.4.3、Ninja 1.13.2，使用本地 Kokkos 5.2.2 Serial 和 GoogleTest 1.17.0。以下命令均退出 0，于 `2026-11-25T14:06:29+08:00` 核对结果：float Debug 与 double Release 的三维 SPH 测试各 107/107，无失败或跳过。本轮未运行整库 CTest 或安装消费。

```sh
cmake --build build/current-review-float-debug --target nexora_sph_tests -j 4
cmake --build build/current-review-double-release --target nexora_sph_tests -j 4
build/current-review-float-debug/tests/methods/sph/nexora_sph_tests --gtest_brief=1 --gtest_output=xml:results/fixed-wall-check-cleanup/float-debug.xml
build/current-review-double-release/tests/methods/sph/nexora_sph_tests --gtest_brief=1 --gtest_output=xml:results/fixed-wall-check-cleanup/double-release.xml
```

现有独立 M₄ 解析回归覆盖无观测固定壁的压缩与膨胀，Adami 回归覆盖固定壁初态与多步受力。壁组重排、非法固定壁输入、运动壁位置失败回滚及空流体回归均执行，原数值容差未变。

另以修改前暂存的 `WcsphStep3D.cpp` 与当前版本分别编译，驱动和其余静态库共用，执行 Release double 配对测量。18³ 个流体粒子、两组各 648 个固定壁粒子，每项预热 3 次，每批 40 次，7 对交替顺序，时间为 `2026-11-25T14:07:03+08:00` 至 `2026-11-25T14:07:11+08:00`。每项 14 次运行的已提交流体数值字段、固定壁、时钟、接受步数与下一步上限逐字节一致。

| 工况 | 修改前 → 后中位数，ms/次 | 成对变化中位数 | 成对变化范围 |
|---|---:|---:|---:|
| 初始化 | 2.882 → 2.831 | −0.11% | −34.47% 至 +49.36% |
| 完整步 | 7.729 → 7.737 | −3.76% | −15.84% 至 +24.79% |

本次测量波动跨零，不据此声称稳定提速。复现命令为 `python3 results/fixed-wall-check-cleanup/build.py` 和 `python3 results/fixed-wall-check-cleanup/pairs.py`。源码、二进制和共用库摘要、编译命令、原始测量及 JUnit 记录均位于本机 `results/fixed-wall-check-cleanup/`。

## 独立 Adami 压力与安装包 0.2.0

- **Adami 存储重叠。** 在 `9e8db57` 上，双精度单壁单流体回归复现了压力写入将壁加速度从 0.25 覆盖为 0。修复后，调用在写入前返回 `invalid_argument`，壁加速度仍为 0.25。独立缓冲的流体 x 加速度与解析值 `1/(6π)` 的绝对误差不超过当前精度的一个机器 epsilon。双精度下，壁输入与流体加速度输出共享时，三个分量与独立缓冲逐项相等。
- **搬迁安装。** 四组配置中的 `find_package(Nexora 0.2 CONFIG REQUIRED)` 均选中搬迁后的包。Simulation、schema 和 Kokkos 三个消费者均编译并执行成功。仅搜索该安装的 `0.1` 与 `0.1.0 EXACT` 请求均在配置时报告候选 `NexoraConfig.cmake` 的版本 0.2.0 不兼容。

基于 `9e8db57` 加本次修复，使用 macOS 27.2.1 arm64、AppleClang 21.0.0、CMake 4.4.3、Ninja 1.13.2、Kokkos 5.2.2 Serial 和 GoogleTest 1.17.0。于 `2026-11-26T09:14:23+08:00` 核对四份 JUnit 及搬迁日志。下表计入搬迁安装，跳过数均为 0。

| 精度 | Debug CTest | Release CTest |
|---|---:|---:|
| float | 179/179 | 179/179 |
| double | 178/178 | 178/178 |

对每个 `build/current-review-<精度>-<构建类型>` 执行 `cmake --build <build> --parallel 3` 和 `ctest --test-dir <build> --parallel 2 --no-tests=error --output-on-failure --output-junit p2-ctest.xml --quiet`，均退出 0。四组的目标依赖检查及 Reference 80 位 Decimal 对照均通过。
