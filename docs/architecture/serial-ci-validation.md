# Serial CI 验证

对应 [开发计划任务 1](foundation-development-plan.md#任务-1-固定基线并恢复-ci)，基线为 `51dd068dc339ebb33cadb44968fc464e1ca4481a`。本次验证包含任务 1 和任务 2 的工作树改动。

## 依赖供应和 CI

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) 分别配置 Linux GCC 13、Linux Clang 18 和 Windows Visual Studio 2022 MSVC x64 的 Debug 和 Release。三个编译器均使用 Ninja。每个构建类型运行 float 和 double。Windows 通过 Developer PowerShell 选定 amd64 编译器和目标。独立 Linux/GCC Debug job 运行可选的两进程 MPI C API smoke。 [Visual Studio 工具链设置](https://learn.microsoft.com/en-us/visualstudio/ide/reference/command-prompt-powershell?view=vs-2022)

[验证脚本](../../tools/validate_serial.py) 先把官方 Kokkos 5.2.2 源归档与锁定的 SHA-256 比对。使用 `--download` 时也获取官方摘要清单，确认归档和摘要清单后再使用。源码 commit `8e15454876298832f013ebcaf08d53825b5bda40` 与归档的关联沿用已核验的[依赖记录](../../third_party/README.md#kokkos-provenance-record)。脚本保留上游许可和版权文件。源码无补丁，以 C++20、Serial-only、静态库安装，保留编译器、构建选项和完整安装文件的 SHA-256。cache key 纳入操作系统、架构、编译器二进制与版本、工具链输入、构建选项、锁定源码摘要及脚本版本。每个 build type 独立供应 Kokkos，MSVC 的 Debug 和 Release 库与各自的 CRT 配置匹配。

当前验证脚本也供应锁定的 GoogleTest 1.17.0，按相同编译器和构建类型分别安装。验证阶段从本地 `Kokkos_DIR` 和 `GTest_DIR` 加载依赖。GoogleTest 用例通过 CTest 逐项发现和执行。[迁移与开发计划](googletest-development-plan.md)

验证脚本依次执行配置、编译、依赖图检查、测试和独立 Decimal oracle。最后由包测试执行干净安装、搬迁、独立消费者构建与运行，并检查拒绝路径。GitHub Actions 的 Linux Serial job 用 `unshare --net` 创建隔离网络命名空间，降回 runner 用户执行验证。Windows Serial 和 MPI smoke job 使用本地依赖。

### 可选 API 文档验证

Linux GCC 13 / Release job 复用已有 Serial 构建和安装消费测试，在同一禁网环境先验证缺少 Doxygen，再生成和检查 float、double 两份公开手册和一份 float 维护者手册。CI 复跑入口是 [workflow](../../.github/workflows/ci.yml) 中的 `ci_doxygen.sh prepare` 和 `ci_doxygen.sh verify`。前者联网缓存 Ubuntu 发行包，后者在 `unshare --net` 中运行。运行后查阅 `Linux GCC-Release-validation/doxygen/` 工件中的签名索引、制品摘要、工具版本、命令日志与 `docs-validation.json`。三份 HTML 由 `Nexora-API-manuals` 工件保存。[本地复跑步骤](../../CONTRIBUTING.md#api-documentation) · [发行包锁与许可](../../third_party/README.md#doxygen-ci-provenance)

本次开发验证在 macOS 27.2.1 arm64、AppleClang 21.0.0.21000401、CMake 4.4.3、Ninja 1.13.2 和 Serial Kokkos 5.2.2 上执行。默认关闭文档，构建、搬迁安装与 3 个消费者均通过。单独开启文档时，缺工具配置返回 1 并指出缺少 `DOXYGEN_EXECUTABLE`。另用 CI 的搜索范围复验，即使原 PATH 提供了可运行的 Doxygen，独立探针也能证实该范围内没有工具。

从 `2026-11-25T16:15:23+08:00` 至 `2026-11-25T16:15:32+08:00`，本机使用 Doxygen 1.9.8 在禁网沙箱中执行了 float 和 double 文档验收。工具由无本地补丁的官方源码归档 `doxygen-1.9.8.src.tar.gz`（SHA-256 `05e3d228e8384b5f3af9c8fd6246d22804acb731a3a24ce285c8986ed7e14f62`）编译。float 配置和普通构建后均无首页，显式目标生成首页。两种精度的索引、正文、成员可见性和实际别名均通过检查。两个错误注释样例各返回 1，分别指出错写的参数和无法解析的引用。`2026-11-25T16:15:44+08:00`，离线 Chromium 148 从两份本地首页分别打开了 ReadField 正文并跳转到 protected do_step 锚点。此记录的 Linux GCC 13 / Release、APT 签名校验和 `unshare --net` 执行证据待 CI 首次运行补充。

维护者手册在上述 macOS arm64 / Doxygen 1.9.8 环境完成本地验证。`2026-11-25T16:28:47+08:00`，离线 Chromium 148 从 `ParticipantIF` 和 `SolidWallBoundary3D` 的本地 PNG 继承图进入四个派生类，核对了返回基类的链接及 WCSPH 私有成员表。`2026-11-25T16:30:25+08:00`，最终 HTML/XML 通过双向继承边、六幅类图、`budget_`、`step_` 和 `accepted_` 的类型及访问级别检查。普通构建和单独生成公开手册均未生成维护者首页；单独构建 `nexora_internal_docs` 后公开手册仍通过范围检查。Linux GCC Release 的新增检查待 CI 实跑。

维护者类页面已增加 Graphviz 协作图。`2026-11-25T16:37:04+08:00`，Doxygen 1.9.8 和 Graphviz 16.1.0 在上述 macOS Serial 环境通过禁网验证，核对了 Simulation 的两条成员关联、节点链接、本地图例和无协作图的 TimeState。正常查找范围没有 `dot` 时，普通构建和公开手册仍可生成，显式内部目标报告缺少 Graphviz。`2026-11-25T16:39:40+08:00`，离线 Chromium 148 验证了更新后的协作图、字段类型链接和搜索结果。Simulation 与 WcsphParticipant3D 的字段表在 390 像素视口内可读，宽图可单独横向滚动。Linux runner 的 Graphviz 供应及渲染待 CI 执行。

维护者手册的继承图和协作图现使用本地 UML SVG。Doxygen 1.9.8 在 UML 模式下隐藏原生图例入口，也会给没有关系边的类生成单节点协作图。内部目标在有关系的图下链接到手册的 UML 图例，并从类页面移除无边的协作图。`2026-11-25T16:52:46+08:00`，离线 Chromium 148 从本地 HTML 读到类框内的 `- bool operation_active_` 和 `+ double accepted_time`，沿 `participant_`、`time_` 关联进入目标页，并验证了 ParticipantIF 与 WcsphParticipant3D 的双向继承导航。在 390 像素视口中，两页的成员表宽度均为 361 像素，宽图可在各自区域横向滚动。

`2026-11-25T16:53:47+08:00`，新的 macOS Serial 禁网构建通过 `tools/validate_docs.py`。检查覆盖六张 SVG 继承图、类框中的字段与访问符、WCSPH 的全部 16 个私有字段及三个关键字段的声明类型。float 和 double 公开手册均通过精度、契约和可见性检查，两个错误注释样例均按预期失败。此次 UML 验证限于本机，Linux CI 待运行。

同页双图在上述本地工具链完成复验。`2026-11-25T17:06:00+08:00`，按 XML 索引核查了 100 个类型页面，共有 8 对继承图和 46 对协作图。每对图的节点、边、成员标签和本地类型链接一致，简图位于对应详图之前。离线 Chromium 在两种图上分别点击了 ParticipantIF 的两个派生类、Simulation 的两个关联类型，并在 390 像素视口核查了 WCSPH 的四幅图和 16 行私有成员表。独立样例在同一目录重建，成员改名后两图的边标签同步更新，移除关联后页面不再展示该对图。全新 float、double 文档目录的禁网检查和告警反例均通过。Linux CI 未执行。

## 受控 runner 实测

Apple M2 Pro arm64，macOS 27.2.1 build 26B131，AppleClang `21.0.0.21000401`，CMake `4.4.3`，Ninja `1.13.2`，Python `3.14.7`。MPI 关闭。

两个本地安装使用同一个官方归档，SHA-256 为 `d6557aaef39302282a15f9c770433d1fcdf4e961dfd6d9ed726b9d0d0f546b9f`，摘要清单 SHA-256 为 `52e49a388d1b78fec33c913bd2ad820cbba3a0bae5fd4e517382ec807dfeb5b4`。源码摘要在 `2026-11-11T11:30:48+08:00` 完成核验，Debug 和 Release 安装分别在 `2026-11-11T11:30:55+08:00` 与 `2026-11-11T11:30:56+08:00` 完成。两个安装各记录 599 项文件摘要。

| Kokkos 构建类型 | `lib/libkokkoscore.a` SHA-256 |
| --- | --- |
| Debug | `4e84741a6c89114f47b42347dd226f7f9b0b92cdb84e8642d2d1dbd68b7585e1` |
| Release | `aa3316d9745fc105ade0a63ac594ac2d21b4e0dfc7a65941621f013ccfc9c318` |

验证运行于 Codex 受控执行沙箱。每次 `verify` 的同一进程在开始前与结束后检测 IPv4、IPv6 的本地和远端 TCP 连接、UDP 发送以及回环绑定。每轮 10 个操作均返回 `EPERM`，配置、编译、测试、安装及消费者进程继承该网络限制。另测嵌套 `sandbox-exec`，系统拒绝应用第二层沙箱。

| Profile | 配置开始至搬迁包测试完成 | Nexora CTest | 独立消费者 | Decimal oracle |
| --- | --- | --- | --- | --- |
| float Debug | `2026-11-11T11:30:55+08:00` 至 `2026-11-11T11:31:15+08:00` | 16/16 | 3/3 | 通过 |
| double Debug | `2026-11-11T11:31:15+08:00` 至 `2026-11-11T11:31:37+08:00` | 16/16 | 3/3 | 通过 |
| float Release | `2026-11-11T11:30:56+08:00` 至 `2026-11-11T11:31:19+08:00` | 16/16 | 3/3 | 通过 |
| double Release | `2026-11-11T11:31:19+08:00` 至 `2026-11-11T11:31:42+08:00` | 16/16 | 3/3 | 通过 |

各组配置、31 个 Ninja 步骤、依赖图检查及验证命令退出码均为 0，CTest 失败和跳过均为 0。80 位 Decimal oracle 覆盖 16/32/64 步及非二进制步长，最大离散分量误差为 float `1.0456617304142321e-7`、double `1.9918532962658262e-16`，采用[现有判据](real-numerics-validation.md)。Kokkos 配置报告未使用 `CMAKE_C_COMPILER`，该依赖只声明 CXX。

每个 profile 的搬迁包检查验证三项独立消费者，并在干净目录执行配置拒绝用例。

| 输入 | 验证结果 |
| --- | --- |
| 缺少 Kokkos | Nexora 与已安装消费者均报找不到 exact 5.2.2 配置 |
| Kokkos 5.2.1 | Nexora 与已安装消费者均报告候选版本 5.2.1 不匹配 |
| `NEXORA_GPU_BACKEND=NONE` | Nexora 配置明确报告旧选项已移除 |
| 消费者请求与安装包相反的精度 | 消费者配置报 `Nexora precision mismatch` |
| C++17 或同版本的非 Serial、错误标准、错误编译器配置 | Nexora 与已安装消费者均报告对应的不兼容项 |

归档与安装完整性也分别验证。篡改的归档于 `2026-11-11T11:31:16+08:00` 因 SHA-256 不符在安装前被拒绝。复制安装后改动 `Kokkos_Core.hpp`，于 `2026-11-11T11:32:02+08:00` 因安装文件摘要不符在配置前被拒绝。

本地日志保存在 Git 忽略的 `results/serial-ci-20261111/`，包含命令、时间戳、退出码、依赖 manifest、JUnit、Decimal 输出和负例日志。工作流运行时以每个 job 的 artifact 保留相同输出。Linux GCC、Linux Clang、Windows MSVC 及 Linux MPI 为已配置的工作流 profile，本地无 Git remote，未触发 GitHub Actions。OpenMP、CUDA 和 HIP 继续按各自验收。

review 发现 job 级 `env` 无法引用 `runner.temp`。工作流改为在首个步骤用 `$RUNNER_TEMP` 生成路径并写入 `$GITHUB_ENV`。于 `2026-11-11T11:34:24+08:00` 验证旧写法被本地作用域检查拒绝，新写法通过作用域和 Bash 语法检查。带空格的 POSIX 路径和带盘符的 Windows 路径模拟均覆盖供应、验证、cache 和 artifact 的路径传递。 [GitHub Actions 上下文表](https://docs.github.com/en/actions/reference/workflows-and-actions/contexts#context-availability) · [Runner 的环境变量合并](https://github.com/actions/runner/blob/main/src/Runner.Worker/StepsRunner.cs)

修复后于 `2026-11-11T11:35:03+08:00` 至 `2026-11-11T11:35:25+08:00` 用工作流的实际路径设置脚本、带空格的临时路径和缓存的 Release Kokkos 安装复跑 double Release。依赖图、CTest 16/16、独立消费者 3/3、Decimal 和禁网探针均通过，日志位于 `workflow-path-retest/`。

本地另用 Open MPI 5.0.10 对可选 smoke 作诊断，使用同一个 Debug Kokkos 安装及 `verify --precisions float --mpi`。在 `2026-11-11T11:32:31+08:00` 至 `2026-11-11T11:32:44+08:00` 完成配置、编译和依赖图检查。15 个运行测试通过 14 个，`nexora_mpi_smoke` 的启动器在启动 ranks 前绑定 socket 返回 `EPERM`，CTest 退出码为 8。此轮停在运行测试，日志位于 `logs-mpi-diagnostic/debug-float/ctest.log`。

## 单求解器生命周期复验

本轮在 macOS 27.2.1 arm64（26B131）、AppleClang 21.0.0.21000401、CMake 4.4.3、Ninja 1.13.2 和 Python 3.14.7 上执行。复用并重新校验本地 Kokkos 5.2.2 Serial-only 与 GoogleTest 1.17.0，使用匹配构建类型的依赖。Debug、Release 的验证进程均从 `2026-11-25T09:42:58+08:00` 开始，前后各十个网络探针均返回 `EPERM`。

| 配置 | 常规 CTest | 搬迁包测试 | 独立消费者 | 完成时间 |
| --- | ---: | ---: | ---: | --- |
| Debug float | 155/155 | 1/1 | 3/3 | `2026-11-25T09:43:46+08:00` |
| Debug double | 154/154 | 1/1 | 3/3 | `2026-11-25T09:44:33+08:00` |
| Release float | 155/155 | 1/1 | 3/3 | `2026-11-25T09:43:37+08:00` |
| Release double | 154/154 | 1/1 | 3/3 | `2026-11-25T09:44:12+08:00` |

四组依赖图检查和 80 位 Reference Decimal oracle 均通过。源树和搬迁 CLI 验证了预排非等长步、严谨的舍入时钟与第二步数值溢出时退出 1。运行失败后未输出成功摘要。WCSPH 用例检查每次成功发布的字段与时钟、下步声学限制、运动组实际跨度、有限右端发布以及晚期数值与授权分配失败。当时的一维固定 CSR 用例检查连续发布、重排、旧只读快照与预算。[历史验证源码与记录](https://github.com/joe-cheung-cae/nexora/blob/654c35577b47057787ff913927c0d302bca2a710/validation/sph/serial.md)

独立 Release double 水箱轨迹以 `n=6` 执行 601 步到 `t=2.34765625`。216 粒子均在箱内，固壁穿越数为零。四份 CSV 与上一轮本地 `final/tank-6` 记录逐字节一致。同一历史修订的一维 benchmark 在 Debug float 的 4,096 组和 Release double 的 262,144 组运行完成，包含冻结输入、重排与内置数值对照。另以 `BUILD_TESTING=OFF` 构建 Release double，正常 CLI 算例发布 3 步，晚期溢出算例退出 1。详细日志见本地 `build/single-run-acceptance/` 与 `build/single-run-validation/`。

## 运动壁域宽与终点诊断复验

本轮沿用上节的 macOS arm64 工具链和匹配的本地依赖，使用新的 `build/wall-review-acceptance/` 构建目录。两轮 `tools/validate_serial.py verify --require-network-blocked` 于 `2026-11-25T10:15:57+08:00` 开始。各组依赖图、Reference Decimal oracle、源树和搬迁 CLI 及独立包消费者均通过，CTest 零失败、零跳过。

| 配置 | 常规 CTest | 搬迁包测试 | 独立消费者 | 完成时间 |
| --- | ---: | ---: | ---: | --- |
| Debug float | 158/158 | 1/1 | 3/3 | `2026-11-25T10:16:50+08:00` |
| Debug double | 157/157 | 1/1 | 3/3 | `2026-11-25T10:17:39+08:00` |
| Release float | 158/158 | 1/1 | 3/3 | `2026-11-25T10:16:39+08:00` |
| Release double | 157/157 | 1/1 | 3/3 | `2026-11-25T10:17:20+08:00` |

新增极值回归先在旧域宽实现上复现了向外舍入、越界推进成功及越界运动回调。修复后 Debug float 的相关定向 CTest 为 9/9。独立精确分数检查核对了极值域宽和 65,466 组有限差值的 binary64 残差。真实 WCSPH 的 `run` 在 `t=1` 发布终点后，以 `2^-54` 继续请求会返回 `invalid_argument` 和 `participant finite time domain is exhausted`，保留时钟、步数和壁样本。未耗尽时仍检查绝对端点能否推进。命令、日志及本轮变动的 SHA-256 清单见本地 `build/wall-review-evidence/`。

## CLI 输出、固定时间量子、SPH 压力与安装包复验

在 `9e8db57` 及工作树修复上，Apple M2 Pro（arm64）、macOS 27.2.1、AppleClang 21.0.0.21000401、CMake 4.4.3 和 Ninja 1.13.2 使用按构建类型匹配的本地 Kokkos 5.2.2 Serial 与 GoogleTest 1.17.0。两组 `tools/validate_serial.py verify --jobs 4 --require-network-blocked` 从 `2026-11-26T09:39:13+08:00` 开始，Release 于 `2026-11-26T09:41:06+08:00` 完成，Debug 于 `2026-11-26T09:41:36+08:00` 完成，退出码均为 0。

float Debug、double Release、float Release、double Debug 各通过 180 项常规 CTest 和 1 项搬迁安装测试，跳过数均为 0。每组均通过依赖图检查和 80 位 Reference Decimal 对照，搬迁包的 3 个独立消费者均编译并执行成功。命令、依赖摘要、JUnit 与日志位于本机 `build/p2-audit-checks/final-debug/` 和 `build/p2-audit-checks/final-release/`。

- 只读 stdout 下，旧 CLI 的 `validate`、`plan`、`run` 均写出 0 字节并退出 0。修复后均退出 1。源树和搬迁 CLI 的正常输出检查通过，`run` 与直接调用 Simulation 的输出逐字节相同。
- 量子为 `3 × 2⁻⁵⁴` 时，步长 1 偏离最近整倍数 1/3 个量子，超过 1/8 上限。Simulation 先提交合法步长 0.75，再拒绝 `0x1.8000000000001p-1`，已发布状态、时钟和步数均保留。
- 间距为 `1e-170` 的双精度等质量粒子在旧实现下两端加速度均为 0。修复后 x 分量分别通过 `-1.5/π` 和 `+1.5/π` 的 `EXPECT_DOUBLE_EQ` 检查，横向分量为 0。另测了极小间距的 ghost 输入校验、真正重合和支持半径截断。
- 搬迁包对 `-DNEXORA_GPU_BACKEND=CUDA` 和 `-DNEXORA_GPU_BACKEND=` 均在配置时报出变量已移除。省略该变量的消费者成功导入 Nexora 0.2。

## 重跑

准备官方归档。需要网络获取时在 `provision` 中显式加 `--download`。在网络隔离环境内执行 `verify`，保留 `--require-network-blocked` 以使探针失败时停止验证。以下按当前的两个归档和本机工具链演示，按 profile 使用新目录。只执行一组精度时传 `--precisions float` 或 `--precisions double`。

```sh
nexora_run=$(mktemp -d /tmp/nexora-serial-ci.XXXXXX)
nexora_archive="$PWD/.cache/dependencies/kokkos-5.2.2/kokkos-5.2.2.tar.gz"
gtest_archive="$PWD/.cache/dependencies/googletest-1.17.0/googletest-1.17.0.tar.gz"

for config in Debug Release; do
  python3 tools/validate_serial.py --cc /usr/bin/cc --cxx /usr/bin/c++ --config "$config" \
    provision --archive "$nexora_archive" --gtest-archive "$gtest_archive" \
    --prefix "$nexora_run/kokkos-$config" --gtest-prefix "$nexora_run/gtest-$config" \
    --logs "$nexora_run/logs" --jobs 2 || exit
  python3 tools/validate_serial.py --cc /usr/bin/cc --cxx /usr/bin/c++ --config "$config" \
    verify --prefix "$nexora_run/kokkos-$config" --gtest-prefix "$nexora_run/gtest-$config" \
    --work-dir "$nexora_run/build" \
    --logs "$nexora_run/logs-$config" --jobs 2 --require-network-blocked || exit
done
```
