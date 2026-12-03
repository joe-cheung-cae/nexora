# 三维 WCSPH 后端验收

主线起点为 `8dbc697869a7cd2900cb11adbb9d6912d5f84f31`，分支计划提交为 `5f31427a90d807695bbc92ade63d3cc18f8ef456`。经审查修补的实现提交为 **`4a2e70c8e7b4832decb2f42f790af0a6598a8e98`**，Git 树为 `06c2b9a91c6f24c58537e4743510b8f957a97259`。提交前后的原始运行分开记载。

构建使用 Ninja、C++20、Kokkos 5.2.2 与 GoogleTest 1.17.0。Kokkos 来源提交为 `8e15454876298832f013ebcaf08d53825b5bda40`，归档 SHA-256 为 `d6557aaef39302282a15f9c770433d1fcdf4e961dfd6d9ed726b9d0d0f546b9f`。GoogleTest 来源提交为 `52eb8108c5bdec04579160ae17225d66034bd723`，归档 SHA-256 为 `65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c`。各配置使用匹配的已供应本地包。[供应与安装消费](../../docs/architecture/build-and-validation.md)

## 执行环境

Ubuntu 22.04 / WSL2 x86_64，Intel Core i5-13600KF（WSL 可见 8 个逻辑 CPU），GCC 11.4.0，CMake 3.25.3，Ninja 1.10.1。CUDA 使用 NVIDIA GeForce RTX 4070、计算能力 8.9、驱动 621.01、NVCC 12.5.40 和对应安装的 `nvcc_wrapper`，精确设备集合为 CUDA + Serial、ADA89、RDC OFF。CPU 与 GPU 求解器共享公式和容差。

## 固定提交的离线复验

`2026-12-03T21:51:02+08:00` 在独立网络命名空间内从实现提交导出源码。各构建从空目录配置，复用锁定的本地包。三份 Kokkos 安装的 `nexora-provision.json` SHA-256 分别为 Serial `d30afe95cd8ec4f8a0cfac6a7b656c1c6f21a93ca2b791b59ebef1646a73124a`、OpenMP `df4ee2c95384180a129ab63aeae91346c23a9be1f705d0af363fdf38e973bc6a` 和 CUDA `e8b524dad74314ce52f648dea4f70f06c234561fce9e4a0ccaefcd62c1367f7f`。Release GoogleTest 安装清单的 SHA-256 为 `009b958936e570f34aa885e16c08cb52b8f6748bb83816d03e30a91e60e7aae6`。

本地证据包 `build/portability-replay-logs/4a2e70c8e7b4-evidence.tar.gz` 包含 228 份已核对 SHA-256 的文件，包括命令与退出码、JUnit/GTest XML、依赖清单、轨迹 CSV、Nsight 原始报告及 SQLite。包大小 6,686,340 字节，SHA-256 为 `a5951f8027e70edd724c796726676528408a086923182bf12b17741b165db048`。包内 `SHA256SUMS` 可用于逐文件复核。下文与关联的测量文档保留 Git 版本化的结果和复跑方式。

阶段 1 使用两份独立的真实 CPU 安装。Serial 与 OpenMP + Serial 各通过 5/5 项测试，包括匹配的搬迁消费（内部各 3/3）、显式 View 计算、嵌入与导出边界。双向交叉消费均在配置时被拒绝。`inspect-build` 在两种包中都报告 Reference 使用 Serial。无 `OMP_*` 限制时实测默认并发分别为 1 与 8，运行截至 `2026-12-03T21:54:44+08:00`。[阶段 1 命令与拒绝诊断](backend-package-replay.md)

以下为后续数值验收的复跑命令。在 Bash 中先通过 `unshare -Urn bash` 进入独立网络命名空间，再从仓库根目录导出相同提交。`deps` 包含已供应的包。`backend` 取 `serial`、`openmp` 或 `cuda`，`precision` 取 `float` 或 `double`。先完成 CPU 格网、CPU 步进，再执行 CUDA 格网和 CUDA 步进。各行测试数量与运行时段在下方记录。

```bash
set -eu -o pipefail
sha=4a2e70c8e7b4832decb2f42f790af0a6598a8e98
deps=/tmp/nexora-portability-run
run="$deps/replay-${sha:0:12}"
mkdir "$run"
mkdir "$run/src"
git archive "$sha" | tar -x -C "$run/src"
cd "$run/src"
export OMP_PROC_BIND=false OMP_NUM_THREADS=4
pkg="$deps/kokkos-$backend"; cxx=/usr/bin/g++; dp=OFF; jobs=2
if [ "$precision" = double ]; then dp=ON; fi
if [ "$backend" = cuda ]; then
    pkg="$deps/kokkos-cuda-locked"; cxx="$pkg/bin/nvcc_wrapper"; jobs=3
    export CUDA_ROOT=/usr/local/cuda-12.5 NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++
    export PATH="$CUDA_ROOT/bin:$PATH"
fi
other=serial; if [ "$backend" = serial ]; then other=openmp; fi
export NEXORA_TEST_OTHER_KOKKOS_DIR="$deps/kokkos-$other/lib/cmake/Kokkos"
b="$run/build/$backend-$precision"
cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_COMPILER="$cxx" -DKokkos_DIR="$pkg/lib/cmake/Kokkos" \
    -DGTest_DIR="$deps/gtest/lib/cmake/GTest" -DNEXORA_BUILD_DOCS=OFF \
    -DNEXORA_ENABLE_DOUBLE_PRECISION="$dp"
cmake --build "$b" --parallel "$jobs" --target nexora_sph_tests nexora_sph_cell_grid_measurement
python3 tools/check_dependencies.py --graph "$b/nexora-target-graph.json"
ctest --test-dir "$b" --output-on-failure --no-tests=error \
    -R 'SphCellGrid[.]|^nexora_sph_cell_grid_openmp_[14]$'
# 完成本阶段的独立数值与内存采样后，执行整套步进和安装消费。
cmake --build "$b" --parallel "$jobs"
ctest --test-dir "$b" --output-on-failure --no-tests=error -LE '^package$'
python3 tools/check_reference_precision.py --log "$b/Testing/Temporary/LastTest.log" \
    --precision "$precision" --output "$b/precision.json"
ctest --test-dir "$b" --output-on-failure --no-tests=error -R '^nexora_install_consumer$'
```

### 阶段 2 的 CPU 格网与密度

Serial 的两种精度各通过 32/32 项格网测试，OpenMP 的两种精度各通过 34/34 项，含独立 1 与 4 线程进程。四个目标依赖图通过。最后一项 CTest 于 `2026-12-03T21:56:37+08:00` 完成。用例逐格核对空格和末尾哨兵、按原始回调顺序核对邻居与双向排列，并通过独立全扫描验证稳定 ID、ghost、截止内外与自身项。

`2026-12-03T21:57:52+08:00` 至 `2026-12-03T21:57:53+08:00`，Serial 1、OpenMP 1 与 OpenMP 4 的六种模式均退出 0。相同精度在三种模式的最大逐行相对误差一致，float 为 `1.1939758756122012e-6`，double 为 `2.966828972397904e-15`。两行非单位 `h=0.5` 的密度相对解析值 `10/π` 的有符号差分别为 `−6.880812155902333e-8` 和 `+3.079134169858833e-16`。逐行判据沿用 `32 × (degree+1) × ε(real)`。[分配置误差、计时和内存](backend-grid-measurement.md)

### 阶段 3 的 CPU 完整步进

下表为固定提交从空目录配置、编译并执行的顶层 CTest 总数，含安装消费。各项命令退出码均为 0，所有配置另通过依赖图及 Decimal 精度检查。Debug float 使用本地 `kokkos-serial-debug`、`gtest-debug` 与 `-DCMAKE_BUILD_TYPE=Debug`。

| GCC CPU 配置 | float 通过数 / 完成时间 | double 通过数 / 完成时间 |
| --- | --- | --- |
| Serial Release | 201/201 · `2026-12-03T21:59:07+08:00` | 199/199 · `2026-12-03T21:59:06+08:00` |
| OpenMP 4 线程 Release | 206/206 · `2026-12-03T21:59:21+08:00` | 204/204 · `2026-12-03T21:59:24+08:00` |
| Serial Debug | 201/201 · `2026-12-03T22:00:11+08:00` | 此次未运行 |

完整步进从 `Simulation::initialize()` 和 `Simulation::run()` 进入。固定壁与同一运动组的两个壁槽同时参与。按稳定 ID 对照显式 Serial 和独立标量参考，核对跨格运动、连续性导数、压力、加速度、CFL 及壁相位。在两个确定的端点分别返回无效的壁速度和加速度。两次失败均保留已接受字段、导数历史、步长及壁状态。失败的 `Simulation` 保持终止状态，参与者从同一已接受状态直接重试短步并与另一条成功路径比较。另有受控字节与格网容量回滚测试。[步进及回滚断言](../../tests/methods/sph/verlet_window_tests.cpp) · [共享壁槽与截止测试](../../tests/methods/sph/wall_backend_tests.cpp)

额外导出 GTest XML 的直接运行于 `2026-12-03T21:59:58+08:00` 退出 0。Serial float/double 分别通过 89/89、88/88 项，OpenMP 4 分别通过 92/92、91/91 项。Serial-only 使用已有独立 CSR、动量、Adami、运动壁、解析连续性和 CFL 用例。下表的七个数来自显式后端的 `ConfiguredExecutionMatchesSerialThroughSimulationAndRetry`，是在这个单轴混合壁算例的初态、两个成功整步和短步重试上按行统计的最大绝对误差。

| 后端与精度 | 位置 | 速度 | 密度 | 压力 | 压力加速度 | 连续性导数 | CFL 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenMP 4 float | 0 | 0 | 0 | 3.7252902984619141e-9 | 9.3132257461547852e-9 | 6.0046871786125075e-8 | 7.2278077134502183e-9 |
| OpenMP 4 double | 0 | 0 | 0 | 0 | 1.3877787807814457e-17 | 8.7088539504898144e-17 | 0 |

复验使用 `OMP_NUM_THREADS` 与 `KOKKOS_NUM_THREADS` 指定 Serial 1 或 OpenMP 4，设置 `OMP_PROC_BIND=false`、`KOKKOS_PRINT_CONFIGURATION=1`，并按以下方式保留逐项数据。

```bash
filter='SphVerlet.*:SphContinuity.*:SphAdamiWall.*:SphWallBackend.*:SphLeptonWall.*:SphCallerEulerWall.*:SphWcsphOperators.*:SphVerletOperators.*:SphCentralDifferenceOperators.*'
"$b/tests/methods/sph/nexora_sph_tests" --gtest_filter="$filter" --gtest_output="xml:$b/step-evidence.xml"
```

### 阶段 4 的 RTX 4070 设备执行

CUDA + Serial 的 float 与 double 均完成配置、编译和目标依赖检查。格网各通过 33/33 项 CTest，完成时间分别为 `2026-12-03T22:02:16+08:00`、`2026-12-03T22:02:19+08:00`。随后在 RTX 4070 的设备 0 上先做独立密度与跟踪测量，六个进程于 `2026-12-03T22:03:39+08:00` 前全部退出 0。最大密度相对误差及 `10/π` 有符号偏差和同精度 CPU 一致。[逐行误差、五个窗口的主机和设备峰值](backend-grid-measurement.md)

`2026-12-03T22:06:03+08:00` 至 `2026-12-03T22:06:04+08:00`，每种精度在显式 CUDA 上通过 5/5 个 SPH 定向用例和 1/1 个设备字段用例。稳定 ID 的完整步进直接对照同一独立标量参考。非默认 CUDA 执行实例完成上传、同空间复用、预算拒绝及读回。设备字段可供 CUDA 签发、绑定和写入，Serial 的不兼容请求得到 `unsupported`。Kokkos 报告 `execution_space=Cuda`、`concurrency=70656`，该值为设备执行空间报告的并发能力。[设备字段签发测试](../../tests/data/field_binding_tests.cpp)

| CUDA 精度 | 位置 | 速度 | 密度 | 压力 | 压力加速度 | 连续性导数 | CFL 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| float | 0 | 0 | 0 | 3.7252902984619141e-9 | 9.3132257461547852e-9 | 6.0046871786125075e-8 | 7.2278077134502183e-9 |
| double | 0 | 0 | 0 | 0 | 1.3877787807814457e-17 | 4.0359425870772903e-17 | 0 |

```bash
filter='SphVerlet.ConfiguredExecutionMatchesSerialThroughSimulationAndRetry:SphVerlet.GridCapacityFailurePreservesRowsAndTime:SphVerlet.StagingOnPartitionedCudaInstanceRetainsCopiesWithinBudget:SphWallBackend.CudaSharedSlotsAndGroupCache:SphWallBackend.CudaNoContributingGroup'
"$b/tests/methods/sph/nexora_sph_tests" --gtest_filter="$filter" --gtest_output="xml:$b/cuda-step.xml"
"$b/tests/data/nexora_field_binding_tests" --gtest_filter='FieldBinding.CudaFieldChecksTheExecutionSpaceAtIssueAndBind' --gtest_output="xml:$b/cuda-field.xml"
```

CUDA Release 完整套件（含匹配 `nvcc_wrapper` 的搬迁消费）为 float **207/207**，于 `2026-12-03T22:07:06+08:00` 完成；double **205/205**，于 `2026-12-03T22:07:05+08:00` 完成。两份目标图、Decimal 检查与安装消费均退出 0。另从同一提交在原生 Windows x64、MSVC 19.38 构建默认 Serial float，201/201 通过。Windows 使用本地依赖，网络保持可用。[Windows 复验结果](backend-package-replay.md#windows-default-profile)

### 固定提交的 6³ 轨迹复核

CPU 四份普通运行于 `2026-12-03T22:01:32+08:00` 前完成。GPU 两种精度各做一次普通运行与一次独立 Nsight 运行，于 `2026-12-03T22:07:42+08:00` 前完成。都使用 `nexora_sph_tank_trajectory 6 <独立输出目录>`，退出码为 0。普通运行于 `2026-12-03T22:08:27+08:00` 完成逐键对照，六份结果均为 601 步，时刻 2.34765625 s，864/864 个 `(step, ID)` 匹配，216 个粒子始终在箱内，穿壁数为零。相同精度的两个 CPU 后端生成完全相同的四份 CSV。两种精度的 GPU 均与 CPU 具有相同的时间、`dt` 和粒子质量。以下列出新归档上的实测差异，未另设容差。

| CUDA 相对同精度 Serial / OpenMP 4 的最大绝对差 | float | double |
| --- | ---: | ---: |
| 位置分量（m） | 3.71933e-5 | 6.04e-14 |
| 密度（kg/m³） | 1.220703125e-3 | 2.1e-12 |
| 压力（Pa） | 8.20703125 | 1.3766e-8 |
| 速率（m/s） | 8.09033e-5 | 1.99140e-13 |
| 压力加速度分量（m/s²） | 4.51765e-3 | 5.61795e-12 |
| CFL 上限（s） | 3.81492e-9 | 6.9e-18 |

6³ 的独立普通 GPU 进程耗时为 0.88 s / 1.36 s（float / double），主机峰值 RSS 为 129,296 / 129,624 KiB。Nsight 捕获的全进程动态设备分配峰值为 **988,760 / 1,061,912 B**，每种精度各有 6,647 对分配与释放。此处统计整条轨迹的进程生命周期。前述 4,096 粒子格网测量按 NVTX 的输入准备至结果可读区间统计，两种工作负载分别报告。[采集口径及原始跟踪摘要](backend-grid-measurement.md)

## 提交前工作树的验收记录

本节及下方截至 `2026-12-03T21:23:26+08:00` 的运行针对计划提交 `5f31427` 之上的开发工作树。当时尚无包含完整实现的提交。后续修补及提交后的重建结果在本页单独记载。

下表统计顶层 CTest，包含搬迁后的安装消费。每一行也检查目标依赖图，并以 Python Decimal 独立核对 Reference 测试产生的精度数据。Release 的 OpenMP 验收进程设置 `OMP_NUM_THREADS=4`、`OMP_PROC_BIND=false`，另有独立的 1 和 4 线程格网用例检查实际线程数。CUDA 在 `Kokkos::CudaSpace` 上执行。默认 CPU 调用入口在 CUDA 包中仍可用。

| 配置 | 精度 | 通过 / 执行 | 完成时间（退出码 0） |
| --- | --- | ---: | --- |
| Serial Debug | float | 201 / 201 | `2026-12-03T21:16:56+08:00` |
| Serial Release | float | 201 / 201 | `2026-12-03T21:22:56+08:00` |
| Serial Release | double | 199 / 199 | `2026-12-03T21:21:48+08:00` |
| OpenMP + Serial Release | float | 206 / 206 | `2026-12-03T21:23:26+08:00` |
| OpenMP + Serial Release | double | 204 / 204 | `2026-12-03T21:22:13+08:00` |
| CUDA + Serial Release | float | 206 / 206 | `2026-12-03T21:18:57+08:00` |
| CUDA + Serial Release | double | 204 / 204 | `2026-12-03T21:20:35+08:00` |

主机兼容入口改为复用设备可调用的 Adami 系数函数后，在两份 CUDA 构建上分别重编并复跑 15 个相关用例。float 于 `2026-12-03T21:21:12+08:00`、double 于 `2026-12-03T21:21:30+08:00` 全部通过，涵盖独立 Adami 参考、共享壁槽、设备字段、格网容量失败和短步重试。

Windows x64、MSVC 19.38、Ninja 的 Serial Release float 于 `2026-12-03T21:21:58+08:00` 完成增量构建、目标依赖图和 201/201 个 CTest（含安装消费），CTest 耗时 56.65 s。默认编码无法读取混用 Windows 代码页与 UTF-8 的 CTest 日志。精度检查器改为显式读取 ASCII 数值记录，原始日志于 `2026-12-03T21:22:31+08:00` 直接通过 Decimal 检查。人工提取的记录给出相同数值，破坏精度标头的负例被拒绝。

在仓库根目录，按 [CPU 离线复跑](../../docs/architecture/build-and-validation.md#cpu-provisioning-and-offline-replay) 或 [CUDA 离线复跑](../../docs/architecture/build-and-validation.md#cuda-offline-replay) 从锁定归档配置各自的 Ninja 构建目录。WSL 实测用 `unshare -Urn` 进入独立网络命名空间。在已配置的目录中用以下命令重跑，`build` 为该配置的绝对目录，`precision` 为 `float` 或 `double`。负向交叉消费测试使用另一份真实安装，详见[构建记录](../../docs/architecture/build-and-validation.md#configuration-and-execution-evidence)。

```bash
cmake --build "$build" --parallel 3
python3 tools/check_dependencies.py --graph "$build/nexora-target-graph.json"
ctest --test-dir "$build" --no-tests=error --output-on-failure -LE '^package$'
python3 tools/check_reference_precision.py --log "$build/Testing/Temporary/LastTest.log" \
  --precision "$precision" --output "$build/precision.json"
ctest --test-dir "$build" --no-tests=error --output-on-failure -R '^nexora_install_consumer$'
```

格网的单独计时从构造乱序输入起，到主机可读取密度结果为止。每组样本均核对独立参考，记录同时存活的受控缓冲峰值。[工作负载、五次原始耗时与字节数](backend-grid-measurement.md)

文档验证于 `2026-12-03T21:13:49+08:00` 在禁网环境退出 0，覆盖 float/double 公开文档、维护手册、46 个 SPH 引用、UML 类型关系和两个预期失败的诊断用例。使用本地 Graphviz 2.43.0 及另行下载到 WSL 临时目录的官方 Doxygen 1.9.8（归档 SHA-256 `dda773bdc62384b7d796fe8b6c5029daad72483e4c8ad4abf6ee9fb98b649388`）。[文档验证脚本](../../tools/validate_docs.py)

### 数值与状态

- 格网从同一份乱序原始粒子开始。独立全扫描核对邻居 ID、距离、次数和逐行质量密度，另外按回调原顺序检查格内顺序、双向排列和每格起止偏移。空格、终点哨兵、重合的不同 ID、ghost、恰在和刚超过截止的粒子、拥挤同格及失败后的重试均有覆盖。非单位平滑长度用两个单位质量粒子、间距 0.5、`h = 0.5` 核对每行解析值 `10/π`。[格网与密度测试](../../tests/methods/sph/cell_grid_tests.cpp)
- 连续性与 Adami 压力覆盖 96 个 owned 行共同引用同组的两个壁槽。主机对有贡献的槽准备一次运动量，设备读取已准备的值。独立公式检查每行密度变化率和压力加速度，同时核对零梯度、几何截止和远壁的按需取值。[壁面测试](../../tests/methods/sph/wall_backend_tests.cpp)
- 完整步进从主机输入初始化，经 `Simulation::run` 推进固定壁和运动壁，按稳定 ID 与显式 Serial 对照位置、速度、密度、压力、压力加速度、壁相位和步长上限。一次无效壁速度使试步失败，验证前一状态、已提交步数与短步重试。独立格网容量用例检验资源失败时的发布行为。[参与者测试](../../tests/methods/sph/verlet_window_tests.cpp)
- 设备字段的签发与绑定分别检查消费空间。测试通过 CUDA 写租约执行 kernel，通过读租约显式复制并等待后核对主机值，Serial 对同一设备分配的签发和绑定均返回 `unsupported`。[字段租约](../../tests/data/field_binding_tests.cpp)

壁回调和轨迹时钟保留在主机。CUDA 字段、格网和积分历史保存在设备内存，候选写入完成后才交接读权。跨空间读回、壁面上传和重排缓冲计入参与者预算。Kokkos 排序实现内部的临时空间独立于 Nexora 预算。MPI 通信与持久 checkpoint 沿用各自的任务范围。HIP 缺少独立 AMD 硬件及 ROCm 验收环境，24³ 静水箱长期物理验收仍暂停。

### 6³ 静水箱的完整轨迹

`2026-12-03T21:18:48+08:00` 至 `2026-12-03T21:18:53+08:00`，每份 Release 构建运行一次 `"$build/tests/methods/sph/nexora_sph_tank_trajectory" 6 "$output"`，每次使用单独的输出目录。六次均退出 0，完成 601 步，末时刻为 2.34765625 s。每步均有 216 个粒子留在箱内，无穿壁记录。四个输出帧（第 0、99、400、601 步）的 864 个 `(step, ID)` 键逐一匹配。

同精度的 Serial 与四线程 OpenMP 生成的四份 CSV 逐字节相同。以下为 CUDA 相对同精度 Serial 的最大绝对差。时间和实际 `dt` 在全部步上相同。表中是轨迹观测值。算子验收使用上文各自的独立参考和既有容差。[静水箱轨迹入口](../../tests/methods/sph/hydrostatic_trajectory.cpp)

| 精度 | 位置分量（m） | 密度（kg/m³） | 压力（Pa） | 速率（m/s） | 压力加速度分量（m/s²） | CFL 上限（s） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| float | 3.72e-5 | 1.22e-3 | 8.2071 | 8.10e-5 | 4.52e-3 | 3.82e-9 |
| double | 6.04e-14 | 2.1e-12 | 1.38e-8 | 1.99e-13 | 5.62e-12 | 6.9e-18 |

下表记录单次运行的进程耗时（含启动、CSV 和关闭）及 GNU time 的最大驻留内存。运行时同机有编译作业，RSS 仅计主机内存。

| 执行空间 | float 耗时 / 峰值 RSS | double 耗时 / 峰值 RSS |
| --- | ---: | ---: |
| Serial | 0.414 s / 5,308 KiB | 0.444 s / 5,612 KiB |
| OpenMP 4 线程 | 0.196 s / 6,100 KiB | 0.198 s / 6,396 KiB |
| CUDA RTX 4070 | 1.280 s / 129,244 KiB | 1.790 s / 129,388 KiB |

## 实现提交的内存与同步核对

| 分配与使用处 | 计入参与者预算的有效载荷 | 交接或释放条件 |
| --- | --- | --- |
| 初始输入与几何 | 拼接流体和壁的主机数组，跨空间的位置、质量、ID、ghost、初始速度和密度按实际 View 的 `span × sizeof(value)` 预留。保留原输入排列时同时保留对应票据。 | 同空间复用已有 View。上传分配传入同一 `exec`，主机镜像通过主机执行空间分配。`deep_copy(exec, ...)` 和 `exec.fence()` 完成后才交接。 |
| 格网与跨格重排 | 位置、质量、ID/ghost、排序键、正反排列、owned 行和 `cells+1` 偏移分别准入。 | 排序键用完并释放 View 后归还票据。旧格网与候选各自持有其引用，失败仍可读旧状态。 |
| 壁压力与连续性 | 压力阶段计入源系数、fluid 行映射、needed 标记、壁加速度。连续性阶段计入行映射、速率、标记和壁速度。跨空间情况计入各自额外的主机标记镜像、设备壁量副本，采样使用的 ID 镜像另按 `span` 计入。 | 标记读回后在主机采样，每个有贡献的槽位只写一次。压力上传后等待，连续性通过同实例上的归约完成消费，随后归还工作区。 |
| 时间层、诊断与输出 | 参与者持有已提交及候选的字段、行映射、历史、壁相位和位置缓冲。主机逐行读回和壁粒子读回按同时在用的镜像逐个预留。 | 完成实例上的写入后交接字段读权。只在成功路径发布新时间层。读回释放 View 后归还票据，调用方提供的输入仍由调用方持有。 |

`ResourceBudget` 计量 Nexora 控制的有效载荷。Kokkos/Thrust 内部排序、扫描、归约工作区，分配器元数据及 CUDA 上下文开销不在这个计量口径。进程 RSS 及跟踪到的 CUDA 分配使用独立测量。锁定 CUDA 包关闭 `KOKKOS_ENABLE_IMPL_CUDA_MALLOC_ASYNC`，实测为单 GPU。[格网、误差与内存测量](backend-grid-measurement.md) · [几何镜像](../../src/participants/sph/Geometry3D.hpp) · [步进预算](../../src/participants/sph/WcsphStep3D.cpp)

## CUDA 12.3 与 macOS CPU 复验

RTX 4090 上的 NVCC 12.3.52 在编译 `5c4c58c` 的参与者字段绑定时，拒绝了三个在模板回调内使用指定成员初始化的表达式。`cf909641e490835b9074ee1f188c1e468e10d95f` 改为在写租约有效期间给输出 View 逐项赋值。设备复验前逐一核对了该提交的 288 个跟踪文件。

| Release 执行配置 | float 全套 | double 全套 | 格网密度最大逐行相对误差（float / double） |
| --- | ---: | ---: | ---: |
| Apple M2 Pro，Serial | 201/201 | 199/199 | 1.194e−6 / 2.436e−15 |
| Apple M2 Pro，OpenMP + Serial | 206/206 | 204/204 | 1.194e−6 / 2.436e−15 |
| RTX 4090，CUDA + Serial | 207/207 | 205/205 | 1.194e−6 / 2.967e−15 |

CPU 使用 macOS 27.2.1 arm64、AppleClang 21.0.0 和 Kokkos 5.2.2。四份构建均重新编译了参与者，验证了目标依赖、80 位 Decimal 对照与搬迁安装消费。格网测量在显式 Serial 1 线程、OpenMP 1 和 4 线程的独立进程运行。修补版运行时间为 `2026-12-04T08:45:12+08:00` 至 `2026-12-04T08:45:51+08:00`。

在 Ubuntu 22.04.5、Xeon Gold 6338 和单张 RTX 4090 上，以 `unshare -Urn` 隔离网络，使用 GCC 11.4、NVCC 12.3.52、驱动 580.178.04、CMake 3.26.5 与 Ninja 1.10.1。Kokkos 5.2.2 使用 `CUDA + Serial`、`ADA89`、RDC OFF，配置和下游安装消费均使用该安装的 `nvcc_wrapper`。[离线复验命令](../../docs/architecture/build-and-validation.md#cuda-offline-replay)

首轮 CUDA 搬迁消费的三个下游测试均通过，外层 CTest 在配置拒绝测试期间达到 120 秒上限。`f686a15d3a6f506ab95640916b75ce8fa9fdbe13` 将 CUDA 安装套件的时限调为 300 秒。核验该提交的完整源树后，于 `2026-12-04T08:50:33+08:00` 至 `2026-12-04T08:54:07+08:00` 重跑两种精度。全部配置拒绝、设备读回、依赖图及 Decimal 验证通过。float 和 double 的安装测试分别用时 130.16 s 和 130.60 s，均包含真实 Serial 包的交叉拒绝。

设备格网测量从 4,096 个粒子建格，对 133 个 owned 行做独立全扫描对照。float 与 double 的最大相对误差分别为 `1.1939758756122012e−6` 和 `2.966828972397904e−15`。对于 `h=0.5` 的两粒子算例，两行均得到 `3.1830987930297852`（float）和 `3.1830988618379070`（double）。显式 CUDA 步进在固定壁、运动壁、试步失败及短步重试上的七项最大绝对误差与上文 RTX 4070 表一致。设备字段经 CUDA 租约写入并显式读回，Serial 消费该设备分配时得到 `unsupported`。

在同机分别执行两种精度的 Serial 和 CUDA `nexora_sph_tank_trajectory 6`，四次均完成 601 步，末时刻为 2.34765625 s。每种精度的 864 个 `(step, ID)`、每步时间和步长均匹配，216 个粒子始终在箱内，无穿壁记录。CUDA 相对 Serial 的最大位置分量差为 `3.71933e−5 m` 和 `6.04e−14 m`，最大密度差为 `1.220703125e−3 kg/m³` 和 `2.1e−12 kg/m³`（依次为 float、double）。

本次本地归档位于 `build/portability-replay-logs/`。CPU 包 `cf909641e490-macos-cpu.tar.gz` 的 SHA-256 为 `e7213d66421746c0ea1d8568029f4d68c2444e5fb1ff219a5584099779fd3768`。GPU 包 `f686a15d3a6f-rtx4090.tar.gz` 的 SHA-256 为 `b5f92fac40f78e592a1fc6848e8a4d9bbd5cc4adefad0afcc80cbf42571a45c5`，包含命令、首次失败日志、通过时的 XML、逐行误差汇总、轨迹 CSV 和比对脚本。两包均附逐文件摘要。

## 阶段 4 的 HIP 待验项

在实现提交 `4a2e70c8e7b4832decb2f42f790af0a6598a8e98` 上，CMake 可选设备集合中没有 HIP，WCSPH 也没有 HIP 显式实例化。本机物理 GPU 为 NVIDIA RTX 4070，WSL 暴露 `/dev/dxg`。未发现 AMD `/dev/kfd`、ROCm、`hipcc` 或 `rocminfo`。HIP 的配置准入、实现、编译、设备执行、数值和内存验收均待完成。

1. 在 AMD GPU 上另行供应锁定的 HIP + Serial Kokkos 包，记录 GPU 架构、编译器、运行时、包清单，验证匹配安装消费和交叉配置拒绝。
2. 在该执行实例上运行 float/double 格网、原始邻居顺序、CSR 密度和 `10/π` 解析算例，记录逐行误差及实测内存。
3. 通过同一 `Simulation` 入口验证共享壁槽、完整步进、字段签发与绑定、读回、失败发布与短步重试，分别对照显式 Serial 和独立参考。

MPI halo、持久 checkpoint 和暂停的 24³ 长期物理验收依各自计划推进。[当前构建矩阵](../../docs/architecture/build-and-validation.md)
