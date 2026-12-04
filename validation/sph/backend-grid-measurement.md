# WCSPH 建格、邻域和质量密度测量

本次测量以 `5f31427` 加本次可移植性变更的工作树为基线。测量器针对同一份生产实现使用 Serial、OpenMP 4 线程和 CUDA，分别运行 float 与 double。[测量器](../../tests/methods/sph/cell_grid_measurement.cpp) · [格网](../../src/methods/sph/neighbors/CellGrid.cpp) · [密度](../../src/methods/sph/Density3D.cpp)

## 测量范围

- 输入为乱序的 4,096 个粒子，包含 133 个 owned 行，粒子间距 0.25，平滑长度 `h = 1`。各运行使用同一固定种子、稳定 ID、坐标、质量及 ghost 标记。
- 每个进程在 Kokkos 运行时初始化后热身一次，再测量五次。每次从生成输入及填充主机字段开始，包含 CUDA 上传、建格排序与重排、密度中的邻域遍历、同步和结果读回。计时终点是主机可读取密度及其稳定 ID 映射。独立全扫描 CSR 在计时外生成参考并在每个样本后核对。逐行误差上界为 `32 × (邻居数 + 1) × ε(real)`。[独立参考](../../tests/methods/sph/cell_grid_oracle.hpp)
- 峰值为这段路径的 `ResourceBudget` 受控有效载荷，覆盖粒子输入、主机与设备字段、建格和重排缓冲、密度及读回。一份副本仍在持有时，其票据继续计入。Kokkos/Thrust 内部暂存、分配器及运行时开销、独立参考数据和实际进程 RSS 属于其他计量口径。

## 运行环境

WSL2 Ubuntu 22.04，内核 `6.18.33.2-microsoft-standard-WSL2`。Intel Core i5-13600KF 向 WSL 提供 8 个逻辑 CPU。CUDA 使用 NVIDIA GeForce RTX 4070，计算能力 8.9，驱动 621.01，显存 12,282 MiB。三个 Release 配置使用锁定的 Kokkos 5.2.2，CPU 编译器为 GCC 11.4.0，CUDA 使用 NVCC 12.5.40、同一 GCC 主机编译器以及安装中的 `nvcc_wrapper`。CMake 版本为 3.25.3。[依赖与 CUDA 配置](../../docs/architecture/build-and-validation.md#cuda-build-contract)

## 复跑

从仓库根目录执行。下面的依赖目录含分别供应的三个 Kokkos 配置和一个 GoogleTest 安装，构建目录可自行指定。

```bash
deps=/tmp/nexora-portability-run
output=/tmp/nexora-grid-measurement
export CUDA_ROOT=/usr/local/cuda-12.5
export NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++

for backend in serial openmp cuda; do
  pkg="$deps/kokkos-$backend"
  cxx=/usr/bin/g++
  if [ "$backend" = cuda ]; then
    pkg="$deps/kokkos-cuda-locked"
    cxx="$pkg/bin/nvcc_wrapper"
  fi
  for precision in float double; do
    double=OFF
    if [ "$precision" = double ]; then double=ON; fi
    build="$output/$backend-$precision"
    cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER="$cxx" \
      -DKokkos_DIR="$pkg/lib/cmake/Kokkos" -DGTest_DIR="$deps/gtest/lib/cmake/GTest" \
      -DNEXORA_ENABLE_DOUBLE_PRECISION="$double" -DNEXORA_BUILD_DOCS=OFF
    cmake --build "$build" --target nexora_sph_cell_grid_measurement
  done
done

for backend in serial openmp cuda; do
  workers=1
  if [ "$backend" = openmp ]; then workers=4; fi
  for precision in float double; do
    date --iso-8601=seconds
    OMP_PROC_BIND=false OMP_NUM_THREADS="$workers" \
      "$output/$backend-$precision/tests/methods/sph/nexora_sph_cell_grid_measurement" \
      "$backend" --kokkos-num-threads="$workers"
  done
done
```

## 结果

六种配置均以状态码 0 完成。三轮共 90 个计时样本和各配置的热身均通过逐行数值对照，六个 CMake 目标图均通过依赖检查。三轮受控字节峰值一致。

### 最终测量

CPU、GPU 和 Windows 的验证编译结束后，依次完成报表中的六组测量。采集开始和结束时均未发现 NVCC、GCC C++ 前端或 CUDA 编译前端进程。

| 执行空间 | 精度 | 开始时间 | 五次耗时（ms） | 中位数（ms） | 峰值受控字节 |
| --- | --- | --- | --- | ---: | ---: |
| Serial 1 线程 | float | `2026-12-03T21:23:38+08:00` | 1.784, 1.799, 1.756, 1.828, 1.790 | 1.790 | 336,440 |
| Serial 1 线程 | double | `2026-12-03T21:23:38+08:00` | 1.933, 1.871, 1.939, 1.947, 1.967 | 1.939 | 467,512 |
| OpenMP 4 线程 | float | `2026-12-03T21:23:38+08:00` | 0.809, 1.210, 0.808, 0.960, 0.898 | 0.898 | 336,440 |
| OpenMP 4 线程 | double | `2026-12-03T21:23:38+08:00` | 0.710, 0.680, 0.680, 0.675, 0.664 | 0.680 | 467,512 |
| CUDA RTX 4070 | float | `2026-12-03T21:23:39+08:00` | 1.199, 1.108, 1.811, 1.194, 1.068 | 1.194 | 438,840 |
| CUDA RTX 4070 | double | `2026-12-03T21:23:39+08:00` | 5.534, 5.679, 5.901, 5.388, 5.443 | 5.534 | 635,448 |

### 首轮

首轮采集时 WSL 同时有多项编译任务，端到端样本包含同机调度影响。OpenMP 耗时的离散程度在表中保留。

| 执行空间 | 精度 | 开始时间 | 五次耗时（ms） | 中位数（ms） | 峰值受控字节 |
| --- | --- | --- | --- | ---: | ---: |
| Serial 1 线程 | float | `2026-12-03T21:14:14+08:00` | 1.927, 1.791, 1.799, 1.875, 2.513 | 1.875 | 336,440 |
| Serial 1 线程 | double | `2026-12-03T21:14:19+08:00` | 3.008, 6.273, 4.252, 2.716, 2.709 | 3.008 | 467,512 |
| OpenMP 4 线程 | float | `2026-12-03T21:14:24+08:00` | 17.784, 5.901, 0.939, 0.923, 4.903 | 4.903 | 336,440 |
| OpenMP 4 线程 | double | `2026-12-03T21:14:28+08:00` | 1.192, 1.527, 52.318, 67.847, 28.778 | 28.778 | 467,512 |
| CUDA RTX 4070 | float | `2026-12-03T21:14:32+08:00` | 1.447, 1.390, 7.031, 1.428, 5.691 | 1.447 | 438,840 |
| CUDA RTX 4070 | double | `2026-12-03T21:14:40+08:00` | 8.089, 6.287, 6.530, 6.039, 6.481 | 6.481 | 635,448 |

### 复测

复测以相同命令顺序运行六种配置。采集前后观察到间歇运行的 CUDA CMake ABI 编译探针，独立轨迹采样在本轮完成后才启动。各配置的受控字节峰值与首轮一致。

| 执行空间 | 精度 | 开始时间 | 五次耗时（ms） | 中位数（ms） |
| --- | --- | --- | --- | ---: |
| Serial 1 线程 | float | `2026-12-03T21:18:15+08:00` | 1.842, 1.848, 1.782, 1.908, 1.815 | 1.842 |
| Serial 1 线程 | double | `2026-12-03T21:18:15+08:00` | 2.269, 1.868, 1.981, 2.754, 1.928 | 1.981 |
| OpenMP 4 线程 | float | `2026-12-03T21:18:16+08:00` | 1.155, 0.697, 0.690, 0.754, 0.688 | 0.697 |
| OpenMP 4 线程 | double | `2026-12-03T21:18:16+08:00` | 1.459, 0.892, 0.722, 0.737, 0.745 | 0.745 |
| CUDA RTX 4070 | float | `2026-12-03T21:18:16+08:00` | 5.720, 1.699, 3.019, 1.596, 2.746 | 2.746 |
| CUDA RTX 4070 | double | `2026-12-03T21:18:16+08:00` | 6.920, 6.104, 9.991, 8.472, 8.469 | 8.469 |

## 提交 `4a2e70c8e7b4832decb2f42f790af0a6598a8e98` 的审查补测

测量器保留相同的 4,096 粒子输入、稳定 ID 和逐行相对容差 `32 × (邻居数 + 1) × ε(real)`。它对五个计时样本报告实际最大逐行相对误差。热身也通过校验。计时结束后另算两个质量为 1 的 owned 粒子，距离和平滑长度均为 0.5。每行解析值为 `10/π`，报告两个稳定 ID 各自的有符号偏差和相对误差，所用相对容差为 `64 × ε(real)`。[测量器](../../tests/methods/sph/cell_grid_measurement.cpp) · [独立参考](../../tests/methods/sph/cell_grid_oracle.hpp)

Linux 主机采用单独一轮 `--host-rss`。测量器在每个计时区开始前向 `/proc/self/clear_refs` 写入 5，将进程 `VmHWM` 重置到当前 RSS，并在计时结束后从 `/proc/self/status` 读取高水位。结果以 KiB 记录，包含计时区开始时仍驻留的参考和运行时数据。普通进程由 GNU time 另记完整进程 RSS 高水位，覆盖初始化、参考计算、热身、解析例及收尾。两个 RSS 指标均使用 Linux 的主机驻留计量口径。

CUDA 用本机 Nsight Systems 2024.2.3 的 `--cuda-memory-usage=true`。仅 CUDA 测量器发出 NVTX 标签，范围从开始准备输入前到结果读回后的完成点。捕获从进程启动开始，按同一进程和设备累加可追踪的动态 Device 分配与释放，并保留计时区开始时仍在用的分配。记录覆盖 Nsight 捕获的分配级暂存操作，例如 Kokkos 或 Thrust 经 CUDA allocator 请求的工作区。物理显存驻留、驱动和上下文的内部开销、静态设备符号、主机 pinned memory 及池中未使用的预留属于其他口径。单独使用普通运行的计时。

### 阶段 2 CPU 数值与计时

`2026-12-03T21:57:52+08:00` 至 `2026-12-03T21:57:53+08:00`。每种精度的 Serial 1 线程、OpenMP 1 线程与 OpenMP 4 线程均以独立进程运行。六个普通进程和六个窗口 RSS 进程全部以状态码 0 结束，每个进程的热身和五个样本逐行通过独立 CSR 对照。

| 执行空间 | 精度 | 五次耗时（ms） | 中位数（ms） | 实际最大逐行相对误差 | 受控峰值（B） |
| --- | --- | --- | ---: | ---: | ---: |
| Serial 1 线程 | float | 1.797, 1.837, 1.761, 1.826, 1.874 | 1.826 | 1.1939758756122012e−6 | 336,440 |
| OpenMP 1 线程 | float | 1.690, 1.672, 1.672, 1.644, 1.704 | 1.672 | 1.1939758756122012e−6 | 336,440 |
| OpenMP 4 线程 | float | 0.736, 0.715, 0.709, 0.692, 0.699 | 0.709 | 1.1939758756122012e−6 | 336,440 |
| Serial 1 线程 | double | 2.254, 1.897, 1.819, 1.843, 1.913 | 1.897 | 2.966828972397904e−15 | 467,512 |
| OpenMP 1 线程 | double | 1.837, 1.768, 1.815, 1.767, 1.865 | 1.815 | 2.966828972397904e−15 | 467,512 |
| OpenMP 4 线程 | double | 0.766, 0.764, 0.795, 0.708, 0.715 | 0.764 | 2.966828972397904e−15 | 467,512 |

三种 CPU 模式的 `h = 0.5` 解析例分别给出下表实测值。解析参考为 `3.183098861837906715273` kg/m³。

| 精度 | ID 7 实测 | ID 11 实测 | ID 7 有符号偏差 | ID 11 有符号偏差 | 两行相对误差 | 相对容差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| float | 3.18309879302978515625 | 3.18309879302978515625 | −6.880812155902333e−8 | −6.880812155902333e−8 | 2.161670891971412e−8 | 7.62939453125e−6 |
| double | 3.183098861837907023187 | 3.183098861837907023187 | +3.079134169858833e−16 | +3.079134169858833e−16 | 9.673385287445815e−17 | 1.4210854715202004e−14 |

### 阶段 2 CPU 主机内存

| 执行空间 | 精度 | 五个计时区的 VmHWM（KiB） | 计时区最大 VmHWM（KiB） | 普通进程全程 RSS 峰值（KiB） |
| --- | --- | --- | ---: | ---: |
| Serial 1 线程 | float | 5,820 / 6,092 / 6,096 / 6,144 / 6,144 | 6,144 | 6,080 |
| OpenMP 1 线程 | float | 6,320 / 6,512 / 6,512 / 6,512 / 6,512 | 6,512 | 6,384 |
| OpenMP 4 线程 | float | 6,364 / 6,588 / 6,636 / 6,668 / 6,668 | 6,668 | 6,376 |
| Serial 1 线程 | double | 6,192 / 6,384 / 6,388 / 6,388 / 6,516 | 6,516 | 6,508 |
| OpenMP 1 线程 | double | 6,556 / 6,684 / 6,940 / 6,940 / 7,036 | 7,036 | 6,960 |
| OpenMP 4 线程 | double | 6,584 / 7,000 / 7,000 / 7,000 / 7,000 | 7,000 | 6,712 |

### 阶段 4 CUDA 格网数值与计时

`2026-12-03T22:03:33+08:00` 至 `2026-12-03T22:03:39+08:00`，RTX 4070 的设备 0。每种精度分别运行普通计时、窗口 RSS 和 Nsight 三个独立进程。每个进程的热身与五次计时样本逐行通过独立 CSR 对照，两个 `h = 0.5` 粒子均通过 `10/π` 校验。六个进程均以状态码 0 结束。

| 精度 | 五次普通耗时（ms） | 中位数（ms） | 实际最大逐行相对误差 | 受控峰值（B） |
| --- | --- | ---: | ---: | ---: |
| float | 1.407, 1.350, 1.374, 1.339, 1.382 | 1.374 | 1.1939758756122012e−6 | 438,840 |
| double | 4.864, 4.796, 4.810, 4.799, 4.751 | 4.799 | 2.966828972397904e−15 | 635,448 |

解析例两个稳定 ID 的实测值和有符号偏差与 CPU 表中同精度对应行一致。float 的 ID 7 和 11 均为 `3.18309879302978515625` kg/m³，偏差均为 `−6.880812155902333e−8` kg/m³。double 的 ID 7 和 11 均为 `3.183098861837907023187` kg/m³，偏差均为 `+3.079134169858833e−16` kg/m³。

### 阶段 4 CUDA 格网内存

| 精度 | 五个计时区的主机 VmHWM（KiB） | 计时区最大主机 VmHWM（KiB） | 普通进程全程主机 RSS 峰值（KiB） |
| --- | --- | ---: | ---: |
| float | 126,032 / 126,176 / 126,176 / 126,224 / 126,224 | 126,224 | 125,680 |
| double | 126,188 / 126,348 / 126,444 / 126,540 / 126,540 | 126,540 | 126,172 |

| 精度 | NVTX 入窗时动态设备在用（B） | 计时区动态设备峰值（B） | 计时区峰值增量（B） |
| --- | ---: | ---: | ---: |
| float | 880,640 | 1,218,752 | 338,112 |
| double | 880,640 | 1,349,824 | 469,184 |

每种精度的五个 NVTX 窗口得到相同的三项设备读数。两份 trace 各有 117 对动态设备分配和释放，活动记录均属于同一个进程和设备，动态记录中没有内存池关联。原始 trace、SQLite、事件解析和校验和保存在复验目录 `evidence/grid/`。

| trace | SHA-256 |
| --- | --- |
| `cuda-float.device.nsys-rep` | `a3d3e503383f3a7aeb577096b23783ce12a681fc0407c40ae6c72f4b7a6b0904` |
| `cuda-double.device.nsys-rep` | `0ea30040e2aa905cd0a81cfec17c63ee18c227e91cded6dc5751708c8876b31a` |

### 阶段 4 CUDA 6³ 静水箱全进程内存

`2026-12-03T22:07:33+08:00` 至 `2026-12-03T22:07:42+08:00`。同一归档提交的 CUDA float 和 double 各运行一次普通进程和一次 Nsight 进程，四次均以状态码 0 结束。每次完成 601 步，末时刻为 2.34765625 s，216 个粒子均留在箱内。同精度在普通和追踪进程中生成的四份 CSV 逐字节一致。每个进程使用独立输出目录。[静水箱轨迹入口](../../tests/methods/sph/hydrostatic_trajectory.cpp)

这里的 CUDA 动态设备峰值从进程启动到退出，累计同一进程和设备的动态分配记录，包含该进程中经 CUDA allocator 跟踪到的排序暂存。主机 RSS 和耗时来自无追踪的独立进程，也覆盖启动、CSV 写出和关闭。

| 精度 | 普通进程耗时（s） | 全进程主机 RSS 峰值（KiB） | 全进程动态设备峰值（B） | 动态设备分配/释放对数 |
| --- | ---: | ---: | ---: | ---: |
| float | 0.88 | 129,296 | 988,760 | 6,647 |
| double | 1.36 | 129,624 | 1,061,912 | 6,647 |

原始 trace、SQLite、四次轨迹的 CSV 与校验和保存在复验目录 `evidence/grid/tank6/`。float 和 double 的 Nsight 进程分别在 `2026-12-03T22:07:34+08:00` 和 `2026-12-03T22:07:39+08:00` 开始。

| trace | SHA-256 |
| --- | --- |
| `float.device.nsys-rep` | `c0a9ad6b33242ace134b316851be939d04cac2f5dd1c390a2f17b2bcb87d79b9` |
| `double.device.nsys-rep` | `a8585b55f0d27ebc35be473c30baf92b9cf377c7daaa448bfeaa517b5d856d2b` |

### 复跑审查补测

以该提交的 `git archive` 源码按前文工具链构建 `nexora_sph_cell_grid_measurement`，在独立进程运行每项配置。下例使用本次复验目录。

```bash
replay=/tmp/nexora-portability-run/replay-4a2e70c8e7b4
capture="$replay/evidence/grid"
mkdir -p "$capture"
export OMP_PROC_BIND=false
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/cuda-12.5/lib64

measure() {
  local backend=$1 precision=$2 threads=$3
  local binary="$replay/build/$backend-$precision/tests/methods/sph/nexora_sph_cell_grid_measurement"
  local prefix="$capture/$backend-$precision-$threads"
  local options=("$backend" "--kokkos-num-threads=$threads")
  if [ "$backend" = cuda ]; then options+=(--kokkos-device-id=0); fi
  export OMP_NUM_THREADS="$threads"
  /usr/bin/time -f 'process_peak_rss_kib=%M' -o "$prefix.process-rss.txt" \
    "$binary" "${options[@]}" >"$prefix.measurement.log"
  "$binary" "${options[@]}" --host-rss >"$prefix.host-rss.log"
}

for precision in float double; do
  measure serial "$precision" 1
  measure openmp "$precision" 1
  measure openmp "$precision" 4
done

nsys=/usr/local/cuda-12.5/bin/nsys
for precision in float double; do
  measure cuda "$precision" 1
  binary="$replay/build/cuda-$precision/tests/methods/sph/nexora_sph_cell_grid_measurement"
  trace="$capture/cuda-$precision.device"
  "$nsys" profile --trace=cuda,nvtx --cuda-memory-usage=true --sample=none \
    --cpuctxsw=none --stats=false --output="$trace" \
    "$binary" cuda --kokkos-num-threads=1 --kokkos-device-id=0
  "$nsys" export --type sqlite --output="$trace.sqlite" "$trace.nsys-rep"
done
```

Nsight 2024.2.3 的 SQLite 枚举将动态 Device 标为 `memKind = 2`，分配和释放的 `memoryOperationType` 分别为 0 和 1。五个样本在一个进程、一个设备上顺序执行。将下例保存为 `device-memory.py`，用 `python3 device-memory.py "$trace.sqlite"` 读取单份 trace。

```python
import sqlite3
import sys

with sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True) as db:
    ranges = db.execute("""
        SELECT start, end FROM NVTX_EVENTS
        WHERE text = 'nexora.sph.grid.sample' AND end > start ORDER BY start
    """).fetchall()
    events = db.execute("""
        SELECT start, globalPid, deviceId, contextId, address, bytes, memoryOperationType
        FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE memKind = 2 ORDER BY start, rowid
    """).fetchall()
assert len(ranges) == 5 and events
assert all(first[1] < second[0] for first, second in zip(ranges, ranges[1:]))
assert len({(event[1], event[2]) for event in events}) == 1
pending, live_bytes = {}, 0

def apply(event):
    global live_bytes
    _, _, _, context, address, size, operation = event
    key = (context, address)
    if operation == 0:
        assert key not in pending
        pending[key] = size
        live_bytes += size
    else:
        assert operation == 1 and pending.pop(key) == size
        live_bytes -= size

index = 0
print("sample,baseline_device_bytes,peak_device_bytes,peak_increase_bytes")
for sample, (start, end) in enumerate(ranges, start=1):
    while index < len(events) and events[index][0] < start:
        apply(events[index])
        index += 1
    baseline = peak = live_bytes
    first = index
    while index < len(events) and events[index][0] <= end:
        apply(events[index])
        peak = max(peak, live_bytes)
        index += 1
    assert index > first
    print(f"{sample},{baseline},{peak},{peak-baseline}")
for event in events[index:]:
    apply(event)
assert not pending and live_bytes == 0
```

### 复跑 6³ 全进程内存

从同一归档提交构建 `nexora_sph_tank_trajectory`。沿用上文的 `replay`、`capture`、`nsys` 和 CUDA 运行环境。对两种精度分别执行。

```bash
export OMP_NUM_THREADS=1 KOKKOS_DEVICE_ID=0
mkdir -p "$capture/tank6"
for precision in float double; do
  binary="$replay/build/cuda-$precision/tests/methods/sph/nexora_sph_tank_trajectory"
  prefix="$capture/tank6/$precision"
  /usr/bin/time -f 'elapsed_seconds=%e process_peak_rss_kib=%M' \
    -o "$prefix.process-time.txt" "$binary" 6 "$prefix-plain"
  "$nsys" profile --trace=cuda --cuda-memory-usage=true --sample=none \
    --cpuctxsw=none --stats=false --output="$prefix.device" "$binary" 6 "$prefix-profiled"
  "$nsys" export --type sqlite --output="$prefix.device.sqlite" "$prefix.device.nsys-rep"
done
```

查询每个 SQLite 中的进程级动态设备高水位。

```sql
WITH live AS (
  SELECT globalPid, deviceId,
    SUM(CASE memoryOperationType WHEN 0 THEN bytes ELSE -bytes END)
      OVER (PARTITION BY globalPid, deviceId ORDER BY start, rowid) AS bytes_in_use
  FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE memKind = 2
)
SELECT globalPid, deviceId, MAX(bytes_in_use) FROM live GROUP BY globalPid, deviceId;
```
