# Build and validation specification

- Revision: `2026-12-03T21:02:32+08:00`
- Status: Serial, OpenMP + Serial and CUDA + Serial packages implemented. Full [Phase 1](phase-1-design-review.md) remains open.
- Official-source verification: `2026-11-06T15:45:05+08:00` (CUDA compilation/package contract; no build or dependency acquisition)
- Entry point: [architecture overview](overview.md); foundation contracts: [Kokkos design](kokkos-design.md)

The default build uses Serial. A separate Kokkos installation explicitly selects OpenMP or CUDA. Reference executes in Serial in all three builds. Independent consumer tests install and relocate Nexora, compile a native View computation and read back the results. [SPH numerical evidence](../../validation/sph/backend-portability.md) · [Original Serial CI validation](serial-ci-validation.md)

## Real precision configuration

`nexora::real`, declared in `nexora/core/Real.hpp` and included by `Types.hpp`, defaults to `float`. Set `-DNEXORA_ENABLE_DOUBLE_PRECISION=ON` to select `double`. Generated and installed `nexora/core/Config.hpp` fixes the configuration as 0/1 for both the library and its consumers; conflicting compiler-macro overrides and explicitly conflicting downstream precision requests are rejected. Precision is a package configuration, so use separate clean build and install prefixes for the two choices and rebuild consumers; do not mix headers and libraries from different configurations. An overlaid install does not remove stale files.

Reference and SPH use `real` for physical state, material parameters, geometry, numerical operators and scratch storage. Simulation clocks, field validity intervals, requested durations, scheduling limits and wall trajectory sampling times use `double`. An integrator checks that its requested duration converts to a finite positive `real` before using it in the kernel. Routine Serial tests use float Debug and float Release. The 24³ hydrostatic tank acceptance is paused in CTest and Serial CI. Resume it in float Release with the original thresholds after introducing the high-precision SPH algorithm. Explicit double builds exercise compatibility with the optional precision. `FieldDescriptor` defaults to `real_scalar_type` (float32/float64 for the configured alias); explicitly typed external/integer storage must declare its actual dtype. The double reference keeps its existing thresholds; float is checked against a documented roundoff bound, and both use an independent 80-digit Decimal oracle. Current migration results are recorded in [real numerical validation](real-numerics-validation.md); [alias configuration validation](real-precision-validation.md) is the earlier evidence before numerical migration.

## Dependency and language lock

| Item | Requirement | Evidence or rationale |
| --- | --- | --- |
| Kokkos | **5.2.2**, commit **`8e15454876298832f013ebcaf08d53825b5bda40`** | [Official release](https://github.com/kokkos/kokkos/releases/tag/5.2.2), [release commit](https://github.com/kokkos/kokkos/commit/8e15454876298832f013ebcaf08d53825b5bda40); release date shown as 2026-09-10; exact seconds/timezone were not obtained from the release summary |
| GoogleTest | **1.17.0**, required when `BUILD_TESTING=ON` | Exact local config package with compiler-matched libraries. [Source, digest and license](../../third_party/README.md#googletest-provenance-record) · [Test development plan](googletest-development-plan.md) |
| Lepton | Vendored host scalar subset from OpenMM **8.6.1**, commit **`b399af4725573963b46d6c1083fdcf7a37615857`** | Private prescribed-motion expression parsing and symbolic differentiation; MIT notices, fixed archive digest, file manifest and scalar-only patch in [provenance](../../third_party/lepton/README.md). No JIT, vector evaluator, thread runtime or build-time download |
| C++ | **20**, consistent for Kokkos, Nexora and downstream consumers | Pinned [standard selection](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/cmake/kokkos_pick_cxx_std.cmake) and [standard validation](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/cmake/kokkos_test_cxx_std.cmake) |
| CMake | **3.25.2+** for every Nexora target configuration | Kokkos's [top-level minimum is 3.22](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/CMakeLists.txt), but [CUDA as a CMake language requires 3.25.2](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/cmake/kokkos_enable_options.cmake); use one stricter project floor |
| Generator / architecture | Ninja; 64-bit target; record exact Ninja version | Reproducible runner profile; Kokkos's pinned top-level source treats 32-bit as experimental |
| Default CPU execution | Kokkos Serial, with GPU and MPI disabled | Current limited slice; not a general upstream support claim |
| Kokkos license | `Apache-2.0 WITH LLVM-exception` | [Pinned upstream LICENSE](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/LICENSE) |

The official release archive SHA-256 is `d6557aaef39302282a15f9c770433d1fcdf4e961dfd6d9ed726b9d0d0f546b9f`, verified against its official manifest; the annotated tag resolves to the locked commit. See [provenance](../../third_party/README.md). `latest`, `develop`, a moving branch, and a version range are not acceptable dependency locks.

The live [requirements page](https://kokkos.org/kokkos-core-wiki/get-started/requirements.html) and [configuration guide](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html) are useful references, but the exact commit's source takes precedence where a general documentation minimum differs. In particular, a generic CMake 3.16 claim must not override the pinned source requirements above.

On MSVC, a `RelWithDebInfo` build looks for a matching import first, followed by `Release`, a CMake `NOCONFIG` export and finally an unqualified imported location. This applies to the installed Nexora libraries, Kokkos and the GoogleTest targets used by the test build. An explicit target mapping takes precedence over the consumer's default mapping, including on previously imported targets. [Package regression](../../tests/package/kokkos_mapping/CMakeLists.txt)

With CMake 4.4.3 on macOS arm64, a consumer linked and ran against a prefix containing separate Debug and Release Nexora archives. The default chose both Release archives, and an explicit Debug mapping chose both Debug archives. Ninja and Ninja Multi-Config checked the selected paths with CMake 3.25.2 and 4.4.3. Windows-target generation verified the DLL and import-library paths. A separate Release float Serial run on Windows x64 with MSVC 19.38.33133.0 linked and executed the relocated consumer on 2026-12-03.

## Prescribed-motion expression dependency

The internal `nexora_lepton` static target is built from the checked-in scalar interpreter sources with C++20 and upstream Windows static-library macros. It is not installed or exported and does not provide numerical storage, execution policies or device kernels. Kokkos remains the required execution/storage foundation for Nexora numerical work. Prescribed-motion expressions and their symbolic derivatives are evaluated on the host; motion ownership and failure handling follow the existing `motion` boundary. Numerical validation and supported inputs are recorded in [motion validation](../../validation/sph/velocity-driven-wall-serial.md); historical tables retain their original source and toolchain scope.

## Host solver error diagnostics

WCSPH and Reference use native C++ `try` blocks with `NEXORA_SOLVER_CATCH` at host boundaries that return `Status` or `Result<T>`. `solver::raise` and `solver::require` preserve a domain error's status. The catch macro maps `std::bad_alloc` to `resource_exhausted` and other `std::exception` types to `execution_failure`. Callers with a separate policy for unknown exceptions can append their own `catch (...)`. [Implementation and example](host-error-handling-plan.md)

The private `nexora_solver_errors` target enables `NEXORA_SOLVER_DIAGNOSTICS` in Debug and RelWithDebInfo. These configurations print a thrown domain error's file, line, function and message to standard error. Step boundaries also include the candidate step and physical time. Release compiles out call-site capture and diagnostic output. All three configurations use the same status mapping and rollback paths. [CPU presets](../../CONTRIBUTING.md#current-cpu-checks)

On macOS 27.2.1 arm64 with CMake 4.4.3, Ninja 1.13.2 and Kokkos 5.2.2 Serial, AppleClang 21.0.0.21000401 passed all 203 float and 201 double CTest cases in each of the three configurations by `2026-11-30T15:07:09+08:00`. All six runs passed the dependency check and the 80-digit Decimal reference check. A rejected WCSPH density step preserved the accepted rows in each configuration. Debug and RelWithDebInfo each emitted one diagnostic at step 1 and time 0.5. Release emitted none. [Density rollback regression](../../tests/methods/sph/continuity_tests.cpp)

On the same host, Homebrew GCC 16.2.0 passed all 203 float Debug CTest cases, the dependency check and the Decimal check with the default Darwin linker settings at `2026-11-30T15:06:10+08:00`. The grid-admission and moving-wall callbacks both mapped a derived allocation exception to `resource_exhausted`. [Grid admission test](../../tests/methods/sph/cell_grid_tests.cpp) · [Moving-wall test](../../tests/methods/sph/verlet_window_tests.cpp)

## Compiler baseline versus Nexora validation

The following are upstream floors from the pinned [compiler checks](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/cmake/kokkos_compiler_id.cmake). They do not prove every compiler/library/driver combination works for Nexora.

| Configuration | Upstream compiler floor | Nexora target treatment |
| --- | --- | --- |
| Serial / OpenMP CPU | GCC 10.4.0 or Clang 14.0.0 | First acceptance profiles; verify the compiler's C++20 standard library and OpenMP runtime when enabled |
| CUDA | NVCC 12.2.0; upstream also checks Clang CUDA 15.0.0 | Initial CUDA acceptance uses `nvcc_wrapper` with NVCC and a toolkit-compatible host compiler; other CUDA compilation routes are outside the initial profile |
| HIP | HIPCC 6.2.0 | Future optional Kokkos profile; ROCm/driver/GPU combination requires its own execution evidence |
| MSVC CPU | 19.30 | Windows x64 MSVC 19.38.33133.0 exercised the Release float Serial package |
| Other compilers/platforms | Consult pinned checks and upstream support notes | IntelLLVM, NVHPC, SYCL and AppleClang are not implicitly accepted Nexora profiles |

Choose exact compiler, standard library, toolkit, driver and OS patch versions when provisioning each runner; save them with the artifact manifest. Meeting a minimum is only a configuration prerequisite. GPU toolkit/host-compiler compatibility and explicit device architecture selection remain necessary. Do not derive AppleClang support from the LLVM Clang version number alone.

## Offline dependency lifecycle

**Provisioning process:**

1. A separate, explicitly networked acquisition job obtains the official 5.2.2 source distribution or a Git checkout at the locked commit. The Nexora configure/build never performs this step.
2. For an archive, obtain the release's [SHA-256 manifest](https://github.com/kokkos/kokkos/releases/download/5.2.2/kokkos-5.2.2-SHA-256.txt), signature and provenance listed on the release page; verify the artifact and record the resulting digest and verification method. For Git, verify the full commit and release-tag association and preserve the checkout identity. Any packaged Git snapshot also receives an artifact SHA-256.
3. Store the source, license/notices, provenance and manifest in an approved local artifact cache or mirror. Record local patches explicitly; the acquired archive has none. No binaries or large archives belong in this repository.
4. On the offline machine, verify the cached artifact digest before unpacking; build and install Kokkos with the chosen C++ standard, compiler, architecture and execution-space options. Give each incompatible configuration a separate prefix. Pre-provision any compiler/OpenMP/GPU/MPI runtime dependencies as well.
5. Configure Nexora against that exact installed Kokkos using explicit `Kokkos_DIR`. A controlled `CMAKE_PREFIX_PATH` is also sufficient for Serial. Native single-config builds also search the [checkout's local install prefixes](../../CONTRIBUTING.md#current-cpu-checks) after the standard package paths. Do not introduce download-based FetchContent or a package-manager bootstrap. Missing or incompatible dependencies fail with an actionable error.
6. Build, test and install Nexora, then build and run a separate downstream consumer with the network disabled. Record source IDs, digests, configuration, command outputs and execution evidence. Keep local paths in a manifest, not embedded as mandatory absolute paths in exported targets.

“Offline” means all inputs are already provisioned. It does not mean dependency-free. Reproducibility means the source/toolchain/options/hardware profile is recorded and repeatable; it does not promise bitwise-identical numerical results across execution spaces or compilers. Never change numerical tolerances merely to make a new backend pass.

<a id="current-serial-provisioning-and-proposed-package-examples"></a>
## CPU provisioning and offline replay

Run from the checkout in Bash with local release archives, CMake, Ninja, Python and GCC. Separate the two installations, manifests and builds. GoogleTest can share a prefix when compiler and configuration match.

```sh
work=$(mktemp -d)
archives="$PWD/.cache/dist"
for profile in serial openmp; do
  selector=()
  if [[ $profile == openmp ]]; then selector=(--openmp); fi
  python3 tools/validate_serial.py "${selector[@]}" --cc gcc --cxx g++ --config Release provision \
    --archive "$archives/kokkos-5.2.2.tar.gz" --gtest-archive "$archives/googletest-1.17.0.tar.gz" \
    --prefix "$work/kokkos-$profile" --gtest-prefix "$work/gtest" --logs "$work/logs-$profile"
done
for profile in serial openmp; do
  selector=()
  other=openmp
  if [[ $profile == openmp ]]; then selector=(--openmp); other=serial; fi
  OMP_NUM_THREADS=4 OMP_PROC_BIND=false NEXORA_TEST_OTHER_KOKKOS_DIR="$work/kokkos-$other/lib/cmake/Kokkos" \
    python3 tools/validate_serial.py "${selector[@]}" --cc gcc --cxx g++ --config Release verify \
    --prefix "$work/kokkos-$profile" --gtest-prefix "$work/gtest" --work-dir "$work/build-$profile" \
    --logs "$work/logs-$profile" --precisions float double
done
```

The verifier checks the dependency digests, target graph, CTest results, Decimal oracle and relocated consumers. In a network-disabled namespace append `--require-network-blocked` to verify isolation. CI supplies the other real Kokkos installation to test both cross-profile rejections. Installed consumers inherit Kokkos through `nexora::data`. [CI definitions](../../.github/workflows/ci.yml) · [Standalone consumer](../../tests/package/consumer/CMakeLists.txt)

<a id="cuda-build-contract"></a>
## First CUDA compilation and installed-consumer contract

CUDA + Serial uses C++20 through the installed `bin/nvcc_wrapper` for each numerical CXX translation unit and each consumer. The C compiler is the ordinary host C compiler. This profile uses one GPU architecture with RDC and mixed-language compilation disabled.

### Fixed-source basis

The following evidence is the official **5.2.2 tag associated with locked commit `8e15454876298832f013ebcaf08d53825b5bda40`**, not the `develop` examples returned by Context7:

| Source | Consequence for this profile |
| --- | --- |
| [Top-level language selection](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/CMakeLists.txt#L69) | Default compile language is CXX; enabling `Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE` with CUDA changes it. Keep that option and `Kokkos_ENABLE_MULTIPLE_CMAKE_LANGUAGES` OFF. |
| [nvcc_wrapper](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/bin/nvcc_wrapper) | Compiles `.cpp` through NVCC, takes the host compiler from `NVCC_WRAPPER_DEFAULT_COMPILER`, and selects NVCC through `CUDA_ROOT` or PATH. Set both explicitly; the wrapper's fallback architecture is not a Nexora target selection. |
| [Architecture handling](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/cmake/kokkos_arch.cmake#L936) | `Kokkos_ARCH_<GPU_TOKEN>=ON` selects one GPU architecture. Wrapper mode supplies compile/link architecture flags; exported `Kokkos_CUDA_ARCHITECTURES` records the numeric architecture. Multiple GPU architecture selections fail upstream. |
| [Installed package metadata](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/cmake/KokkosConfigCommon.cmake.in) | Exports `Kokkos_DEVICES`, `Kokkos_ARCH`, compiler identity/version, `Kokkos_CXX_STANDARD`, enabled options and `Kokkos_CUDA_ARCHITECTURES`; `kokkos_check` checks requested devices/architectures. |
| [Installed compiler selection](https://github.com/kokkos/kokkos/blob/8e15454876298832f013ebcaf08d53825b5bda40/cmake/KokkosConfig.cmake.in#L28) | A non-wrapper consumer can otherwise trigger automatic launcher redirection. Nexora explicitly sets `Kokkos_LAUNCH_COMPILER=OFF` before discovery and requires the wrapper instead. `Kokkos_COMPILE_LANGUAGE` is exported. |

### Configuration interface and profile discovery

Select the local package's `lib/cmake/Kokkos` as `Kokkos_DIR` and its `bin/nvcc_wrapper` as `CMAKE_CXX_COMPILER`. CMake identifies the host compiler. Kokkos exports NVIDIA and the NVCC version. Nexora verifies the manifest's source digest, single architecture, compiler and wrapper digests, installed metadata and libraries, and the architecture flags on the imported core target. Installed Nexora also matches the device set, architecture, options, TPLs, host compiler and CUDA toolchain identity.

Use absolute `NVCC_WRAPPER_DEFAULT_COMPILER` and `CUDA_ROOT` during configure, compile, link and consumption. Build commands verify the configured tool paths. Architecture is supplied when building Kokkos. Nexora rejects conflicting manual architecture flags, RDC, mixed-language packages, missing or changed wrappers, `CMAKE_CUDA_ARCHITECTURES` and every value of `NEXORA_GPU_BACKEND`. [Source profile checks](../../cmake/NexoraKokkos.cmake) · [Installed package checks](../../cmake/NexoraConfig.cmake.in)

The provisioner reads a checksum-verified upstream archive and writes the manifest as JSON. Configuration reads selected JSON values as data and compares them with files and tool paths taken from the selected installation and environment. A local manifest is an integrity record. Supply Kokkos and its CMake package files from the trusted provisioning step, since CMake executes a selected package's configuration during discovery.

Kokkos 5.2.2's unmodified wrapper splits compiler input paths containing literal spaces. Give hardware builds whitespace-free paths for the source, build directory and package prefixes. Physical directories may contain spaces. The following aliases preserve the physical locations and are suitable for `cmake -S`, `-B`, `Kokkos_DIR` and `CMAKE_CXX_COMPILER`. Keep them available for the lifetime of the build.

```sh
paths=$(mktemp -d /tmp/nexora-paths.XXXXXX)
ln -s "$source_dir" "$paths/src"
ln -s "$build_root" "$paths/build"
ln -s "$kokkos_prefix" "$paths/kokkos"
# Configure with -S "$paths/src" -B "$paths/build/nexora"
# and use "$paths/kokkos/bin/nvcc_wrapper" and "$paths/kokkos/lib/cmake/Kokkos".
```

An embedding project with `BUILD_TESTING=OFF` configured, compiled and ran the Reference CLI using these aliases for a copied source tree, build root and relocated CUDA Kokkos prefix, each with spaces in its physical path, at `2026-12-03T21:07:07+08:00` (exit 0). Reference correctly reported an unqualified embedded configuration and refused controlled test-fixture execution.

### CUDA offline replay

Reuse the local archives, work directory and host-compiler-matched GoogleTest from the CPU commands. This example uses the architecture and toolkit of the measured RTX 4070. Supply the correct GPU token and compiler/toolkit paths for another runner.

```sh
export NVCC_WRAPPER_DEFAULT_COMPILER=/usr/bin/g++
export CUDA_ROOT=/usr/local/cuda-12.5
python3 tools/provision_cuda.py --archive "$archives/kokkos-5.2.2.tar.gz" \
  --arch ADA89 --prefix "$work/kokkos-cuda" --jobs 4
for precision in float double; do
  double=OFF
  if [[ $precision == double ]]; then double=ON; fi
  build="$work/cuda-$precision"
  cmake -G Ninja -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_COMPILER="$work/kokkos-cuda/bin/nvcc_wrapper" -DKokkos_DIR="$work/kokkos-cuda/lib/cmake/Kokkos" \
    -DGTest_DIR="$work/gtest/lib/cmake/GTest" -DNEXORA_ENABLE_DOUBLE_PRECISION="$double"
  cmake --build "$build" --parallel 4
  python3 tools/check_dependencies.py --graph "$build/nexora-target-graph.json"
  NEXORA_TEST_OTHER_KOKKOS_DIR="$work/kokkos-serial/lib/cmake/Kokkos" \
    ctest --test-dir "$build" --no-tests=error --output-on-failure
done
```

For package-only validation build `nexora nexora_kokkos_tests nexora_reference_cli_oracle` and select `-R '^nexora_(kokkos_tests|cli_case_suite|install_consumer)'` in CTest. The provisioner removes its temporary source and build trees. The independent relocated consumer includes the typed data headers, links only `nexora::data` and executes the native View probe using the installed wrapper. It requires the same compiler environment and local package directories. [Provisioner](../../tools/provision_cuda.py) · [View probe](../../tests/kokkos/view_probe.hpp)

### Configuration and execution evidence

The following Release package checks ran under Ubuntu 22.04.5 WSL2 (kernel 6.18.33.2), Intel Core i5-13600KF, GCC 11.4.0, CMake 3.25.3 and Ninja 1.10.1. Each configured, compiled and executed the relocated consumer. All 32 scalar/vector/matrix rows and the strided column matched, including the final integer 86 and real value 15.75.

| Profile | Actual execution and compatibility checks | Completed, exit 0 |
| --- | --- | --- |
| Serial, float | Serial View readback, matching consumer, real OpenMP Kokkos rejected | `2026-12-03T21:01:32+08:00` |
| OpenMP + Serial, float | Separate Serial and OpenMP View readbacks, matching consumer, real Serial Kokkos rejected | `2026-12-03T21:02:20+08:00` |
| CUDA + Serial, float and double | Serial and CUDA readbacks in source and installed consumer, Reference CLI, real Serial Kokkos rejected. RTX 4070, NVCC 12.5.40, driver 621.01, sm_89 | Float `2026-12-03T21:02:32+08:00`, double `2026-12-03T21:07:01+08:00` |
| HIP | Requires an AMD/ROCm run. The current package checks reject HIP. | Unverified |
| MPI | Optional two-rank C API smoke. Distributed numerical execution and GPU-aware transfers need separate validation. | [Serial CI record](serial-ci-validation.md) |

The CUDA suite also exercised missing and inconsistent manifests, changed build environment, a replacement host compiler, multiple GPU architectures, RDC, mixed languages and architecture overrides at the source and installed boundaries. CUDA Kokkos manifest SHA-256 was `e8b524dad74314ce52f648dea4f70f06c234561fce9e4a0ccaefcd62c1367f7f`. The installed wrapper SHA-256 was `3ad4f409f0a430b42f5f7114f0ae6412bc83dff117e68e11269250a6066c7d8a`. Local package runs used previously supplied inputs. Network isolation has separate CI evidence. Production SPH precisions, actual thread counts, device coverage and numerical comparisons are recorded in [SPH backend validation](../../validation/sph/backend-portability.md).

## Evidence and acceptance

The detailed representative cases and task dependencies are owned by [phase-1 design review](phase-1-design-review.md), especially P1-01 (lock), P1-02 (build), P1-05 (CPU/CUDA instantiation), P1-10 (acceptance/performance), and P1-11 (cutover). This document adds build-specific acceptance:

- In an environment with network access disabled, configure/build/test/install the default Serial profile using only the verified local dependency prefix; run a clean installed-package consumer.
- Verify missing Kokkos, wrong version, incompatible backend/configuration, unsupported combinations and missing GPU architecture fail explicitly without native fallback or network access.
- Check build and install target graphs, public includes and transitive package dependencies against the new architecture; replace the bootstrap checker policy together with the new targets.
- For each accepted profile, preserve manifest, exact commands, exit statuses, passed/failed/skipped counts, build metadata, compiler/runtime versions, hardware/device details, and ISO 8601 timestamps with seconds and timezone.
- Distinguish **configured**, **compiled**, **executed**, **numerically validated**, and **performance measured**. A configuration flag proves only requested/available build capability; a skipped or missing-device test establishes no device execution. Record performance only with workload, synchronization, repetitions, tolerance and comparison baseline fixed.

See [CPU slice validation](kokkos-cpu-slice-validation.md) for actual results and limits. See [SPH backend validation](../../validation/sph/backend-portability.md) for method-level CUDA and OpenMP results. Full Phase 1 and distributed numerical validation remain open.
