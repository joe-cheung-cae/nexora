# CPU package replay

Source revision `4a2e70c8e7b4832decb2f42f790af0a6598a8e98` was exported with
`git archive`. Both builds used that snapshot, separate empty build directories,
the existing Kokkos 5.2.2 installations and GoogleTest 1.17.0. All commands ran
under `unshare --user --map-root-user --net` on WSL with only `lo` visible.
The host CPU was a 13th Gen Intel Core i5-13600KF with eight logical CPUs
visible to Linux. GNU C and C++ were both version 11.4.0. No `OMP_*`
environment variables were set. The later SPH thread-count runs explicitly
select one or four threads; stage 1 used OpenMP's default of eight.

| Release float profile | Run interval (UTC+08:00, 2026-12-03) | CTest | Relocated consumer's nested CTest | Default concurrency |
| --- | --- | --- | --- | --- |
| Serial | 21:53:58–21:54:16 | 5/5 | 3/3 | 1 |
| OpenMP + Serial | 21:54:16–21:54:39 | 5/5 | 3/3 | 8 |

The following commands reproduce the two build and test invocations inside the
isolated shell. The original expanded arguments, output and timestamps are in
`$run/stage1/replay.log`. The shell exited 0. Both graph checks passed.

```sh
set -eu
base=/tmp/nexora-portability-run
run=$base/replay-4a2e70c8e7b4
test "$(cat "$run/revision")" = 4a2e70c8e7b4832decb2f42f790af0a6598a8e98
export PATH=/home/joe/opt/cmake-3.25.3-linux-x86_64/bin:/tmp/nexora-portability-tools/usr/bin:/usr/bin:/bin
export CC=/usr/bin/gcc CXX=/usr/bin/g++
cd "$run/src"
for profile in serial openmp; do
    other=serial
    if test "$profile" = serial; then other=openmp; fi
    export NEXORA_TEST_OTHER_KOKKOS_DIR="$base/kokkos-$other/lib/cmake/Kokkos"
    b="$run/stage1/$profile"
    cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DNEXORA_ENABLE_DOUBLE_PRECISION=OFF \
        -DKokkos_DIR="$base/kokkos-$profile/lib/cmake/Kokkos" \
        -DGTest_DIR="$base/gtest/lib/cmake/GTest"
    cmake --build "$b" --parallel 3 --target nexora nexora_reference_cli_oracle nexora_kokkos_tests
    python3 tools/check_dependencies.py --graph "$b/nexora-target-graph.json"
    ctest --test-dir "$b" --no-tests=error --verbose \
        -R 'nexora_(kokkos_tests|cli_inspect_build|cli_case_suite|embedded_reference_profile|install_consumer)' \
        --output-junit "$b/tests.xml"
done
```

Both source and installed numerical probes verified 32 scalar, vector and matrix
results, managed const ownership and strided subviews on each compiled CPU
execution space. Final values were 86 (integer) and 15.75 (float).
The CLI and embedded checks exercised explicit Serial Reference execution.
For the Serial build, `inspect-build` reported `kokkos_devices=SERIAL`,
`kokkos_execution_space=Serial` and `cpu_execution=kokkos_serial`. For
the OpenMP build it reported `kokkos_devices=OPENMP;SERIAL`,
`kokkos_execution_space=OpenMP` and `cpu_execution=kokkos_openmp,kokkos_serial`.
Both reported `reference_execution_space=Serial` and `cuda_smoke=off`.
The two configure-time mismatch diagnostics reported `device set 'SERIAL', found
'OPENMP;SERIAL'` and `device set 'OPENMP;SERIAL', found 'SERIAL'`.

A separate executable linked to each real Kokkos package initialized a
`Kokkos::ScopeGuard` and printed `Kokkos::DefaultExecutionSpace{}.concurrency()`.
Both exited 0; the measurement finished at `2026-12-03T21:54:44+08:00`.
Its source, CMake configuration and transcript are in `$run/stage1/concurrency`.

## Windows default profile

Windows x64 independently built a fresh `git archive` of the same SHA under
`build/win-4a2e70c8e7b4/src`, using MSVC 19.38.33133.0, Ninja, CMake 3.26.4,
and the existing `.cache/vs-k522` and `.cache/vs-g117` packages. This run
used local dependencies without downloads. Windows network access was available.
The Release Serial float build completed all 81 Ninja steps. The target graph
passed with the absolute path to `out/nexora-target-graph.json`.
CTest passed 201/201 with zero failures, skips or disabled tests in 47.75 s.
The 80-significant-digit Python Decimal oracle passed directly against the
original `out/Testing/Temporary/LastTest.log`. The run began at
`2026-12-03T21:59:38+08:00` and finished at `2026-12-03T22:01:27+08:00`.
The local replay directory contains `out/full.xml`, `ctest.log` and
`full-precision.json`.
