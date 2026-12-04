# Contributing

Search [existing issues](https://github.com/joe-cheung-cae/nexora/issues) before reporting a bug or proposing a change. In your pull request, describe the change, link any relevant issue, and note which checks you ran.

## Read the design boundary first

The [architecture overview](docs/architecture/overview.md) is the authoritative entry point. The Serial CPU foundation, minimal reference state lifecycle, and managed Serial field binding and leases are implemented. See the [Phase 1 review](docs/architecture/phase-1-design-review.md) for the remaining tasks. C++20, CMake 3.25.2+, Ninja and a locally provisioned exact Kokkos 5.2.2 package are required. Serial is the default. OpenMP + Serial and CUDA + Serial require an explicit matching `Kokkos_DIR`. See [build and validation](docs/architecture/build-and-validation.md) for acquisition and package requirements, and the [CPU foundation](docs/architecture/kokkos-cpu-slice-validation.md) and [reference lifecycle](docs/architecture/reference-lifecycle-validation.md) records for actual results.

## C++ formatting

Use clang-format 18.1.8 on your `PATH`, for example by running `pipx install clang-format==18.1.8`. The check covers Git-tracked C++ and CUDA sources and headers, excluding vendored code under `third_party/` and CMake header templates (`.hpp.in`). The root `.clang-format` defines the Google-based style with four-space indentation and a 100-column limit.

```sh
bash tools/clang_format.sh        # Check formatting without editing files
bash tools/clang_format.sh --fix  # Apply formatting in place
```

After cloning, run `./tools/install_hooks.sh` to set the clone's Git hooks directory to `.githooks`.
The hook checks the staged contents of changed C++ and CUDA files using the staged
format configuration. If a file fails, format it and stage the intended changes again.

Run `git blame --ignore-revs-file .git-blame-ignore-revs -- <file>` to trace lines across
the repository-wide reformat.

## Current CPU checks

Test builds require a locally provisioned **GoogleTest 1.17.0**. The Serial validator supplies it alongside Kokkos from checksum-verified archives. For a native single-config build, the same checkout search convention described below applies to `.cache/dependencies/googletest-1.17.0/install-<lowercase-build-type>`. To use your own installation, pass its `lib/cmake/GTest` directory as `GTest_DIR`. Use `-DBUILD_TESTING=OFF` to build the libraries and CLI with Kokkos alone. [Offline provisioning commands](docs/architecture/serial-ci-validation.md#重跑) · [GoogleTest development plan](docs/architecture/googletest-development-plan.md)

For a native single-config build, CMake also searches a provisioned `.cache/dependencies/kokkos-5.2.2/install-<lowercase-build-type>` prefix in the checkout. Non-MSVC builds and MSVC `RelWithDebInfo` builds also search `install-release`. The normal CMake package paths take precedence. To select another verified installation, set `Kokkos_DIR` to its `lib/cmake/Kokkos` directory. CMake caches the resolved package. On MSVC, use separate build directories or `--fresh` when switching configurations. Use Debug dependencies with the default Debug runtime and Release dependencies with the default `RelWithDebInfo` runtime. Use `--fresh` when reusing a build directory created by the old bootstrap, so the removed GPU option is not retained in its cache.

```sh
cmake --fresh --preset cpu-debug -DKokkos_DIR="<kokkos-debug-prefix>/lib/cmake/Kokkos" \
  -DGTest_DIR="<gtest-debug-prefix>/lib/cmake/GTest"
cmake --build --preset cpu-debug
ctest --preset cpu-debug
cmake --fresh --preset cpu-release -DKokkos_DIR="<kokkos-release-prefix>/lib/cmake/Kokkos" \
  -DGTest_DIR="<gtest-release-prefix>/lib/cmake/GTest"
cmake --build --preset cpu-release
ctest --preset cpu-release
cmake --fresh --preset cpu-relwithdebinfo -DKokkos_DIR="<kokkos-release-prefix>/lib/cmake/Kokkos" \
  -DGTest_DIR="<gtest-release-prefix>/lib/cmake/GTest"
cmake --build --preset cpu-relwithdebinfo
ctest --preset cpu-relwithdebinfo
```

CTest discovers each GoogleTest case under `<target>.<suite>.<case>`. Run `ctest --preset cpu-debug -N -L gtest` to list the C++ cases or `ctest --preset cpu-debug -R '^nexora_reference_tests\.Reference\.EulerConvergence$'` to execute one. Running the full preset also exercises the CLI and relocated installation.

Host solver boundaries use native C++ `try/catch`. Their private `NEXORA_SOLVER_DIAGNOSTICS` setting enables detailed diagnostics in Debug and RelWithDebInfo and disables them in other configurations. The installed package does not expose this setting.

The default `nexora::real` type is `float`; configure with `-DNEXORA_ENABLE_DOUBLE_PRECISION=ON` for `double`. Use a separate clean build and install prefix for each precision and rebuild downstream consumers. The installed generated configuration fixes the type and rejects conflicting consumer requests or conflicting compiler-macro overrides. Existing reference numerical fields, parameters, operators and transport use `real`; time contracts remain `double`. Field metadata defaults to `real_scalar_type` and must match actual storage. Both precisions require numerical validation, including the independent Decimal oracle described in [real numerical validation](docs/architecture/real-numerics-validation.md).

The same CTest suite checks Reference Euler convergence, requested-duration rounding, atomic step publication, retained const snapshots, numerical failure, and resource cleanup. The Reference method and participant are internal build targets. The installed CLI can check, plan, and execute [Reference cases](docs/architecture/reference-case.md). The `nexora_field_binding_tests` exercise native View binding, alias arbitration, and lease lifetime. The `nexora_transport_tests` exercise external ownership, explicit local packing, and per-consumer completion. The `nexora_transport_receive_tests` exercise stable-ID unpack and verify that validation failures preserve the destination. Installed-package tests cover the Simulation lifecycle, schema-only consumption, typed data headers, transitive Kokkos computation, and both time include paths. Keep every participant and retained snapshot inside the application's Kokkos runtime lifetime.

The package is required offline; configuration does not download it. `nexora::data` propagates Kokkos; the new installed consumer uses only that exported Nexora target. Legacy exec exports and their bootstrap consumer have been removed. Use a clean install prefix when verifying the package: installing over an existing prefix does not remove obsolete headers or libraries. `NEXORA_GPU_BACKEND` is rejected for every value; the old native CUDA source is dormant. HIP awaits independent AMD hardware validation. The `mpi-debug` preset retains an optional MPI C API smoke probe.

The [Serial validation runner](docs/architecture/serial-ci-validation.md) provisions the checksum-verified archives in a separate step, then uses the local Kokkos and GoogleTest packages for the dependency check, CTest, Decimal oracle and relocated package consumer. Routine validation uses float Debug and Release. The 24³ hydrostatic tank acceptance is paused. Re-enable it in float Release when the high-precision SPH algorithm is introduced. Use `--precisions float double` to additionally validate double, including for precision, packaging or merge acceptance. The double trajectory executable can be run manually for comparisons. Use matching Debug and Release Kokkos packages for MSVC. CI runs both precisions on Linux GCC, Linux Clang and Windows MSVC, with a separate float MPI smoke on Linux. See the runner record for the profiles actually executed.

## OpenMP and CUDA validation

Give Serial, OpenMP and CUDA distinct dependency prefixes, build directories and logs. The CPU validator accepts `--openmp` before `provision` or `verify`. Use `--precisions float double` and actual multi-thread execution for OpenMP. Set `NEXORA_TEST_OTHER_KOKKOS_DIR` to the opposite real installation when running the package tests. The Linux/GCC OpenMP CI job verifies both cross-profile rejections. [Offline CPU commands](docs/architecture/build-and-validation.md#cpu-provisioning-and-offline-replay)

For CUDA, provision the locked archive with `tools/provision_cuda.py`, an NVIDIA architecture, `NVCC_WRAPPER_DEFAULT_COMPILER` and `CUDA_ROOT`. Select the installed `bin/nvcc_wrapper` as the CXX compiler in Nexora and downstream projects. `inspect-build` reports Kokkos devices, default execution space, CUDA architecture where applicable, and Reference's actual Serial space. The float and double CUDA package probes have executed on RTX 4070 with NVCC 12.5.40. For physical paths containing spaces, use the whitespace-free aliases documented in the build contract. Record compile, runtime, numerical and performance results separately. [CUDA commands and package evidence](docs/architecture/build-and-validation.md#cuda-offline-replay) · [SPH numerical evidence](validation/sph/backend-portability.md)

## API documentation

Document installed interfaces in their headers, including protected extension
points for `ParticipantIF` implementations. Use Doxygen comments (`///` or
`/** ... */`) for caller-facing contracts. Describe relevant preconditions,
ownership, lifetime, failure behavior and publication rules. Match `@param`
names to the declaration and use `@ref` for API links. The reference includes
undocumented public declarations, so check both the API index and the rendered
text on each page you change. When editing implementation members, document
their ownership and lifecycle in Doxygen comments and review the rendered
private member sections in the maintainer reference.

The [README](README.md#documentation) shows how to enable documentation.
From that build directory, build `nexora_docs` for the installed API reference
at `docs/html/index.html` or `nexora_internal_docs` for the maintainer reference
at `docs-internal/html/index.html`. Both pages open offline. The maintainer
target uses a local Graphviz `dot` for both views on a class page. The
overview shows the connected types. The UML detail adds fields and methods.
Read the member declarations and comments for ownership and lifetime details.

To repeat the positive documentation checks with local Doxygen and Graphviz
and the verified Release Kokkos package, run from the checkout root.

```sh
docs_checks_root=$(mktemp -d)
python3 tools/validate_docs.py --kokkos-prefix "<kokkos-release-prefix>" \
  --work-dir "$docs_checks_root/builds" --logs "$docs_checks_root/logs"
```

CI uses Doxygen 1.9.8. For a pre-provisioned binary, pass its full path with
`--doxygen`. The maintainer layout and template declarations produced errors
with Ubuntu 22.04's Doxygen 1.9.1. A complete local replay used a separately
supplied upstream Doxygen 1.9.8 executable and the installed Graphviz 2.43.0
in a network-disabled namespace on 2026-12-03.

The validator uses clean float and double builds with `BUILD_TESTING=OFF`.
It checks that an ordinary build leaves the API home page absent and that the
explicit `nexora_docs` target creates it. It checks navigation, public and
protected declarations, rendered contracts and the configured `nexora::real`
alias. It also checks that Doxygen fails with the expected diagnostics for a
wrong `@param` name and an unresolved explicit `@ref`. For the internal
reference it checks the same type links and relationships in the overview
and detailed SVGs, the field declarations in UML nodes, and the private
member table. It also checks the WCSPH guide's navigation, rendered text and
links to documented declarations. Open the
float build's `docs-internal/html/index.html` to review class pages and their
clickable diagrams offline.

## Change expectations after design approval

- Keep changes focused and preserve numerical contracts. Implement the accepted Kokkos boundaries; remove obsolete native/provider routes according to the migration map.
- Add meaningful tests for new behavior. Numerical changes require explicit approval and correctness evidence; optimization needs repeatable measurements for the same workload and tolerance.
- Require Kokkos even on CPU; keep GPU and MPI opt-in. Default configure, build, test, install, and downstream consumption must not fetch dependencies. Missing, wrong-version, or incompatible Kokkos installations must produce a clear error.
- Export required Kokkos dependencies transitively and test installed-package consumption in a clean, offline downstream build. Check compiler/ABI, execution-space, and architecture compatibility, not just a package's version string.
- Update architecture rules, dependency checks, package tests, and ADRs when changing supported contracts or configurations.
- Report unsupported and unvalidated configurations explicitly. Never silently substitute another backend or numerical method. Device tests that skip do not pass device acceptance; compile-only evidence is not runtime validation.
- Record exact source/toolchain/configuration, hardware, command, exit status, test counts, numerical tolerance, and ISO 8601 timestamp with seconds and timezone. Use the evidence states in [build and validation](docs/architecture/build-and-validation.md).
- Follow [AGENTS.md](AGENTS.md) for repository-specific collaboration rules.

## License and provenance

Submit original contributions that you are authorized to license under Nexora's [BSD 3-Clause License](LICENSE). Confirm provenance and reuse rights before importing legacy or third-party material. The [dependency policy](third_party/README.md) records Kokkos's license, required notices, local provisioning, and the lock upgrade process.
