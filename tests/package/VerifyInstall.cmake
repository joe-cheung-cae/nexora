cmake_minimum_required(VERSION 3.25.2)

include(CMakePackageConfigHelpers)

if(NOT "${expected_double_precision}" MATCHES "^[01]$")
    message(FATAL_ERROR "expected_double_precision must be independently supplied as 0 or 1")
endif()
math(EXPR conflicting_double_precision "1 - ${expected_double_precision}")

set(config_args)
if(config)
    set(config_args --config "${config}")
endif()

file(REMOVE_RECURSE "${scratch}/installed" "${scratch}/relocated" "${scratch}/consumer"
    "${scratch}/consumer-source" "${scratch}/negative")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${project_build}"
    ${config_args} --prefix "${scratch}/installed" COMMAND_ERROR_IS_FATAL ANY)
file(RENAME "${scratch}/installed" "${scratch}/relocated")
file(GLOB_RECURSE private_headers "${scratch}/relocated/*.hpp")
string(CONCAT private_header_pattern
    "/(FieldIssuer|ExternalField|TransportBuilder|TransportReceiver|"
    "EntityCapacity|EntityOrder|Permutation|CsrAdjacency|StructureState|ResourceBudget|SolverErrors|"
    "Density3D|Participant|Participant3D|Geometry3D|ParticleFields3D|NeighborView3D|CellGrid|Pressure3D|Verlet3D|cell_grid_oracle|wcsph_oracle|"
    "AdamiWallPressure3D|TaitEos|SphBoundary|WcsphParticipant3D|WcsphStep3D|Continuity3D|PrescribedMovingWall3D|PrescribedMotion|"
    "(methods|participants)/(reference|sph)/.*)[.]hpp$")
list(FILTER private_headers INCLUDE REGEX "${private_header_pattern}")
if(private_headers)
    message(FATAL_ERROR "Private implementation headers leaked into the installation: ${private_headers}")
endif()
file(GLOB_RECURSE private_artifacts "${scratch}/relocated/*")
list(FILTER private_artifacts INCLUDE REGEX
    "/(lib)?nexora_(methods_sph|participants_sph|sph_tests|sph_tank_trajectory|lepton|prescribed_motion|solver_errors|solver_error_tests)([.][^/]*)?$|/(Lepton|lepton/.*)[.]h$")
if(private_artifacts)
    message(FATAL_ERROR "Internal build artifacts leaked into the installation: ${private_artifacts}")
endif()
file(GLOB_RECURSE installed_cmake_files "${scratch}/relocated/${package_dir}/*.cmake")
foreach(package_file IN LISTS installed_cmake_files)
    file(READ "${package_file}" package_content)
    string(TOLOWER "${package_content}" package_content)
    if(package_content MATCHES "solver_errors|solvererrors|nexora_solver_diagnostics")
        message(FATAL_ERROR "Private solver error target or compile settings leaked into ${package_file}")
    endif()
endforeach()
file(GLOB_RECURSE retired_headers "${scratch}/relocated/*.hpp")
list(FILTER retired_headers INCLUDE REGEX
    "/nexora/(exec/.*|core/ArrayView|core/math/(Vec|Tensor)|data/FieldView)[.]hpp$")
if(retired_headers)
    message(FATAL_ERROR "Retired public headers are still installed: ${retired_headers}")
endif()

set(consumer_copy "${scratch}/consumer-source")
file(COPY "${consumer_source}/CMakeLists.txt" "${consumer_source}/main.cpp"
    "${consumer_source}/time.cpp" "${consumer_source}/schema.cpp"
    "${consumer_source}/field_binding.cpp" "${consumer_source}/kokkos.cpp" "${view_probe}"
    DESTINATION "${consumer_copy}")

set(generator_args -G "${generator}")
if(generator_platform)
    list(APPEND generator_args -A "${generator_platform}")
endif()
if(generator_toolset)
    list(APPEND generator_args -T "${generator_toolset}")
endif()

# Limit fresh multi-config consumers to the configuration installed for this CTest run.
set(ENV{CMAKE_CONFIGURATION_TYPES} "${config}")
set(configure_args ${generator_args}
    "-DCMAKE_MAKE_PROGRAM=${make_program}"
    "-DCMAKE_CXX_COMPILER=${cxx_compiler}"
    "-DCMAKE_CXX_FLAGS=${cxx_flags}")
if(APPLE)
    string(REPLACE ";" "\\;" osx_architectures "${osx_architectures}")
    list(APPEND configure_args
        "-DCMAKE_OSX_ARCHITECTURES=${osx_architectures}"
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=${osx_deployment_target}"
        "-DCMAKE_OSX_SYSROOT=${osx_sysroot}")
endif()

set(nexora_arg "-DNexora_DIR=${scratch}/relocated/${package_dir}")
set(source_arg "-DCMAKE_C_COMPILER=${c_compiler}")
set(precision_expectation_arg "-DNEXORA_TEST_EXPECT_DOUBLE_PRECISION=${expected_double_precision}")
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${consumer_copy}" -B "${scratch}/consumer"
    ${configure_args} "-DCMAKE_BUILD_TYPE=${config}" "${nexora_arg}" "-DKokkos_DIR=${kokkos_dir}"
    -DCMAKE_DISABLE_FIND_PACKAGE_GTest=TRUE "${precision_expectation_arg}" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${scratch}/consumer" ${config_args}
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${scratch}/consumer"
    -C "${config}" --verbose COMMAND_ERROR_IS_FATAL ANY)

# Exercise the RelWithDebInfo import mapping even when CTest runs another configuration.
# CUDA validates the imported library artifacts. The MSVC mapping fixture uses
# synthetic library locations and is exercised by both host CPU configurations.
set(mappings default variable noconfig)
if(expected_default_space STREQUAL "Cuda")
    set(mappings)
endif()
foreach(mapping IN LISTS mappings)
    set(mapping_args)
    set(mapping_config RELEASE)
    set(expected_location release)
    if(mapping STREQUAL "variable")
        list(APPEND mapping_args -Dexplicit_variable_mapping=ON)
        set(expected_location debug)
    elseif(mapping STREQUAL "noconfig")
        set(mapping_config NOCONFIG)
        set(expected_location noconfig)
    endif()
    set(mapping_build "${scratch}/kokkos-mapping-${mapping}")
    file(REMOVE_RECURSE "${mapping_build}")
    execute_process(COMMAND "${CMAKE_COMMAND}"
        -S "${project_source}/tests/package/kokkos_mapping" -B "${mapping_build}"
        ${configure_args} "${nexora_arg}" "-DKokkos_DIR=${kokkos_dir}"
        -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CONFIGURATION_TYPES=RelWithDebInfo
        "-Dmapping_config=${mapping_config}" "-Dexpected_location=${expected_location}"
        ${mapping_args} COMMAND_ERROR_IS_FATAL ANY)
    file(READ "${mapping_build}/selected-RelWithDebInfo.txt" selected_location)
    file(READ "${mapping_build}/expected.txt" expected_selection)
    if(NOT selected_location STREQUAL expected_selection)
        message(FATAL_ERROR "Package ${mapping} mapping selected '${selected_location}', expected '${expected_selection}'")
    endif()
endforeach()

# Exercise the relocated executable using only artifacts staged under scratch.
set(cli_oracle_copy "${scratch}/cli oracle${cli_executable_suffix}")
file(COPY_FILE "${cli_oracle}" "${cli_oracle_copy}" ONLY_IF_DIFFERENT)
set(cli_fixture_copy "${scratch}/relocated cli fixtures")
file(REMOVE_RECURSE "${cli_fixture_copy}")
file(COPY "${fixture_dir}/" DESTINATION "${cli_fixture_copy}" FILES_MATCHING PATTERN "*.case")
file(COPY_FILE "${cli_suite}" "${scratch}/relocated-cli-suite.cmake")
set(relocated_cli "${scratch}/relocated/${cli_install_bindir}/${cli_executable_name}")
if(NOT EXISTS "${relocated_cli}")
    message(FATAL_ERROR "Relocated Nexora CLI was not installed at ${relocated_cli}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}"
    "-Dcli=${relocated_cli}"
    "-Doracle=${cli_oracle_copy}"
    "-Dfixture_dir=${cli_fixture_copy}"
    "-Dscratch=${scratch}/relocated-cli-suite"
    "-Dexpected_default_space=${expected_default_space}"
    "-Dexpected_precision=${expected_precision}"
    -P "${scratch}/relocated-cli-suite.cmake"
    COMMAND_ERROR_IS_FATAL ANY)

function(expect_configure_rejection case source expected_diagnostic)
    execute_process(COMMAND "${CMAKE_COMMAND}" -S "${source}" -B "${scratch}/negative/${case}"
        ${configure_args} "-DCMAKE_BUILD_TYPE=${config}" ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    string(REGEX REPLACE "[ \t\r\n]+" " " diagnostic "${output}\n${error}")
    string(FIND "${diagnostic}" "${expected_diagnostic}" diagnostic_position)
    if(result STREQUAL "0" OR diagnostic_position EQUAL -1)
        message(FATAL_ERROR "${case} did not reject the configuration as expected.\n${output}\n${error}")
    endif()
    message(STATUS "${case} rejected with '${expected_diagnostic}'")
endfunction()

function(expect_source_and_consumer_rejection case expected_diagnostic)
    expect_configure_rejection("source-${case}" "${project_source}" "${expected_diagnostic}"
        "${source_arg}" ${ARGN})
    expect_configure_rejection("consumer-${case}" "${consumer_copy}" "${expected_diagnostic}"
        "${nexora_arg}" ${ARGN})
endfunction()

foreach(version_request IN ITEMS "0.1" "0.1.0 EXACT")
    string(REPLACE " " "-" case "consumer-version-${version_request}")
    set(version_probe "${scratch}/negative/${case}-source")
    file(WRITE "${version_probe}/CMakeLists.txt"
        "cmake_minimum_required(VERSION 3.25.2)\n"
        "project(NexoraVersionProbe LANGUAGES CXX)\n"
        "find_package(Nexora ${version_request} CONFIG REQUIRED NO_DEFAULT_PATH)\n")
    expect_configure_rejection("${case}" "${version_probe}" "NexoraConfig.cmake, version: 0.2.0"
        "${nexora_arg}" "-DKokkos_DIR=${kokkos_dir}")
endforeach()

expect_configure_rejection(consumer-precision-mismatch "${consumer_copy}" "Nexora precision mismatch"
    "${nexora_arg}" "-DKokkos_DIR=${kokkos_dir}" "${precision_expectation_arg}"
    "-DNEXORA_ENABLE_DOUBLE_PRECISION=${conflicting_double_precision}")

# Restrict package discovery to this scratch root so a system Kokkos cannot mask a failure.
set(fixture_root "${scratch}/negative/packages")
set(isolate_kokkos "-DCMAKE_FIND_ROOT_PATH=${fixture_root}" "-DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY")
expect_source_and_consumer_rejection(missing-kokkos
    "Could not find a package configuration file provided by \"Kokkos\""
    ${isolate_kokkos} "-DKokkos_DIR=${fixture_root}/missing")

set(wrong_version_dir "${fixture_root}/wrong-version")
file(WRITE "${wrong_version_dir}/KokkosConfig.cmake" "# Mock Kokkos package for version rejection.\n")
write_basic_package_version_file("${wrong_version_dir}/KokkosConfigVersion.cmake"
    VERSION 5.2.1 COMPATIBILITY ExactVersion ARCH_INDEPENDENT)
expect_source_and_consumer_rejection(wrong-kokkos-version "version: 5.2.1"
    ${isolate_kokkos} "-DKokkos_DIR=${wrong_version_dir}")

# A directory-only search keeps a system or checkout-local GTest from masking these failures.
set(gtest_fixture "${fixture_root}/gtest")
file(MAKE_DIRECTORY "${gtest_fixture}")
set(isolate_gtest "-DCMAKE_FIND_ROOT_PATH=${gtest_fixture}" "-DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY")
expect_configure_rejection(source-missing-gtest "${project_source}"
    "Could not find a package configuration file provided by \"GTest\""
    "${source_arg}" -DBUILD_TESTING=ON "-DKokkos_DIR=${kokkos_dir}" ${isolate_gtest})
file(WRITE "${gtest_fixture}/GTestConfig.cmake" "# Mock package for version rejection.\n")
write_basic_package_version_file("${gtest_fixture}/GTestConfigVersion.cmake"
    VERSION 1.16.0 COMPATIBILITY ExactVersion ARCH_INDEPENDENT)
expect_configure_rejection(source-wrong-gtest-version "${project_source}" "version: 1.16.0"
    "${source_arg}" -DBUILD_TESTING=ON "-DKokkos_DIR=${kokkos_dir}"
    "-DGTest_DIR=${gtest_fixture}" ${isolate_gtest})

expect_configure_rejection(source-legacy-gpu-backend "${project_source}" "NEXORA_GPU_BACKEND was removed"
    "${source_arg}" "-DKokkos_DIR=${kokkos_dir}" "-DNEXORA_GPU_BACKEND=NONE")
expect_configure_rejection(consumer-legacy-gpu-backend "${consumer_copy}" "NEXORA_GPU_BACKEND was removed"
    "${nexora_arg}" "-DKokkos_DIR=${kokkos_dir}" "${precision_expectation_arg}" "-DNEXORA_GPU_BACKEND=CUDA")
expect_configure_rejection(consumer-empty-gpu-backend "${consumer_copy}" "NEXORA_GPU_BACKEND was removed"
    "${nexora_arg}" "-DKokkos_DIR=${kokkos_dir}" "${precision_expectation_arg}" "-DNEXORA_GPU_BACKEND=")
expect_source_and_consumer_rejection(cxx17 "Nexora requires C++20"
    "-DKokkos_DIR=${kokkos_dir}" "-DCMAKE_CXX_STANDARD=17")

function(expect_incompatible_kokkos case expected_diagnostic incompatible_setting)
    set(mock_dir "${fixture_root}/${case}")
    file(WRITE "${mock_dir}/KokkosConfig.cmake" [=[
# Mock same-version Kokkos metadata. The last setting is deliberately incompatible.
set(Kokkos_DEVICES SERIAL)
set(Kokkos_CXX_STANDARD 20)
set(Kokkos_COMPILE_LANGUAGE CXX)
set(Kokkos_CXX_COMPILER_ID "${CMAKE_CXX_COMPILER_ID}")
set(Kokkos_CXX_COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}")
add_library(Kokkos::kokkos INTERFACE IMPORTED)
]=] "${incompatible_setting}\n")
    write_basic_package_version_file("${mock_dir}/KokkosConfigVersion.cmake"
        VERSION 5.2.2 COMPATIBILITY ExactVersion ARCH_INDEPENDENT)
    expect_source_and_consumer_rejection("${case}" "${expected_diagnostic}"
        ${isolate_kokkos} "-DKokkos_DIR=${mock_dir}")
endfunction()

if(NOT expected_default_space STREQUAL "Serial")
    expect_configure_rejection(implicit-candidate-package "${project_source}" "requires an explicit matching Kokkos_DIR"
        "${source_arg}" "-DCMAKE_PREFIX_PATH=${kokkos_dir}")
    set(expected_other_devices SERIAL)
    if(expected_default_space STREQUAL "Cuda")
        set(expected_devices "CUDA;SERIAL")
    else()
        set(expected_devices "OPENMP;SERIAL")
    endif()
else()
    set(expected_other_devices "OPENMP;SERIAL")
    set(expected_devices SERIAL)
endif()
if(DEFINED ENV{NEXORA_TEST_OTHER_KOKKOS_DIR})
    set(other_dir "$ENV{NEXORA_TEST_OTHER_KOKKOS_DIR}")
    if(NOT EXISTS "${other_dir}/KokkosConfig.cmake")
        message(FATAL_ERROR "Missing other installed Kokkos package at '${other_dir}'")
    endif()
    expect_configure_rejection(cross-profile "${consumer_copy}"
        "device set '${expected_devices}', found '${expected_other_devices}'"
        "${nexora_arg}" "${precision_expectation_arg}" "-DKokkos_DIR=${other_dir}")
endif()
if(expected_default_space STREQUAL "Cuda")
    file(TOUCH_NOCREATE "${consumer_copy}/kokkos.cpp")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=CUDA_ROOT
        "${CMAKE_COMMAND}" --build "${scratch}/consumer" ${config_args} --target kokkos_consumer
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(result STREQUAL "0" OR NOT "${output}\n${error}" MATCHES "CUDA_ROOT changed since configuration")
        message(FATAL_ERROR "CUDA consumer did not reject a changed build environment: ${output}\n${error}")
    endif()

    get_filename_component(cuda_prefix "${kokkos_dir}/../../.." REALPATH)
    set(fixture "${fixture_root}/cuda")
    set(fixture_config "${fixture}/lib/cmake/Kokkos")
    file(MAKE_DIRECTORY "${fixture_config}")
    file(COPY "${kokkos_dir}/" DESTINATION "${fixture_config}")
    foreach(dir IN ITEMS bin include)
        file(CREATE_LINK "${cuda_prefix}/${dir}" "${fixture}/${dir}" SYMBOLIC)
    endforeach()
    file(GLOB libraries "${cuda_prefix}/lib/*.a")
    foreach(library IN LISTS libraries)
        get_filename_component(name "${library}" NAME)
        file(CREATE_LINK "${library}" "${fixture}/lib/${name}" SYMBOLIC)
    endforeach()
    set(fixture_arg "-DKokkos_DIR=${fixture_config}")
    expect_source_and_consumer_rejection(cuda-missing-manifest "requires the locked Kokkos installation manifest"
        "${fixture_arg}")
    file(READ "${cuda_prefix}/nexora-provision.json" record)
    string(JSON damaged SET "${record}" wrapper_sha256 [=["incorrect"]=])
    file(WRITE "${fixture}/nexora-provision.json" "${damaged}")
    expect_source_and_consumer_rejection(cuda-wrapper-digest "wrapper digest differs"
        "${fixture_arg}")
    file(WRITE "${fixture}/nexora-provision.json" "${record}")
    file(READ "${kokkos_dir}/KokkosConfigCommon.cmake" common)
    foreach(setting IN ITEMS "Kokkos_CUDA_ARCHITECTURES 80 89" "Kokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE ON"
            "Kokkos_ENABLE_MULTIPLE_CMAKE_LANGUAGES ON")
        file(WRITE "${fixture_config}/KokkosConfigCommon.cmake" "${common}\nset(${setting})\n")
        string(REPLACE " " "-" case "${setting}")
        expect_source_and_consumer_rejection("${case}" "single-architecture Kokkos CXX/NVIDIA" "${fixture_arg}")
    endforeach()
    expect_source_and_consumer_rejection(cuda-override "remove CMAKE_CUDA_ARCHITECTURES"
        "-DKokkos_DIR=${kokkos_dir}" "-DCMAKE_CUDA_ARCHITECTURES=89")
    expect_source_and_consumer_rejection(cuda-host-compiler "bin/nvcc_wrapper as CMAKE_CXX_COMPILER"
        "-DKokkos_DIR=${kokkos_dir}" "-DCMAKE_CXX_COMPILER=$ENV{NVCC_WRAPPER_DEFAULT_COMPILER}")
    expect_source_and_consumer_rejection(cuda-arch-flag "fixed by the selected Kokkos package"
        "-DKokkos_DIR=${kokkos_dir}" "-DCMAKE_CXX_FLAGS=-arch=sm_80")
endif()
expect_incompatible_kokkos(unsupported-kokkos-devices "Unsupported Kokkos device set"
    "set(Kokkos_DEVICES HIP SERIAL)")
expect_incompatible_kokkos(wrong-kokkos-standard "requires Kokkos C++20/CXX"
    "set(Kokkos_CXX_STANDARD 23)")
expect_incompatible_kokkos(wrong-kokkos-compiler "requires the Kokkos compiler identity/version"
    "set(Kokkos_CXX_COMPILER_VERSION 0.0.1)")
