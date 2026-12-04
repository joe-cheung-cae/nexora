if(NOT CMAKE_CROSSCOMPILING)
    set(expected_default_space Serial)
    set(install_test_timeout 120)
    if("OPENMP" IN_LIST nexora_kokkos_devices)
        set(expected_default_space OpenMP)
    elseif("CUDA" IN_LIST nexora_kokkos_devices)
        set(expected_default_space Cuda)
        # Each CUDA toolchain rejection configures a fresh source and consumer build.
        set(install_test_timeout 300)
    endif()
    add_test(NAME nexora_cli_case_suite COMMAND "${CMAKE_COMMAND}"
        "-Dcli=$<TARGET_FILE:nexora>"
        "-Doracle=$<TARGET_FILE:nexora_reference_cli_oracle>"
        "-Dfixture_dir=${PROJECT_SOURCE_DIR}/cases/reference"
        "-Dscratch=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/cli-suite"
        "-Dexpected_default_space=${expected_default_space}"
        "-Dexpected_precision=$<IF:$<BOOL:${NEXORA_ENABLE_DOUBLE_PRECISION}>,double,float>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/RunCliSuite.cmake")
    set_tests_properties(nexora_cli_case_suite PROPERTIES LABELS "cli;reference" TIMEOUT 60)

    add_test(NAME nexora_embedded_reference_profile COMMAND "${CMAKE_COMMAND}"
        "-Dproject_source=${PROJECT_SOURCE_DIR}"
        "-Dscratch=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/embedded-reference"
        "-Dconfig=$<CONFIG>"
        "-Dgenerator=${CMAKE_GENERATOR}"
        "-Dgenerator_platform=${CMAKE_GENERATOR_PLATFORM}"
        "-Dgenerator_toolset=${CMAKE_GENERATOR_TOOLSET}"
        "-Dmake_program=${CMAKE_MAKE_PROGRAM}"
        "-Dc_compiler=${CMAKE_C_COMPILER}"
        "-Dcxx_compiler=${CMAKE_CXX_COMPILER}"
        "-Dkokkos_dir=${Kokkos_DIR}"
        "-Ddouble_precision=${NEXORA_ENABLE_DOUBLE_PRECISION}"
        "-Dexecutable_suffix=${CMAKE_EXECUTABLE_SUFFIX}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/VerifyEmbeddedReference.cmake")
    set_tests_properties(nexora_embedded_reference_profile PROPERTIES LABELS "cli;reference" TIMEOUT 120)

    add_test(NAME nexora_install_consumer COMMAND "${CMAKE_COMMAND}"
        "-Dproject_source=${PROJECT_SOURCE_DIR}"
        "-Dproject_build=${PROJECT_BINARY_DIR}"
        "-Dconsumer_source=${CMAKE_CURRENT_SOURCE_DIR}/consumer"
        "-Dview_probe=${CMAKE_CURRENT_SOURCE_DIR}/../kokkos/view_probe.hpp"
        "-Dscratch=${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>"
        "-Dconfig=$<CONFIG>"
        "-Dgenerator=${CMAKE_GENERATOR}"
        "-Dgenerator_platform=${CMAKE_GENERATOR_PLATFORM}"
        "-Dgenerator_toolset=${CMAKE_GENERATOR_TOOLSET}"
        "-Dmake_program=${CMAKE_MAKE_PROGRAM}"
        "-Dc_compiler=${CMAKE_C_COMPILER}"
        "-Dcxx_compiler=${CMAKE_CXX_COMPILER}"
        "-Dcxx_flags=${CMAKE_CXX_FLAGS}"
        "-Dosx_architectures=${CMAKE_OSX_ARCHITECTURES}"
        "-Dosx_deployment_target=${CMAKE_OSX_DEPLOYMENT_TARGET}"
        "-Dosx_sysroot=${CMAKE_OSX_SYSROOT}"
        "-Dkokkos_dir=${Kokkos_DIR}"
        "-Dexpected_double_precision=${NEXORA_REAL_IS_DOUBLE}"
        "-Dpackage_dir=${CMAKE_INSTALL_LIBDIR}/cmake/Nexora"
        "-Dcli_oracle=$<TARGET_FILE:nexora_reference_cli_oracle>"
        "-Dfixture_dir=${PROJECT_SOURCE_DIR}/cases/reference"
        "-Dcli_suite=${CMAKE_CURRENT_SOURCE_DIR}/RunCliSuite.cmake"
        "-Dcli_executable_name=nexora${CMAKE_EXECUTABLE_SUFFIX}"
        "-Dcli_executable_suffix=${CMAKE_EXECUTABLE_SUFFIX}"
        "-Dcli_install_bindir=${CMAKE_INSTALL_BINDIR}"
        "-Dexpected_default_space=${expected_default_space}"
        "-Dexpected_precision=$<IF:$<BOOL:${NEXORA_ENABLE_DOUBLE_PRECISION}>,double,float>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/VerifyInstall.cmake")
    set_tests_properties(nexora_install_consumer PROPERTIES LABELS package TIMEOUT "${install_test_timeout}")
endif()
