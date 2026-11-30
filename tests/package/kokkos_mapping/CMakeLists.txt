cmake_minimum_required(VERSION 3.25.2)
project(NexoraKokkosMapping LANGUAGES CXX)

find_package(Kokkos 5.2.2 EXACT CONFIG REQUIRED)
include("${Nexora_DIR}/NexoraTargets.cmake")
set(explicit_targets Kokkos::kokkoscontainers nexora::simulation)
set(selected "")
set(expected "")
string(TOLOWER "${mapping_config}" fallback)
foreach(target IN ITEMS Kokkos::kokkoscore Kokkos::kokkoscontainers
        nexora::data nexora::simulation)
    # Empty properties can still select a configuration on older CMake versions.
    foreach(kind IN ITEMS LOCATION IMPLIB)
        foreach(suffix IN ITEMS "" _DEBUG _RELEASE _RELWITHDEBINFO _NOCONFIG)
            set_property(TARGET "${target}" PROPERTY "IMPORTED_${kind}${suffix}")
        endforeach()
    endforeach()
    set_target_properties("${target}" PROPERTIES
        IMPORTED_CONFIGURATIONS "DEBUG;${mapping_config}"
        IMPORTED_LOCATION_DEBUG "${CMAKE_BINARY_DIR}/debug"
        "IMPORTED_LOCATION_${mapping_config}" "${CMAKE_BINARY_DIR}/${fallback}")
    set(expected_file "${CMAKE_BINARY_DIR}/${expected_location}")
    if(target IN_LIST explicit_targets)
        set_property(TARGET "${target}" PROPERTY MAP_IMPORTED_CONFIG_RELWITHDEBINFO Debug)
        set(expected_file "${CMAKE_BINARY_DIR}/debug")
    endif()
    set(expected_linker_file "${expected_file}")
    get_property(type TARGET "${target}" PROPERTY TYPE)
    if(WIN32 AND type STREQUAL "SHARED_LIBRARY")
        set_target_properties("${target}" PROPERTIES
            IMPORTED_IMPLIB_DEBUG "${CMAKE_BINARY_DIR}/debug.lib"
            "IMPORTED_IMPLIB_${mapping_config}" "${CMAKE_BINARY_DIR}/${fallback}.lib")
        string(APPEND expected_linker_file ".lib")
    endif()
    string(APPEND selected "$<TARGET_FILE:${target}>\n$<TARGET_LINKER_FILE:${target}>\n")
    string(APPEND expected "${expected_file}\n${expected_linker_file}\n")
endforeach()
if(explicit_variable_mapping)
    set(CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO Debug)
endif()

# Exercise MSVC mapping on every host after detecting the real compiler for package checks.
set(MSVC TRUE)
find_package(Nexora CONFIG REQUIRED)
if((explicit_variable_mapping AND NOT CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO STREQUAL "Debug") OR
   (NOT explicit_variable_mapping AND DEFINED CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO))
    message(FATAL_ERROR "Nexora changed the consumer's imported configuration mapping")
endif()
file(WRITE "${CMAKE_BINARY_DIR}/expected.txt" "${expected}")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/selected-$<CONFIG>.txt"
    CONTENT "${selected}")
