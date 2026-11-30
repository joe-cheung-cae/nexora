# Shared by the build tree and installed package. This is deliberately a Serial-only
# acceptance profile, not a backend selector or the complete Phase 1 build matrix.
function(nexora_map_msvc_relwithdebinfo)
    if(NOT MSVC)
        return()
    endif()
    # RelWithDebInfo, Release and unconfigured builds use the default release CRT.
    if(NOT DEFINED CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO)
        # NOCONFIG selects IMPORTED_LOCATION_NOCONFIG. The trailing empty entry selects IMPORTED_LOCATION.
        set(CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO "RelWithDebInfo;Release;NOCONFIG;")
    endif()
    foreach(target IN LISTS ARGN)
        if(NOT TARGET "${target}")
            continue()
        endif()
        get_property(imported TARGET "${target}" PROPERTY IMPORTED)
        get_property(mapped TARGET "${target}" PROPERTY MAP_IMPORTED_CONFIG_RELWITHDEBINFO SET)
        # Preserve a consumer's explicit per-target mapping, including an empty one.
        if(imported AND NOT mapped)
            set_property(TARGET "${target}" PROPERTY MAP_IMPORTED_CONFIG_RELWITHDEBINFO
                "${CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO}")
        endif()
    endforeach()
endfunction()

function(nexora_validate_kokkos)
    set(devices "${Kokkos_DEVICES}")
    list(TRANSFORM devices TOUPPER)
    list(REMOVE_DUPLICATES devices)
    if(NOT devices STREQUAL "SERIAL")
        message(FATAL_ERROR "Nexora's CPU slice requires a Serial-only Kokkos package; found '${Kokkos_DEVICES}'. Provision/select Kokkos 5.2.2 with only Kokkos_ENABLE_SERIAL=ON.")
    endif()
    if(NOT Kokkos_CXX_STANDARD STREQUAL "20" OR NOT Kokkos_COMPILE_LANGUAGE STREQUAL "CXX")
        message(FATAL_ERROR "Nexora requires Kokkos C++20/CXX; rebuild the local dependency with that language profile.")
    endif()
    if(DEFINED CMAKE_CXX_STANDARD AND NOT CMAKE_CXX_STANDARD STREQUAL "20")
        message(FATAL_ERROR "Nexora requires C++20 in downstream consumers.")
    endif()
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "Nexora's CPU slice requires a 64-bit target.")
    endif()
    # This first profile conservatively requires the same compiler release. It
    # does not infer ABI compatibility across compiler families or versions.
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL Kokkos_CXX_COMPILER_ID
       OR NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL Kokkos_CXX_COMPILER_VERSION)
        message(FATAL_ERROR "Nexora requires the Kokkos compiler identity/version: ${Kokkos_CXX_COMPILER_ID} ${Kokkos_CXX_COMPILER_VERSION}; consumer is ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}.")
    endif()
    if(NOT TARGET Kokkos::kokkos)
        message(FATAL_ERROR "The selected Kokkos package does not export Kokkos::kokkos.")
    endif()
    # The component targets carry the library paths behind the Kokkos interface target.
    get_property(components TARGET Kokkos::kokkos PROPERTY INTERFACE_LINK_LIBRARIES)
    nexora_map_msvc_relwithdebinfo(Kokkos::kokkos ${components})
endfunction()
