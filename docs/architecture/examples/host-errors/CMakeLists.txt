cmake_minimum_required(VERSION 3.25.2)
project(NexoraHostErrorsDemo LANGUAGES C CXX)

add_subdirectory("../../../.." nexora EXCLUDE_FROM_ALL)
add_executable(nexora_host_errors_demo main.cpp)
set_target_properties(nexora_host_errors_demo PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(nexora_host_errors_demo PRIVATE nexora_solver_errors)
