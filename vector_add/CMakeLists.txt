cmake_minimum_required(VERSION 3.30.4)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(vector_add LANGUAGES CXX CUDA)

include(FetchContent)
FetchContent_Declare(nvbench
  GIT_REPOSITORY https://github.com/NVIDIA/nvbench.git
  GIT_TAG 7ec2272b9199647f82f5021d74d545b2244678b9
)
FetchContent_MakeAvailable(nvbench)

file(GLOB kernels CONFIGURE_DEPENDS kernels/*.cu)
add_executable(vector_add ${kernels})
target_include_directories(vector_add PRIVATE harness)
target_link_libraries(vector_add PRIVATE nvbench::main)

add_custom_target(benchmarks
  COMMAND vector_add --csv results/benchmarks/vector_add.csv
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  USES_TERMINAL
)
