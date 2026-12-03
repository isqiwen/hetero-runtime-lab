cmake_minimum_required(VERSION 3.24)
project(hetero_runtime_lab
  VERSION 0.1.0
  DESCRIPTION "Heterogeneous AI Runtime, Virtual NPU Co-Debug & Compiler Toolchain Lab"
  LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(HRL_ENABLE_CUDA "Enable NVIDIA CUDA backend" OFF)
option(HRL_ENABLE_OPENMP "Enable OpenMP for CPU backend" ON)
option(HRL_ENABLE_ASAN "Enable AddressSanitizer and UBSan" OFF)
option(HRL_BUILD_TESTS "Build unit and integration tests" ON)
option(HRL_BUILD_BENCHMARKS "Build performance benchmarks" ON)

# ---- Compiler flags ----
add_library(hrl_project_options INTERFACE)
target_compile_features(hrl_project_options INTERFACE cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(hrl_project_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wconversion -Wno-sign-conversion>
  )
endif()

if(HRL_ENABLE_ASAN)
  target_compile_options(hrl_project_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined -fno-omit-frame-pointer>
  )
  target_link_options(hrl_project_options INTERFACE -fsanitize=address,undefined)
endif()

if(HRL_ENABLE_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(hrl_project_options INTERFACE OpenMP::OpenMP_CXX)
    target_compile_definitions(hrl_project_options INTERFACE HRL_HAS_OPENMP=1)
  endif()
endif()

if(HRL_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_COMPILER OR CMAKE_CUDA_COMPILER STREQUAL "")
    find_program(HRL_NVCC_EXECUTABLE NAMES nvcc HINTS /usr/local/cuda/bin ENV CUDA_PATH PATH_SUFFIXES bin)
    if(HRL_NVCC_EXECUTABLE)
      set(CMAKE_CUDA_COMPILER "${HRL_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA compiler")
    endif()
  endif()
  if(CMAKE_CUDA_COMPILER)
    if(CMAKE_CUDA_COMPILER MATCHES "nvcc" AND NOT DEFINED CMAKE_CUDA_HOST_COMPILER
       AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
       AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "14.0")
      find_program(HRL_CUDA_COMPAT_HOST_CXX NAMES g++-13 g++-12)
      if(HRL_CUDA_COMPAT_HOST_CXX)
        set(CMAKE_CUDA_HOST_COMPILER "${HRL_CUDA_COMPAT_HOST_CXX}" CACHE FILEPATH
            "Compatible host C++ compiler for NVCC" FORCE)
        set(ENV{CUDAHOSTCXX} "${HRL_CUDA_COMPAT_HOST_CXX}")
        set(ENV{NVCC_CCBIN} "${HRL_CUDA_COMPAT_HOST_CXX}")
        message(STATUS "[HRL] Using ${CMAKE_CUDA_HOST_COMPILER} as CUDA host compiler")
      endif()
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(hrl_project_options INTERFACE HRL_HAS_CUDA=1)
    message(STATUS "[HRL] CUDA backend enabled (compiler=${CMAKE_CUDA_COMPILER}, arch=${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(WARNING "[HRL] HRL_ENABLE_CUDA=ON requested, but no CUDA compiler was found. Disabling CUDA.")
    set(HRL_ENABLE_CUDA OFF)
  endif()
endif()

# ---- Core Library ----
set(HRL_CORE_SOURCES
  src/core/types.cpp
  src/core/tensor.cpp
  src/hal/device.cpp
  src/backends/cpu/cpu_device.cpp
  src/backends/sim_npu/sim_npu_device.cpp
  src/profiler/tracer.cpp
  src/debug/verifier.cpp
)

if(HRL_ENABLE_CUDA)
  list(APPEND HRL_CORE_SOURCES src/backends/cuda/cuda_device.cu)
endif()

add_library(hrl_core STATIC ${HRL_CORE_SOURCES})
add_library(hrl::core ALIAS hrl_core)

target_include_directories(hrl_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(hrl_core PUBLIC hrl_project_options)

if(HRL_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(hrl_core PUBLIC CUDA::cudart)
endif()

# ---- CLI & Workloads ----
add_executable(hrl_cli workloads/cli/main.cpp)
target_link_libraries(hrl_cli PRIVATE hrl::core)

# ---- Tests ----
if(HRL_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# ---- Benchmarks ----
if(HRL_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
