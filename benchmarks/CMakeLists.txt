add_executable(bench_gemm bench_gemm.cpp)
target_link_libraries(bench_gemm PRIVATE hrl::core)

set(BENCH_FOUNDATIONS_SOURCES bench_foundations.cpp)
if(HRL_ENABLE_CUDA)
  list(APPEND BENCH_FOUNDATIONS_SOURCES bench_foundations_cuda.cu)
endif()

add_executable(bench_foundations ${BENCH_FOUNDATIONS_SOURCES})
target_link_libraries(bench_foundations PRIVATE hrl::core)
