# Pure CUDA EfficientSAM engine. Builds for the RTX 3050 class (sm_86) and Jetson Orin (sm_87) by default:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 3
# -DSAM_CUBLAS_ABLATION=ON adds the cuBLAS GEMM path used only for the own-GEMM-vs-cuBLAS measurement.
cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 87)
endif()
project(sam_pure_cuda LANGUAGES CXX CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
option(SAM_CUBLAS_ABLATION "compile the cuBLAS GEMM path (ablation only)" OFF)
find_package(CUDAToolkit REQUIRED)

add_library(samcuda SHARED src/engine.cu)
target_compile_options(samcuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
target_link_libraries(samcuda PRIVATE CUDA::cudart_static)
set_target_properties(samcuda PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON)
if(SAM_CUBLAS_ABLATION)
  target_compile_definitions(samcuda PRIVATE SAM_CUBLAS_ABLATION)
  target_link_libraries(samcuda PRIVATE CUDA::cublas)
endif()

add_executable(sam_bench src/sam_bench.cpp)
target_link_libraries(sam_bench PRIVATE samcuda CUDA::cudart_static)
