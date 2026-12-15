cmake_minimum_required(VERSION 3.22)
project(reduction_bench LANGUAGES CXX)

option(REDUCTION_ENABLE_CUDA "Build the CUDA benchmark" ON)

add_executable(reduction_bench main.cpp)
set_target_properties(reduction_bench PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO)

if(REDUCTION_ENABLE_CUDA)
    enable_language(CUDA)
    target_sources(reduction_bench PRIVATE reduction.cu)
    target_compile_definitions(reduction_bench PRIVATE REDUCTION_WITH_CUDA)
    set_target_properties(reduction_bench PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
        CUDA_EXTENSIONS NO)
endif()
