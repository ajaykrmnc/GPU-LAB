cmake_minimum_required(VERSION 3.22)
project(options_risk LANGUAGES CXX)

option(RISK_ENABLE_CUDA "Build the CUDA engine" ON)
add_executable(options_risk main.cpp)
set_target_properties(options_risk PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES)

if(RISK_ENABLE_CUDA)
    enable_language(CUDA)
    target_sources(options_risk PRIVATE engine.cu)
    target_compile_definitions(options_risk PRIVATE RISK_WITH_CUDA)
    set_target_properties(options_risk PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
endif()
