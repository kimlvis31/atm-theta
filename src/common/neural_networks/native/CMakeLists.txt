cmake_minimum_required(VERSION 3.18)
project(theta_inference_worker LANGUAGES CXX)

# Windows, including CUDA-enabled torch wheels without a CUDA SDK:
# cmake -S src/common/neural_networks/native -B <build-dir> -DTHETA_TORCH_ROOT=<python-site-packages>/torch
# cmake --build <build-dir> --config Release
# Linux: specify THETA_TORCH_ROOT or Torch_DIR; OpenSSL development headers are required.
# Keep torch's DLL directory on PATH when launching the resulting Windows worker.
set(THETA_TORCH_ROOT "" CACHE PATH "Installed torch package or LibTorch root containing include and lib")
option(THETA_CUDA_MEMORY_STATS "Compile CUDA allocator statistics (requires the CUDA SDK)" OFF)

add_executable(theta_inference_worker worker.cpp)
target_compile_features(theta_inference_worker PRIVATE cxx_std_17)
set_target_properties(theta_inference_worker PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    # TorchConfig from CUDA wheels normally requires the CUDA SDK even though
    # this ATen-only executable does not compile any CUDA source or include it.
    if(NOT EXISTS "${THETA_TORCH_ROOT}/include/ATen/ATen.h")
        message(FATAL_ERROR "Set THETA_TORCH_ROOT to an installed torch or LibTorch directory")
    endif()
    target_include_directories(theta_inference_worker PRIVATE
        "${THETA_TORCH_ROOT}/include"
        "${THETA_TORCH_ROOT}/include/torch/csrc/api/include")
    foreach(torch_component torch torch_cpu c10)
        if(NOT EXISTS "${THETA_TORCH_ROOT}/lib/${torch_component}.lib")
            message(FATAL_ERROR "Missing ${torch_component}.lib under THETA_TORCH_ROOT/lib")
        endif()
        target_link_libraries(theta_inference_worker PRIVATE "${THETA_TORCH_ROOT}/lib/${torch_component}.lib")
    endforeach()
    if(EXISTS "${THETA_TORCH_ROOT}/lib/torch_cuda.lib")
        target_link_libraries(theta_inference_worker PRIVATE
            "${THETA_TORCH_ROOT}/lib/torch_cuda.lib"
            "${THETA_TORCH_ROOT}/lib/c10_cuda.lib")
        # Keep CUDA registration loaded even though inference uses the CPU-facing ATen API.
        target_link_options(theta_inference_worker PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
    elseif(THETA_CUDA_MEMORY_STATS)
        message(FATAL_ERROR "CUDA memory statistics require a CUDA-enabled torch installation")
    endif()
    target_link_libraries(theta_inference_worker PRIVATE bcrypt)
    target_compile_options(theta_inference_worker PRIVATE /O2 /EHsc /bigobj /utf-8)
    target_compile_definitions(theta_inference_worker PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    # Prebuilt Python wheels and release LibTorch use the release DLL CRT.
    set_target_properties(theta_inference_worker PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
else()
    if(THETA_TORCH_ROOT)
        list(PREPEND CMAKE_PREFIX_PATH "${THETA_TORCH_ROOT}")
    endif()
    find_package(Torch REQUIRED)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    find_package(Threads REQUIRED)
    target_link_libraries(theta_inference_worker PRIVATE "${TORCH_LIBRARIES}" OpenSSL::Crypto Threads::Threads)
    separate_arguments(THETA_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(theta_inference_worker PRIVATE ${THETA_TORCH_CXX_FLAGS})
endif()

if(THETA_CUDA_MEMORY_STATS)
    find_package(CUDAToolkit REQUIRED)
    target_include_directories(theta_inference_worker PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(theta_inference_worker PRIVATE THETA_CUDA_MEMORY_STATS)
    target_link_libraries(theta_inference_worker PRIVATE CUDA::cudart)
endif()
