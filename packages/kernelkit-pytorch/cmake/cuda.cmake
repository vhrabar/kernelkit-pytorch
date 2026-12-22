# The CUDA backend: _C_cuda with its kernels embedded as fatbins.

if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
    set(_kernelkit_cuda_archs 89-real 100-real 120-real 120-virtual)
else()
    set(_kernelkit_cuda_archs 75-real 80-real 86-real 89-real 90-real 100-real 120-real 120-virtual)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES ${_kernelkit_cuda_archs})
endif()

enable_language(CUDA)
# device: 20
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)
set(KERNELKIT_CUDA_NVCC_THREADS 1 CACHE STRING "nvcc --threads (per-.cu arch parallelism)")
# -lineinfo on Debug; full device debug (-G) only when explicitly sanitizing.
option(CUDA_SANITIZE "Build device code with -G for compute-sanitizer" OFF)
message(STATUS "kernelkit: building with CUDA backend (arch ${CMAKE_CUDA_ARCHITECTURES})")

find_package(CUDAToolkit REQUIRED)
find_program(KERNELKIT_BIN2C bin2c HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
set(_kernelkit_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")

set(_kernelkit_fatbin_headers)
set(_kernelkit_fatbin_includes)
foreach(_file IN LISTS KERNELKIT_KERNEL_FILES)
    string(REPLACE "/" "_" _kernels "${_file}")
    set(_fatbin_target _kernelkit_${_kernels}_fatbin)
    add_library(${_fatbin_target} OBJECT csrc/gpu/${_file}_kernels.cu)
    set_target_properties(${_fatbin_target} PROPERTIES CUDA_FATBIN_COMPILATION ON)
    if(WIN32)
        target_compile_definitions(${_fatbin_target} PRIVATE C10_USING_CUSTOM_GENERATED_MACROS)
    endif()
    kernelkit_compile_settings(${_fatbin_target})
    target_compile_definitions(${_fatbin_target} PRIVATE KERNELKIT_CUDA_BACKEND)

    set(_header "${_kernelkit_generated_dir}/${_kernels}_fatbin.h")
    add_custom_command(
            OUTPUT "${_header}"
            COMMAND "${CMAKE_COMMAND}"
                    -DBIN2C=${KERNELKIT_BIN2C}
                    -DINPUT=$<TARGET_OBJECTS:${_fatbin_target}>
                    -DOUTPUT=${_header}
                    -DNAME=kernelkit_${_kernels}_fatbin
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_fatbin.cmake"
            DEPENDS ${_fatbin_target} $<TARGET_OBJECTS:${_fatbin_target}>
                    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_fatbin.cmake"
            COMMENT "Embedding the ${_kernels} kernels fatbin"
            VERBATIM
    )
    list(APPEND _kernelkit_fatbin_headers "${_header}")
    string(APPEND _kernelkit_fatbin_includes "#include <${_kernels}_fatbin.h>\n")
endforeach()
# One header for csrc/cuda/utils/images.cpp to include, whatever the kernel files are
file(CONFIGURE OUTPUT "${_kernelkit_generated_dir}/kernel_fatbins.h" CONTENT "${_kernelkit_fatbin_includes}" @ONLY)

add_library(_C_cuda SHARED
        csrc/gpu/bindings.cpp
        ${_kernelkit_gpu_sources}
        csrc/cuda/utils/backend.cpp
        csrc/cuda/utils/driver.cpp
        csrc/cuda/utils/images.cpp
        ${_kernelkit_fatbin_headers}
)
target_include_directories(_C_cuda PRIVATE "${_kernelkit_generated_dir}")
kernelkit_compile_settings(_C_cuda)
target_compile_definitions(_C_cuda PRIVATE KERNELKIT_CUDA_BACKEND)
target_include_directories(_C_cuda PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(_C_cuda PRIVATE "${KERNELKIT_TORCH_CPU_LIBRARY}" ${CMAKE_DL_LIBS})

set(_kernelkit_cuda_headers
        ${_kernelkit_gpu_headers}
        csrc/cuda/utils/device_runtime.h
        csrc/cuda/utils/driver.h
        csrc/cuda/utils/shuffle.cuh
)
set_source_files_properties(${_kernelkit_cuda_headers} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(_C_cuda PRIVATE ${_kernelkit_cuda_headers})

list(APPEND _kernelkit_targets _C_cuda)
