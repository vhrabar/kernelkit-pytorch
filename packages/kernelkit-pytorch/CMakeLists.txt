cmake_minimum_required(VERSION 3.27)

# The oldest macOS torch ships Aarch64 wheels for
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS version")

if(NOT DEFINED CMAKE_CUDA_COMPILER)
    if(DEFINED ENV{CUDA_HOME})
        set(CMAKE_CUDA_COMPILER "$ENV{CUDA_HOME}/bin/nvcc" CACHE FILEPATH "" FORCE)
    else()
        find_program(_NVCC nvcc)
        if(_NVCC)
            set(CMAKE_CUDA_COMPILER "${_NVCC}" CACHE FILEPATH "" FORCE)
        endif()
    endif()
endif()

# CXX is always enabled; CUDA only when the backend is requested.
project(kernelkit LANGUAGES CXX)

# host: 23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(Python_FIND_VIRTUALENV FIRST)

# Interpreter only. csrc/ includes no Python.h and defines no PyInit_, so the libraries are plain
# shared objects that torch.ops.load_library dlopens; nothing needs the CPython headers or ABI.
find_package(Python REQUIRED COMPONENTS Interpreter)

# The GPU backends, each on by default when its compiler is found; cmake/cuda.cmake and cmake/rocm.cmake build them
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    set(_kernelkit_cuda_default ON)
else()
    set(_kernelkit_cuda_default OFF)
endif()
option(KERNELKIT_CUDA "Build the CUDA backend (requires nvcc)" ${_kernelkit_cuda_default})

set(KERNELKIT_ROCM_ROOT "" CACHE PATH "ROCm install path; else ROCM_PATH, HIP_PATH or /opt/rocm")
# The compiler decides release: its install root also supplies the headers and device libraries.
if(KERNELKIT_ROCM_ROOT)
    find_program(KERNELKIT_HIPCC hipcc HINTS "${KERNELKIT_ROCM_ROOT}/bin" NO_DEFAULT_PATH)
else()
    find_program(KERNELKIT_HIPCC hipcc HINTS ENV ROCM_PATH ENV HIP_PATH PATHS /opt/rocm PATH_SUFFIXES bin)
endif()
if(KERNELKIT_HIPCC AND UNIX)
    set(_kernelkit_rocm_default ON)
else()
    set(_kernelkit_rocm_default OFF)
endif()
option(KERNELKIT_ROCM "Build the ROCm backend (requires hipcc)" ${_kernelkit_rocm_default})

execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent.as_posix())"
        OUTPUT_VARIABLE TORCH_INSTALL_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(TORCH_LIB_DIR "${TORCH_INSTALL_PREFIX}/lib")
if(NOT EXISTS "${TORCH_LIB_DIR}")
    message(FATAL_ERROR "Could not locate torch lib dir at: ${TORCH_LIB_DIR}")
endif()

set(TORCH_INCLUDE_DIRS "${TORCH_INSTALL_PREFIX}/include")
find_library(KERNELKIT_TORCH_CPU_LIBRARY torch_cpu PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.__version__.split('+')[0])"
        OUTPUT_VARIABLE KERNELKIT_TORCH_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

# The extension uses only the torch stable ABI, so it loads on this torch release and every later one
set(KERNELKIT_TORCH_TARGET "2.13" CACHE STRING "Minimum torch version to target, major.minor")

# TORCH_TARGET_VERSION is (major << 56) | (minor << 48);
string(REPLACE "." ";" _kernelkit_target_parts "${KERNELKIT_TORCH_TARGET}")
list(LENGTH _kernelkit_target_parts _kernelkit_target_len)
if(_kernelkit_target_len LESS 2)
    message(FATAL_ERROR "KERNELKIT_TORCH_TARGET must be major.minor, got '${KERNELKIT_TORCH_TARGET}'")
endif()
list(GET _kernelkit_target_parts 0 _kernelkit_target_major)
list(GET _kernelkit_target_parts 1 _kernelkit_target_minor)
math(EXPR KERNELKIT_TORCH_TARGET_HEX
        "(${_kernelkit_target_major} << 56) | (${_kernelkit_target_minor} << 48)" OUTPUT_FORMAT HEXADECIMAL)
message(STATUS "kernelkit: stable ABI only, targeting torch ${KERNELKIT_TORCH_TARGET} "
        "(TORCH_TARGET_VERSION=${KERNELKIT_TORCH_TARGET_HEX}ULL)")

# What every compiled target shares; called right after a target is made, so these include directories come after
# the target's own.
function(kernelkit_compile_settings target)
    # The nvcc flags torch's CMake config used to add to CMAKE_CUDA_FLAGS; the torch headers need relaxed constexpr.
    target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:SHELL:-Xcudafe --diag_suppress=cc_clobber_ignored,--diag_suppress=field_without_dll_interface,--diag_suppress=base_class_has_different_dll_interface,--diag_suppress=dll_interface_conflict_none_assumed,--diag_suppress=dll_interface_conflict_dllexport_assumed,--diag_suppress=bad_friend_decl>"
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-extended-lambda>
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--threads=${KERNELKIT_CUDA_NVCC_THREADS}>
            $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CONFIG:Debug>>:-lineinfo>
            $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CONFIG:Debug>,$<BOOL:${CUDA_SANITIZE}>>:-G>
    )

    target_compile_definitions(${target} PRIVATE
            TORCH_STABLE_ONLY
            TORCH_TARGET_VERSION=${KERNELKIT_TORCH_TARGET_HEX}ULL
    )

    if(MSVC)
        target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        )
    endif()

    target_include_directories(${target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc/compat
            ${TORCH_INCLUDE_DIRS}
    )
endfunction()

# The kernels.

# C++ sources of the CPU kernels, compiled into _C.
set(_kernelkit_cpu_sources
        csrc/cpu/distance/pairwise_l1.cpp
)

# C++ host sources of the GPU operators, compiled into _C_cuda and _C_rocm: they pick a kernel and launch it.
set(_kernelkit_gpu_sources
        csrc/gpu/distance/pairwise_l1.cpp
)

# Device kernel files, as paths under csrc/gpu without the _kernels.cu suffix: "foo/forward" is
# csrc/gpu/foo/forward_kernels.cu. Keep in step with csrc/gpu/kernel_files.h.
set(KERNELKIT_KERNEL_FILES
        distance/pairwise_l1
)

# _C holds the op schemas and the CPU kernels and links only torch_cpu/c10, so it loads on CPU-only torch.
# _C_cuda and _C_rocm hold the GPU kernels and are loaded on top of it only when torch has that backend.
add_library(_C SHARED
        torch-ext/torch_binding.cpp
        ${_kernelkit_cpu_sources}
)
kernelkit_compile_settings(_C)
target_link_libraries(_C PRIVATE "${KERNELKIT_TORCH_CPU_LIBRARY}")
set(_kernelkit_targets _C)

# Headers are listed only so IDEs index them; they are not compiled on their own.
set(_kernelkit_headers
        include/kernelkit/ops.h
        include/kernelkit/cuda/l1_tile.cuh
        csrc/distance_checks.h
        csrc/ops.h
        torch-ext/torch_binding.h
        csrc/compat/acc_type.h
        csrc/compat/check.h
        csrc/compat/grain_size.h
        csrc/compat/registration.h
)
set_source_files_properties(${_kernelkit_headers} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(_C PRIVATE ${_kernelkit_headers})

# The headers both GPU backends build; each backend adds its own runtime layer
set(_kernelkit_gpu_headers
        csrc/compat/atomic.cuh
        csrc/gpu/distance/entry_points.h
        csrc/gpu/entry_points.h
        csrc/gpu/kernel_files.h
        csrc/gpu/utils/backend.h
        csrc/gpu/utils/declarations.h
        csrc/gpu/utils/device_runtime.h
        csrc/gpu/utils/launch.h
        csrc/gpu/utils/shuffle.cuh
        csrc/gpu/utils/smem.h
)

if(KERNELKIT_CUDA)
    include(cmake/cuda.cmake)
else()
    message(STATUS "kernelkit: building C++ only (no CUDA backend)")
endif()
if(KERNELKIT_ROCM)
    include(cmake/rocm.cmake)
endif()

if(KERNELKIT_CUDA)
    set(KERNELKIT_WITH_CUDA_PY True)
else()
    set(KERNELKIT_WITH_CUDA_PY False)
endif()
if(KERNELKIT_ROCM)
    set(KERNELKIT_WITH_ROCM_PY True)
else()
    set(KERNELKIT_WITH_ROCM_PY False)
endif()
configure_file(cmake/_build_info.py.in "${CMAKE_CURRENT_BINARY_DIR}/_build_info.py" @ONLY)

foreach(_target IN LISTS _kernelkit_targets)
    set_target_properties(${_target} PROPERTIES PREFIX "")

    if(APPLE)
        set_target_properties(${_target} PROPERTIES
                SUFFIX        ".so"
                BUILD_RPATH   "${TORCH_LIB_DIR}"
                INSTALL_RPATH "@loader_path/../torch/lib"
        )
    elseif(NOT WIN32)
        set_target_properties(${_target} PROPERTIES
                BUILD_RPATH   "${TORCH_LIB_DIR}"
                INSTALL_RPATH "$ORIGIN/../torch/lib"
        )
    endif()
endforeach()

# On Windows the .dll is a RUNTIME artifact, which would otherwise land in bin/ outside the package.
install(TARGETS ${_kernelkit_targets} LIBRARY DESTINATION kernelkit RUNTIME DESTINATION kernelkit)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_build_info.py" DESTINATION kernelkit)
# The public C++ headers; kernelkit.get_include() returns this directory
install(DIRECTORY include/ DESTINATION kernelkit/include FILES_MATCHING PATTERN "*.h" PATTERN "*.cuh")
