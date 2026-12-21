# The ROCm backend: _C_rocm with its hipcc-built kernel images embedded.

if(NOT KERNELKIT_HIPCC)
    message(FATAL_ERROR "kernelkit: KERNELKIT_ROCM is ON but hipcc was not found.")
endif()
# ROCm kernels are built for common archs + portable AMD GCN SPIR-V
set(KERNELKIT_ROCM_ARCHS "gfx90a;gfx942;gfx950;gfx1100;gfx1201" CACHE STRING
        "GPU architectures to build native ROCm kernel images for; the portable image covers the rest")
# One code object per GPU family, for the architectures that have no native image
set(KERNELKIT_ROCM_GENERIC_ARCHS "gfx10-3-generic;gfx11-generic;gfx12-generic" CACHE STRING
        "Generic family targets to build ROCm kernel images for, between the native and the portable image")
get_filename_component(_kernelkit_hipcc_real "${KERNELKIT_HIPCC}" REALPATH)
get_filename_component(_kernelkit_hipcc_bin "${_kernelkit_hipcc_real}" DIRECTORY)
get_filename_component(_kernelkit_hipcc_prefix "${_kernelkit_hipcc_bin}" DIRECTORY)
find_path(KERNELKIT_HIP_INCLUDE_DIR hip/hip_runtime_api.h HINTS "${_kernelkit_hipcc_prefix}" PATH_SUFFIXES include
        NO_DEFAULT_PATH)
if(NOT KERNELKIT_HIP_INCLUDE_DIR)
    message(FATAL_ERROR "kernelkit: KERNELKIT_ROCM is ON but hip/hip_runtime_api.h was not found next to ${KERNELKIT_HIPCC}!")
endif()
message(STATUS "kernelkit: building the ROCm backend (HIP headers in ${KERNELKIT_HIP_INCLUDE_DIR})")
set(KERNELKIT_HIPCC_ROOT "${_kernelkit_hipcc_prefix}")
execute_process(COMMAND "${KERNELKIT_HIPCC}" "--rocm-path=${KERNELKIT_HIPCC_ROOT}" --version
        OUTPUT_VARIABLE _kernelkit_hipcc_version OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
string(REGEX MATCH "[^\n]*clang version[^\n]*" _kernelkit_hipcc_version "${_kernelkit_hipcc_version}")

find_path(KERNELKIT_ROCM_DEVICE_LIBS ocml.bc HINTS "${KERNELKIT_HIPCC_ROOT}" NO_DEFAULT_PATH
        PATH_SUFFIXES amdgcn/bitcode lib/amdgcn/bitcode lib/llvm/amdgcn/bitcode)
set(KERNELKIT_HIPCC_FLAGS "--rocm-path=${KERNELKIT_HIPCC_ROOT}")
if(KERNELKIT_ROCM_DEVICE_LIBS)
    list(APPEND KERNELKIT_HIPCC_FLAGS "--rocm-device-lib-path=${KERNELKIT_ROCM_DEVICE_LIBS}")
endif()
set(_kernelkit_image_summary ${KERNELKIT_ROCM_ARCHS} ${KERNELKIT_ROCM_GENERIC_ARCHS} "AMD GCN SPIR-V")
list(JOIN _kernelkit_image_summary ", " _kernelkit_image_summary)
message(STATUS "kernelkit: ROCm kernel images built by ${KERNELKIT_HIPCC} (${_kernelkit_hipcc_version}) for ${_kernelkit_image_summary}")

add_library(_C_rocm SHARED
        csrc/gpu/bindings.cpp
        ${_kernelkit_gpu_sources}
        csrc/rocm/utils/backend.cpp
        csrc/rocm/utils/images.cpp
        csrc/rocm/utils/modules.cpp
        csrc/rocm/utils/runtime.cpp
)
target_include_directories(_C_rocm PRIVATE "${KERNELKIT_HIP_INCLUDE_DIR}")
kernelkit_compile_settings(_C_rocm)
target_link_libraries(_C_rocm PRIVATE "${KERNELKIT_TORCH_CPU_LIBRARY}" ${CMAKE_DL_LIBS})

# Per kernel file: one code object per architecture, one per GPU family and one portable image
set(_kernelkit_image_targets ${KERNELKIT_ROCM_ARCHS} ${KERNELKIT_ROCM_GENERIC_ARCHS} amdgcnspirv)
set(_kernelkit_image_dir "${CMAKE_CURRENT_BINARY_DIR}/rocm_images")
set(_kernelkit_image_includes "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc" "-I${CMAKE_CURRENT_SOURCE_DIR}/csrc/compat")
foreach(_dir IN LISTS TORCH_INCLUDE_DIRS)
    list(APPEND _kernelkit_image_includes "-I${_dir}")
endforeach()
set(_kernelkit_rocm_images)
set(_kernelkit_image_kernels)
foreach(_file IN LISTS KERNELKIT_KERNEL_FILES)
    string(REPLACE "/" "_" _kernels "${_file}")
    list(APPEND _kernelkit_image_kernels "${_kernels}")
    set(_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/gpu/${_file}_kernels.cu")
    foreach(_target IN LISTS _kernelkit_image_targets)
        set(_image "${_kernelkit_image_dir}/${_kernels}_${_target}.img")
        add_custom_command(
                OUTPUT "${_image}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${_kernelkit_image_dir}"
                COMMAND "${KERNELKIT_HIPCC}" ${KERNELKIT_HIPCC_FLAGS} -x hip -std=c++20 "--offload-arch=${_target}"
                        -DTORCH_STABLE_ONLY -DTORCH_TARGET_VERSION=${KERNELKIT_TORCH_TARGET_HEX}ULL
                        ${_kernelkit_image_includes} -M -MT "${_image}" -MF "${_image}.d" "${_source}"
                COMMAND "${KERNELKIT_HIPCC}" ${KERNELKIT_HIPCC_FLAGS} -x hip -O3 -std=c++20
                        "--offload-arch=${_target}" --offload-device-only -c
                        -DTORCH_STABLE_ONLY -DTORCH_TARGET_VERSION=${KERNELKIT_TORCH_TARGET_HEX}ULL
                        ${_kernelkit_image_includes} -o "${_image}" "${_source}"
                DEPFILE "${_image}.d"
                DEPENDS "${_source}"
                COMMENT "Building the ${_kernels} kernels for ${_target}"
                VERBATIM
        )
        list(APPEND _kernelkit_rocm_images "${_image}")
    endforeach()
endforeach()
add_custom_target(_kernelkit_rocm_images ALL DEPENDS ${_kernelkit_rocm_images})

# Pull every image into the library with .incbin, so it ships as one file
if(_kernelkit_rocm_images)
    enable_language(ASM)
    string(REPLACE ";" "," _kernelkit_image_target_list "${_kernelkit_image_targets}")
    string(REPLACE ";" "," _kernelkit_image_kernel_list "${_kernelkit_image_kernels}")
    target_sources(_C_rocm PRIVATE csrc/rocm/utils/kernel_images.S)
    set_source_files_properties(csrc/rocm/utils/kernel_images.S PROPERTIES
            COMPILE_DEFINITIONS
                "KERNELKIT_IMAGE_TARGETS=${_kernelkit_image_target_list};KERNELKIT_IMAGE_KERNELS=${_kernelkit_image_kernel_list}"
            INCLUDE_DIRECTORIES "${_kernelkit_image_dir}"
            # The images are read at assembly time, so a rebuilt image has to reassemble this file too.
            OBJECT_DEPENDS "${_kernelkit_rocm_images}")
    add_dependencies(_C_rocm _kernelkit_rocm_images)
endif()

set(_kernelkit_rocm_headers
        ${_kernelkit_gpu_headers}
        csrc/rocm/utils/device_runtime.hip.h
        csrc/rocm/utils/images.h
        csrc/rocm/utils/runtime.hip.h
        csrc/rocm/utils/shuffle.hip.h
)
set_source_files_properties(${_kernelkit_rocm_headers} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(_C_rocm PRIVATE ${_kernelkit_rocm_headers})

list(APPEND _kernelkit_targets _C_rocm)
