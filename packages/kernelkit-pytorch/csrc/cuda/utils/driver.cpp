// SPDX-License-Identifier: BSD-3-Clause
// Portions derived from PyTorch (c10/cuda/driver_api.cpp)
// Copyright (c) PyTorch contributors
// see THIRD_PARTY_NOTICES for full copyright and license text.

#include <cuda/utils/driver.h>

#include <compat/check.h>

#include <mutex>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define KERNELKIT_DRIVER_STR_(x) #x
/// Stringizes @p x after expanding it, so a cuda.h alias yields the symbol it maps to.
#define KERNELKIT_DRIVER_STR(x) KERNELKIT_DRIVER_STR_(x)

namespace kernelkit {

namespace {

#if defined(_WIN32)
constexpr const char* kDriverLibrary = "nvcuda.dll";

void* open_driver(std::string& error) {
    HMODULE module = LoadLibraryExA(kDriverLibrary, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (module == nullptr) {
        error = "error " + std::to_string(GetLastError());
    }
    return reinterpret_cast<void*>(module);
}

void* find_symbol(void* library, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
}
#else
constexpr const char* kDriverLibrary = "libcuda.so.1";

void* open_driver(std::string& error) {
    // torch has already loaded the driver through its CUDA runtime, so this returns that same instance.
    void* library = dlopen(kDriverLibrary, RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
        const char* message = dlerror();
        error = message != nullptr ? message : "unknown error";
    }
    return library;
}

void* find_symbol(void* library, const char* name) {
    return dlsym(library, name);
}
#endif

/// Opens the driver and resolves every function in KERNELKIT_DRIVER_FUNCTIONS; throws on any failure.
Driver load_driver() {
    std::string error;
    void* library = open_driver(error);
    KERNELKIT_CHECK(library != nullptr, "kernelkit: could not load the CUDA driver (", kDriverLibrary, "): ", error,
                    ". Is an NVIDIA driver installed?");

    Driver loaded;
#define KERNELKIT_RESOLVE(name)                                                                                        \
    loaded.name = reinterpret_cast<decltype(loaded.name)>(find_symbol(library, KERNELKIT_DRIVER_STR(name)));           \
    KERNELKIT_CHECK(loaded.name != nullptr, "kernelkit: the CUDA driver has no ", KERNELKIT_DRIVER_STR(name),          \
                    "; the driver is too old (kernelkit needs one supporting CUDA ", kMinDriverVersion / 1000, ".",    \
                    (kMinDriverVersion % 1000) / 10, " or newer)");
    KERNELKIT_DRIVER_FUNCTIONS(KERNELKIT_RESOLVE)
#undef KERNELKIT_RESOLVE

    KERNELKIT_CHECK(loaded.cuDriverGetVersion(&loaded.version) == CUDA_SUCCESS,
                    "kernelkit: could not query the CUDA driver version");
    KERNELKIT_CHECK(loaded.version >= kMinDriverVersion, "kernelkit: the CUDA driver supports CUDA ",
                    loaded.version / 1000, ".", (loaded.version % 1000) / 10, ", but kernelkit needs ",
                    kMinDriverVersion / 1000, ".", (kMinDriverVersion % 1000) / 10,
                    " or newer. Update the NVIDIA driver.");

    const CUresult init = loaded.cuInit(0);
    if (init != CUDA_SUCCESS) {
        const char* message = nullptr;
        loaded.cuGetErrorString(init, &message);
        KERNELKIT_CHECK(false, "kernelkit: cuInit failed: ", message != nullptr ? message : "unknown error");
    }
    return loaded;
}

} // namespace

const Driver& driver() {
    static std::mutex mutex;
    static Driver loaded;
    static bool ready = false;

    const std::lock_guard<std::mutex> lock(mutex);
    if (!ready) {
        loaded = load_driver();
        ready = true;
    }
    return loaded;
}

void check_cu(const CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) {
        return;
    }
    const char* message = nullptr;
    driver().cuGetErrorString(result, &message);
    KERNELKIT_CHECK(false, "kernelkit: ", what, " failed: ", message != nullptr ? message : "unknown error",
                    " (CUresult ", static_cast<int>(result), ")");
}

CUdevice device_handle(const int device_index) {
    CUdevice device = 0;
    check_cu(driver().cuDeviceGet(&device, device_index), "cuDeviceGet");
    return device;
}

} // namespace kernelkit
