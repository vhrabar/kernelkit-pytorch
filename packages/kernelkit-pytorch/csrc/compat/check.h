#ifndef KERNELKIT_COMPAT_CHECK_H
#define KERNELKIT_COMPAT_CHECK_H

#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace kernelkit::detail {

/// Concatenates @p args with ostream formatting (TORCH_CHECK err-msg clone)
template <typename... Args>
std::string check_message(const Args&... args) {
    std::ostringstream oss;
    ((oss << args), ...);
    return std::move(oss).str();
}

} // namespace kernelkit::detail

/**
 * Throws @c std::runtime_error carrying just the formatted message when @p cond is false.
 *
 * replacemnt for TORCH_CHECK
 */
#define KERNELKIT_CHECK(cond, ...)                                                                                     \
    do {                                                                                                               \
        if (!(cond)) [[unlikely]] {                                                                                    \
            throw std::runtime_error(kernelkit::detail::check_message(__VA_ARGS__));                                   \
        }                                                                                                              \
    } while (0)

#endif // KERNELKIT_COMPAT_CHECK_H
