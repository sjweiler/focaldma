#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace focaldma {

inline std::size_t round_up(std::size_t value, std::size_t alignment) {
    if (alignment == 0) {
        throw std::invalid_argument("alignment must be nonzero");
    }

    const auto remainder = value % alignment;
    if (remainder == 0) {
        return value;
    }

    const auto increment = alignment - remainder;
    if (value > std::numeric_limits<std::size_t>::max() - increment) {
        throw std::overflow_error("aligned size overflows");
    }
    return value + increment;
}

}
