#include "focaldma/alignment.hpp"
#include "focaldma/focaldma.hpp"

#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>

int main() {
    using focaldma::round_up;

    assert(round_up(0, 4096) == 0);
    assert(round_up(4096, 4096) == 4096);
    assert(round_up(4097, 4096) == 8192);
    assert(round_up(5, 3) == 6);

    bool rejected_zero_alignment = false;
    try {
        round_up(1, 0);
    } catch (const std::invalid_argument&) {
        rejected_zero_alignment = true;
    }
    assert(rejected_zero_alignment);

    bool rejected_overflow = false;
    try {
        round_up(std::numeric_limits<std::size_t>::max(), 4096);
    } catch (const std::overflow_error&) {
        rejected_overflow = true;
    }
    assert(rejected_overflow);

    bool rejected_invalid_engine_options = false;
    try {
        focaldma::Options options;
        options.direct_io_alignment = 3000;
        focaldma::TransferEngine engine(options);
    } catch (const std::invalid_argument&) {
        rejected_invalid_engine_options = true;
    }
    assert(rejected_invalid_engine_options);

    bool rejected_non_aligned_chunk = false;
    try {
        focaldma::Options options;
        options.chunk_size = 4097;
        focaldma::TransferEngine engine(options);
    } catch (const std::invalid_argument&) {
        rejected_non_aligned_chunk = true;
    }
    assert(rejected_non_aligned_chunk);
}
