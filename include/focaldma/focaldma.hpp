#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace focaldma {

struct Options {
    std::size_t chunk_size = 1024 * 1024;
    std::uint32_t queue_depth = 8;
    std::size_t direct_io_alignment = 4096;
};

class TransferEngine {
public:
    explicit TransferEngine(Options options = {});
    ~TransferEngine();

    TransferEngine(TransferEngine&&) noexcept;
    TransferEngine& operator=(TransferEngine&&) noexcept;
    TransferEngine(const TransferEngine&) = delete;
    TransferEngine& operator=(const TransferEngine&) = delete;

    void transfer_file(const std::string& path, void* device_destination,
                       std::size_t destination_capacity);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}
