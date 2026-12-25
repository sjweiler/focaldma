#include "focaldma/focaldma.hpp"
#include "focaldma/alignment.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace focaldma {
namespace {

constexpr std::size_t kMinimumAlignment = 4096;
constexpr unsigned int kCudaHostRegisterPortable = 1;
constexpr int kCudaMemcpyHostToDevice = 1;

[[noreturn]] void throw_system_error(const char* operation) {
    throw std::runtime_error(std::string(operation) + ": " + std::strerror(errno));
}

class CudaRuntime {
public:
    using HostRegister = int (*)(void*, std::size_t, unsigned int);
    using HostUnregister = int (*)(void*);
    using MemcpyAsync = int (*)(void*, const void*, std::size_t, int, void*);
    using StreamCreate = int (*)(void**);
    using StreamDestroy = int (*)(void*);
    using StreamSynchronize = int (*)(void*);
    using GetDeviceCount = int (*)(int*);
    using GetErrorString = const char* (*)(int);

    CudaRuntime() {
        try {
            constexpr std::array<const char*, 4> names = {
                "libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"};
            for (const auto* name : names) {
                library_ = dlopen(name, RTLD_NOW | RTLD_LOCAL);
                if (library_) {
                    break;
                }
            }
            if (!library_) {
                throw std::runtime_error("CUDA runtime library (libcudart) was not found");
            }

            host_register = load<HostRegister>("cudaHostRegister");
            host_unregister = load<HostUnregister>("cudaHostUnregister");
            memcpy_async = load<MemcpyAsync>("cudaMemcpyAsync");
            stream_create = load<StreamCreate>("cudaStreamCreate");
            stream_destroy = load<StreamDestroy>("cudaStreamDestroy");
            stream_synchronize = load<StreamSynchronize>("cudaStreamSynchronize");
            get_device_count = load<GetDeviceCount>("cudaGetDeviceCount");
            get_error_string = load<GetErrorString>("cudaGetErrorString");

            int device_count = 0;
            check(get_device_count(&device_count), "cudaGetDeviceCount");
            if (device_count == 0) {
                throw std::runtime_error("no CUDA devices are available");
            }
            check(stream_create(&stream_), "cudaStreamCreate");
        } catch (...) {
            if (library_) {
                dlclose(library_);
                library_ = nullptr;
            }
            throw;
        }
    }

    ~CudaRuntime() {
        if (stream_) {
            stream_destroy(stream_);
        }
        if (library_) {
            dlclose(library_);
        }
    }

    CudaRuntime(const CudaRuntime&) = delete;
    CudaRuntime& operator=(const CudaRuntime&) = delete;

    void check(int result, const char* operation) const {
        if (result != 0) {
            const auto* detail = get_error_string ? get_error_string(result) : nullptr;
            throw std::runtime_error(std::string(operation) + ": " +
                                     (detail ? detail : "CUDA runtime error"));
        }
    }

    void synchronize() const {
        check(stream_synchronize(stream_), "cudaStreamSynchronize");
    }

    void* stream() const { return stream_; }

    HostRegister host_register = nullptr;
    HostUnregister host_unregister = nullptr;
    MemcpyAsync memcpy_async = nullptr;

private:
    template <typename Function>
    Function load(const char* name) {
        auto* symbol = dlsym(library_, name);
        if (!symbol) {
            throw std::runtime_error(std::string("CUDA runtime is missing ") + name);
        }
        return reinterpret_cast<Function>(symbol);
    }

    void* library_ = nullptr;
    void* stream_ = nullptr;
    StreamCreate stream_create = nullptr;
    StreamDestroy stream_destroy = nullptr;
    StreamSynchronize stream_synchronize = nullptr;
    GetDeviceCount get_device_count = nullptr;
    GetErrorString get_error_string = nullptr;
};

struct HostSlot {
    void* data = nullptr;
    bool cuda_registered = false;
};

class IoUring {
public:
    explicit IoUring(unsigned int depth) {
        try {
            io_uring_params params{};
            fd_ = static_cast<int>(syscall(__NR_io_uring_setup, depth, &params));
            if (fd_ < 0) {
                throw_system_error("io_uring_setup");
            }

            sq_ring_size_ = params.sq_off.array + params.sq_entries * sizeof(unsigned int);
            cq_ring_size_ = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
            if (params.features & IORING_FEAT_SINGLE_MMAP) {
                sq_ring_size_ = cq_ring_size_ = std::max(sq_ring_size_, cq_ring_size_);
            }

            sq_ring_ = mmap(nullptr, sq_ring_size_, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
            if (sq_ring_ == MAP_FAILED) {
                sq_ring_ = nullptr;
                throw_system_error("mmap io_uring submission ring");
            }

            if (params.features & IORING_FEAT_SINGLE_MMAP) {
                cq_ring_ = sq_ring_;
            } else {
                cq_ring_ = mmap(nullptr, cq_ring_size_, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
                if (cq_ring_ == MAP_FAILED) {
                    cq_ring_ = nullptr;
                    throw_system_error("mmap io_uring completion ring");
                }
            }

            sqes_size_ = params.sq_entries * sizeof(io_uring_sqe);
            sqes_ = static_cast<io_uring_sqe*>(mmap(
                nullptr, sqes_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                fd_, IORING_OFF_SQES));
            if (sqes_ == MAP_FAILED) {
                sqes_ = nullptr;
                throw_system_error("mmap io_uring submission entries");
            }

            sq_tail_ = pointer<unsigned int>(sq_ring_, params.sq_off.tail);
            sq_mask_ = pointer<unsigned int>(sq_ring_, params.sq_off.ring_mask);
            sq_array_ = pointer<unsigned int>(sq_ring_, params.sq_off.array);
            cq_head_ = pointer<unsigned int>(cq_ring_, params.cq_off.head);
            cq_tail_ = pointer<unsigned int>(cq_ring_, params.cq_off.tail);
            cq_mask_ = pointer<unsigned int>(cq_ring_, params.cq_off.ring_mask);
            cqes_ = pointer<io_uring_cqe>(cq_ring_, params.cq_off.cqes);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~IoUring() { cleanup(); }

    void unregister_file() {
        if (!file_registered_) {
            return;
        }
        if (syscall(__NR_io_uring_register, fd_, IORING_UNREGISTER_FILES, nullptr, 0) < 0) {
            throw_system_error("io_uring_unregister files");
        }
        file_registered_ = false;
    }

private:
    void cleanup() noexcept {
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
        file_registered_ = false;
        if (sqes_) {
            munmap(sqes_, sqes_size_);
        }
        if (cq_ring_ && cq_ring_ != sq_ring_) {
            munmap(cq_ring_, cq_ring_size_);
        }
        if (sq_ring_) {
            munmap(sq_ring_, sq_ring_size_);
        }
    }

public:
    void register_file(int fd) {
        if (syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES, &fd, 1) < 0) {
            throw_system_error("io_uring_register files");
        }
        file_registered_ = true;
    }

    void register_buffers(const std::vector<iovec>& buffers) {
        if (syscall(__NR_io_uring_register, fd_, IORING_REGISTER_BUFFERS,
                    buffers.data(), buffers.size()) < 0) {
            throw_system_error("io_uring_register buffers");
        }
    }

    void read_fixed(const iovec& buffer, unsigned int buffer_index,
                    std::uint64_t offset, unsigned int length) {
        const auto tail = *sq_tail_;
        const auto index = tail & *sq_mask_;
        auto& sqe = sqes_[index];
        std::memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READ_FIXED;
        sqe.flags = IOSQE_FIXED_FILE;
        sqe.fd = 0;
        sqe.off = offset;
        sqe.addr = reinterpret_cast<std::uint64_t>(buffer.iov_base);
        sqe.len = length;
        sqe.buf_index = static_cast<std::uint16_t>(buffer_index);
        sqe.user_data = buffer_index;
        sq_array_[index] = index;
        __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
        ++queued_;
    }

    void submit() {
        while (queued_ != 0) {
            const auto result = syscall(__NR_io_uring_enter, fd_, queued_, 0, 0, nullptr, 0);
            if (result < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw_system_error("io_uring_enter submit");
            }
            if (result == 0) {
                throw std::runtime_error("io_uring_enter submitted no reads");
            }
            queued_ -= static_cast<unsigned int>(result);
        }
    }

    std::vector<std::pair<unsigned int, int>> wait(unsigned int count) {
        std::vector<std::pair<unsigned int, int>> completions;
        completions.reserve(count);
        while (completions.size() < count) {
            const auto head = __atomic_load_n(cq_head_, __ATOMIC_ACQUIRE);
            const auto tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            if (head == tail) {
                const auto result = syscall(__NR_io_uring_enter, fd_, 0,
                                            count - completions.size(),
                                            IORING_ENTER_GETEVENTS, nullptr, 0);
                if (result < 0 && errno != EINTR) {
                    throw_system_error("io_uring_enter wait");
                }
                continue;
            }
            auto current = head;
            while (current != tail && completions.size() < count) {
                const auto& cqe = cqes_[current & *cq_mask_];
                completions.emplace_back(static_cast<unsigned int>(cqe.user_data), cqe.res);
                ++current;
            }
            __atomic_store_n(cq_head_, current, __ATOMIC_RELEASE);
        }
        return completions;
    }

private:
    template <typename T>
    static T* pointer(void* base, std::size_t offset) {
        return reinterpret_cast<T*>(static_cast<char*>(base) + offset);
    }

    unsigned int queued_ = 0;
    int fd_ = -1;
    void* sq_ring_ = nullptr;
    void* cq_ring_ = nullptr;
    io_uring_sqe* sqes_ = nullptr;
    std::size_t sq_ring_size_ = 0;
    std::size_t cq_ring_size_ = 0;
    std::size_t sqes_size_ = 0;
    unsigned int* sq_tail_ = nullptr;
    unsigned int* sq_mask_ = nullptr;
    unsigned int* sq_array_ = nullptr;
    unsigned int* cq_head_ = nullptr;
    unsigned int* cq_tail_ = nullptr;
    unsigned int* cq_mask_ = nullptr;
    io_uring_cqe* cqes_ = nullptr;
    bool file_registered_ = false;
};

}

class TransferEngine::Impl {
public:
    explicit Impl(Options options)
        : options_(options), alignment_(std::max(kMinimumAlignment, options.direct_io_alignment)) {
        if (options_.queue_depth == 0 || options_.queue_depth > 32768) {
            throw std::invalid_argument("queue_depth must be between 1 and 32768");
        }
        if (options_.direct_io_alignment == 0 ||
            (options_.direct_io_alignment & (options_.direct_io_alignment - 1)) != 0 ||
            options_.chunk_size == 0 ||
            options_.chunk_size % alignment_ != 0 ||
            alignment_ % options_.direct_io_alignment != 0) {
            throw std::invalid_argument(
                "direct I/O alignment must be a power of two and chunk_size must be its multiple");
        }
        cuda_ = std::make_unique<CudaRuntime>();
        slots_.resize(options_.queue_depth);
        buffers_.reserve(options_.queue_depth);
        try {
            for (auto& slot : slots_) {
                if (posix_memalign(&slot.data, alignment_, options_.chunk_size) != 0) {
                    throw std::bad_alloc();
                }
                cuda_->check(cuda_->host_register(slot.data, options_.chunk_size,
                                                  kCudaHostRegisterPortable),
                             "cudaHostRegister");
                slot.cuda_registered = true;
                buffers_.push_back(iovec{slot.data, options_.chunk_size});
            }
            ring_ = std::make_unique<IoUring>(options_.queue_depth);
            ring_->register_buffers(buffers_);
        } catch (...) {
            ring_.reset();
            cleanup_slots();
            throw;
        }
    }

    ~Impl() {
        ring_.reset();
        cleanup_slots();
    }

    void transfer_file(const std::string& path, void* device_destination,
                       std::size_t destination_capacity) {
        if (!usable_) {
            throw std::logic_error("transfer engine cannot be reused after an I/O failure");
        }
        if (!device_destination) {
            throw std::invalid_argument("device_destination must not be null");
        }
        const int fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            throw_system_error("open O_DIRECT input");
        }

        try {
            struct stat status {};
            if (fstat(fd, &status) < 0) {
                throw_system_error("fstat input");
            }
            if (!S_ISREG(status.st_mode) || status.st_size < 0) {
                throw std::invalid_argument("input must be a regular file");
            }
            const auto file_size = static_cast<std::uint64_t>(status.st_size);
            if (file_size > destination_capacity) {
                throw std::invalid_argument("destination capacity is smaller than the input file");
            }
            if (file_size == 0) {
                close(fd);
                return;
            }

            ring_->register_file(fd);
            std::uint64_t offset = 0;
            while (offset < file_size) {
                struct Pending {
                    unsigned int index;
                    std::uint64_t offset;
                    std::size_t bytes;
                };
                std::vector<Pending> pending;
                pending.reserve(options_.queue_depth);
                for (unsigned int i = 0; i < options_.queue_depth && offset < file_size; ++i) {
                    const auto bytes = static_cast<std::size_t>(
                        std::min<std::uint64_t>(options_.chunk_size, file_size - offset));
                    const auto request_size = round_up(bytes, alignment_);
                    if (request_size > options_.chunk_size ||
                        request_size > std::numeric_limits<unsigned int>::max()) {
                        throw std::runtime_error("aligned read exceeds the configured chunk size");
                    }
                    ring_->read_fixed(buffers_[i], i, offset,
                                      static_cast<unsigned int>(request_size));
                    pending.push_back(Pending{i, offset, bytes});
                    offset += bytes;
                }
                ring_->submit();
                auto completions = ring_->wait(static_cast<unsigned int>(pending.size()));
                for (const auto& completion : completions) {
                    const auto found = std::find_if(
                        pending.begin(), pending.end(), [&](const Pending& item) {
                            return item.index == completion.first;
                        });
                    if (found == pending.end()) {
                        throw std::runtime_error("io_uring returned an unknown buffer index");
                    }
                    if (completion.second < 0) {
                        errno = -completion.second;
                        throw_system_error("O_DIRECT read");
                    }
                    if (static_cast<std::size_t>(completion.second) != found->bytes) {
                        throw std::runtime_error("short read while transferring input file");
                    }
                    cuda_->check(cuda_->memcpy_async(
                                     static_cast<char*>(device_destination) + found->offset,
                                     slots_[found->index].data, found->bytes,
                                     kCudaMemcpyHostToDevice, cuda_->stream()),
                                 "cudaMemcpyAsync");
                }
                cuda_->synchronize();
            }
            ring_->unregister_file();
        } catch (...) {
            try {
                cuda_->synchronize();
            } catch (...) {
            }
            ring_.reset();
            usable_ = false;
            close(fd);
            throw;
        }
        close(fd);
    }

private:
    void cleanup_slots() noexcept {
        if (!cuda_) {
            return;
        }
        for (auto& slot : slots_) {
            if (slot.cuda_registered) {
                cuda_->host_unregister(slot.data);
                slot.cuda_registered = false;
            }
            std::free(slot.data);
            slot.data = nullptr;
        }
    }

    Options options_;
    std::size_t alignment_;
    std::unique_ptr<CudaRuntime> cuda_;
    std::vector<HostSlot> slots_;
    std::vector<iovec> buffers_;
    std::unique_ptr<IoUring> ring_;
    bool usable_ = true;
};

TransferEngine::TransferEngine(Options options) : impl_(std::make_unique<Impl>(options)) {}
TransferEngine::~TransferEngine() = default;
TransferEngine::TransferEngine(TransferEngine&&) noexcept = default;
TransferEngine& TransferEngine::operator=(TransferEngine&&) noexcept = default;

void TransferEngine::transfer_file(const std::string& path, void* device_destination,
                                   std::size_t destination_capacity) {
    if (!impl_) {
        throw std::logic_error("transfer engine has been moved from");
    }
    impl_->transfer_file(path, device_destination, destination_capacity);
}

}
