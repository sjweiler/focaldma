# focaldma

`focaldma` streams a regular file directly into caller-owned CUDA device memory.
It batches `O_DIRECT` reads through a registered `io_uring` queue. Each fixed
I/O buffer is page-aligned, registered with CUDA using `cudaHostRegister`, and
registered with `io_uring`; completed reads are copied to the GPU asynchronously
from that pinned memory without an intermediate userspace buffer copy.

## Build

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

The CUDA runtime (`libcudart`) is loaded when a transfer engine is created, so
the library can be built and its alignment helpers tested without a CUDA SDK.
At runtime, the host needs Linux `io_uring` support, a CUDA device, and storage
that supports direct I/O.

## Use

```cpp
#include <focaldma/focaldma.hpp>

focaldma::TransferEngine engine;
engine.transfer_file("/data/input.bin", device_buffer, device_buffer_capacity);
```

`device_buffer` must be a CUDA device allocation large enough for the file.
`destination_capacity` is checked against the file size. Configure
`direct_io_alignment` and `chunk_size` to match the target storage; both use
4096 bytes by default, and `chunk_size` must be a multiple of the larger of
4096 and `direct_io_alignment`.
