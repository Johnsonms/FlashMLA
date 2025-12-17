# FlashMLA CUDA Kernel Build and Test Guide

This directory contains a Makefile and test driver for building and testing the FlashMLA CUDA kernels independently of the Python setup.

## Prerequisites

### Required
- NVIDIA GPU with compute capability 9.0 (SM90/H100) or 10.0 (SM100/B100)
- CUDA Toolkit 12.9+ (for SM100 support) or 12.0+ (for SM90 only)
- C++17 compatible compiler (g++ 7.5+)
- CUTLASS library (automatically initialized as git submodule)

### Optional
- PyTorch with CUDA support (required for SM100 dense prefill kernels)
  - Without PyTorch: Builds 7 core kernel files (decode + sparse prefill)
  - With PyTorch: Builds all 9 kernel files (includes dense prefill)

## Quick Start

### 1. Initialize CUTLASS Submodule

```bash
cd /app/tensorrt_llm/FlashMLA
git submodule update --init csrc/cutlass
```

### 2. Build the Test Driver

```bash
cd csrc
make
```

This will:
- Check and initialize CUTLASS submodule if needed
- Compile all CUDA kernels for SM90 and SM100
- Build the test driver executable

### 3. Run Tests

```bash
make test
```

Or run the test binary directly:

```bash
./bin/test_flashmla
```

## Build Options

### Architecture Selection

By default, the Makefile builds for both SM90 and SM100 architectures. You can disable specific architectures:

```bash
# Build for SM90 only (e.g., H100)
make FLASH_MLA_DISABLE_SM100=1

# Build for SM100 only (e.g., B100)
make FLASH_MLA_DISABLE_SM90=1
```

### Disable FP16 Support

```bash
make FLASH_MLA_DISABLE_FP16=1
```

### Build Static Library Only

```bash
make lib
```

This creates `build/libflashmla.a` which can be linked into other projects.

## Makefile Targets

| Target | Description |
|--------|-------------|
| `all` (default) | Build test driver and all dependencies |
| `lib` | Build static library only |
| `test` | Build and run test suite |
| `clean` | Remove all build artifacts |
| `info` | Display build configuration |
| `help` | Show help message |

## Test Driver

The test driver (`test_driver.cu`) includes several test cases:

1. **Basic Attention Kernel Test**: Tests attention mechanism with synthetic data
2. **Memory Layout Test**: Validates memory allocation and stride calculations
3. **Performance Benchmark**: Measures memory bandwidth and basic operations

### Test Output

The test driver will:
- Display GPU device information
- Run all test cases
- Validate outputs for correctness (no NaN/Inf values)
- Provide a summary of passed/failed tests

Example output:
```
==============================================================================
              FlashMLA CUDA Kernel Test Driver
==============================================================================

GPU Device Information
==============================================================================
  Device:              NVIDIA H100
  Compute Capability:  9.0
  SM Count:            132
  Global Memory:       80 GB
  ...

Running Test 1: Basic Attention Kernel
----------------------------------------------------------------------
  Configuration:
    Batch size: 2
    Query length: 1
    Num Q heads: 8
    ...
  Test Result: PASSED

...

TEST SUMMARY
==============================================================================
  Total tests: 3
  Passed: 3
  Failed: 0
  Success rate: 100.0%
==============================================================================
```

## Project Structure

```
csrc/
├── Makefile              # Build system
├── test_driver.cu        # Test driver implementation
├── README_BUILD.md       # This file
├── params.h              # Parameter structures
├── utils.h               # Utility macros
├── pybind.cpp            # Python bindings
├── sm90/                 # SM90 (H100) kernels
│   ├── decode/
│   └── prefill/
├── sm100/                # SM100 (B100) kernels
│   ├── decode/
│   └── prefill/
├── smxx/                 # Architecture-independent kernels
└── cutlass/              # CUTLASS library (submodule)
```

## Troubleshooting

### CUTLASS Not Found

**Error**: `Error: CUTLASS submodule not found`

**Solution**: Initialize the submodule:
```bash
cd /app/tensorrt_llm/FlashMLA
git submodule update --init csrc/cutlass
```

### NVCC Version Error

**Error**: `sm100 compilation requires NVCC 12.9 or higher`

**Solution**: Either upgrade NVCC or disable SM100:
```bash
make FLASH_MLA_DISABLE_SM100=1
```

### PyTorch Not Found

**Message**: `PyTorch not found - building core kernels only`

**Impact**: SM100 dense prefill kernels (`fmha_cutlass_fwd_sm100.cu`, `fmha_cutlass_bwd_sm100.cu`) will be excluded from the build.

**Solution**: Install PyTorch to enable full kernel support:
```bash
pip install torch
```

**Note**: This is expected behavior. The core FlashMLA kernels (7 files) will build successfully without PyTorch, which is sufficient for most use cases including:
- SM90 dense decode (H100)
- SM90 sparse FP8 decode (H100)
- SM90 sparse prefill (H100)
- SM100 sparse FP8 decode (B100/B200)
- SM100 sparse prefill (B100/B200)
- Architecture-independent utilities

### Unsupported GPU Architecture

**Warning**: `This GPU may not be fully supported`

**Solution**: The test driver will still run but may not achieve optimal performance. FlashMLA is optimized for H100 (SM90) and B100 (SM100) GPUs.

## Advanced Usage

### Custom Compiler Flags

You can add custom flags to the build:

```bash
# Add debug information
make NVCCFLAGS="-g -G"

# Optimize for specific architecture
make ARCH_FLAGS="-gencode arch=compute_90a,code=sm_90a"
```

### Parallel Compilation

Speed up compilation with multiple threads:

```bash
make -j8
```

### Integration with Other Projects

To use FlashMLA in your own project:

1. Build the static library:
   ```bash
   make lib
   ```

2. Link against `build/libflashmla.a` and include necessary headers:
   ```bash
   nvcc your_code.cu -I/app/tensorrt_llm/FlashMLA/csrc \
        -I/app/tensorrt_llm/FlashMLA/csrc/cutlass/include \
        -L/app/tensorrt_llm/FlashMLA/csrc/build -lflashmla \
        -lcudart
   ```

## Performance Tuning

### NVCC Threads

Control NVCC parallel compilation:

```bash
# Use 16 threads for compilation
export NVCC_THREADS=16
make
```

### Register Usage

The default build uses `--register-usage-level=10`. Adjust if needed by modifying `NVCCFLAGS` in the Makefile.

## Contributing

When adding new kernel files:

1. Add the `.cu` file to the appropriate `sm90/`, `sm100/`, or `smxx/` directory
2. Update `CU_SOURCES` in the Makefile
3. Ensure the corresponding build directory is created in the `dirs` target
4. Add test cases to `test_driver.cu` if applicable

## References

- [FlashMLA Paper](https://arxiv.org/abs/...)
- [CUTLASS Documentation](https://github.com/NVIDIA/cutlass)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [PyTorch C++ Extension](https://pytorch.org/tutorials/advanced/cpp_extension.html)

## License

See LICENSE file in the parent directory.
