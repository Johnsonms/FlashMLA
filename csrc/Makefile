# FlashMLA CUDA Library Makefile
# This Makefile builds the FlashMLA CUDA kernels for testing and development

# ============================================================================
# Configuration
# ============================================================================

# CUDA and Compiler Settings
NVCC := nvcc
CXX := g++

# Python interpreter (can be overridden: make PYTHON=python3.12)
PYTHON ?= python3

# Check if PyTorch is available
HAS_TORCH := $(shell $(PYTHON) -c "import torch" 2>/dev/null && echo 1 || echo 0)

# Detect PyTorch paths (try multiple methods)
ifeq ($(HAS_TORCH),1)
# Method 1: Try cpp_extension module (standard PyTorch)
TORCH_INCLUDE := $(shell $(PYTHON) -c "import torch; print(torch.utils.cpp_extension.include_paths()[0])" 2>/dev/null)
TORCH_LIB := $(shell $(PYTHON) -c "import torch; print(torch.utils.cpp_extension.library_paths()[0])" 2>/dev/null)

# Method 2: If that fails, try to find headers directly (custom builds like NVIDIA PyTorch)
ifeq ($(TORCH_INCLUDE),)
TORCH_BASE := $(shell $(PYTHON) -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null)
ifneq ($(TORCH_BASE),)
# Check for include directory
ifneq ($(wildcard $(TORCH_BASE)/include/ATen/Tensor.h),)
TORCH_INCLUDE := $(TORCH_BASE)/include
endif
ifneq ($(wildcard $(TORCH_BASE)/lib),)
TORCH_LIB := $(TORCH_BASE)/lib
endif
endif
endif
endif

# Project directories
CSRC_DIR := .
CUTLASS_DIR := $(CSRC_DIR)/cutlass/include
CUTLASS_UTIL_DIR := $(CSRC_DIR)/cutlass/tools/util/include
BUILD_DIR := build
BIN_DIR := bin

# Source files (core kernels - no PyTorch dependency)
CU_SOURCES_CORE := \
	smxx/get_mla_metadata.cu \
	smxx/mla_combine.cu \
	sm90/decode/dense/splitkv_mla.cu \
	sm90/decode/sparse_fp8/splitkv_mla.cu \
	sm90/prefill/sparse/fwd.cu \
	sm100/decode/sparse_fp8/splitkv_mla.cu \
	sm100/prefill/sparse/fwd.cu

# PyTorch-dependent sources (only included if PyTorch is available)
CU_SOURCES_TORCH := \
	sm100/prefill/dense/fmha_cutlass_fwd_sm100.cu \
	sm100/prefill/dense/fmha_cutlass_bwd_sm100.cu

# Python bindings (requires PyTorch)
CPP_SOURCES := pybind.cpp

# Select sources based on PyTorch availability
ifeq ($(HAS_TORCH),1)
	CU_SOURCES := $(CU_SOURCES_CORE) $(CU_SOURCES_TORCH)
else
	CU_SOURCES := $(CU_SOURCES_CORE)
endif

TEST_SOURCE := test_driver.cu

# Object files
CU_OBJECTS := $(CU_SOURCES:%.cu=$(BUILD_DIR)/%.o)
CU_OBJECTS_CORE := $(CU_SOURCES_CORE:%.cu=$(BUILD_DIR)/%.o)
CPP_OBJECTS := $(CPP_SOURCES:%.cpp=$(BUILD_DIR)/%.o)
TEST_OBJECT := $(BUILD_DIR)/test_driver.o

# Output
TEST_BIN := $(BIN_DIR)/test_flashmla
LIB_NAME := libflashmla.a

# ============================================================================
# Compiler Flags
# ============================================================================

# Feature flags (customize as needed)
FEATURE_FLAGS :=
# Uncomment to disable FP16 support:
# FEATURE_FLAGS += -DFLASH_MLA_DISABLE_FP16

# Architecture flags
# Default: build for SM100 only (B100/B200)
# Set ENABLE_SM90=1 to also build for SM90 (H100)
# Set FLASH_MLA_DISABLE_SM100=1 to build only SM90
ARCH_FLAGS :=

ifdef ENABLE_SM90
	ARCH_FLAGS += -gencode arch=compute_90a,code=sm_90a
endif

ifndef FLASH_MLA_DISABLE_SM100
	ARCH_FLAGS += -gencode arch=compute_100a,code=sm_100a
endif

# If no architecture specified, default to SM100
ifeq ($(ARCH_FLAGS),)
	ARCH_FLAGS := -gencode arch=compute_100a,code=sm_100a
endif

# C++ flags
CXXFLAGS := -O3 -std=c++17 -DNDEBUG -fPIC -Wno-deprecated-declarations

# NVCC flags
NVCCFLAGS := -O3 \
	-std=c++17 \
	-DNDEBUG \
	-D_USE_MATH_DEFINES \
	-Wno-deprecated-declarations \
	-U__CUDA_NO_HALF_OPERATORS__ \
	-U__CUDA_NO_HALF_CONVERSIONS__ \
	-U__CUDA_NO_HALF2_OPERATORS__ \
	-U__CUDA_NO_BFLOAT16_CONVERSIONS__ \
	--expt-relaxed-constexpr \
	--expt-extended-lambda \
	--use_fast_math \
	--ptxas-options=-v,--register-usage-level=10 \
	-Xcompiler -fPIC \
	$(ARCH_FLAGS) \
	$(FEATURE_FLAGS)

# Include directories
INCLUDES := -I$(CSRC_DIR) \
	-I$(CSRC_DIR)/sm90 \
	-I$(CUTLASS_DIR) \
	-I$(CUTLASS_UTIL_DIR)

# Add PyTorch includes if available
ifeq ($(HAS_TORCH),1)
ifneq ($(TORCH_INCLUDE),)
	INCLUDES += -I$(TORCH_INCLUDE)
	# Try to add torch csrc includes if they exist
	ifneq ($(wildcard $(TORCH_INCLUDE)/torch/csrc/api/include),)
		INCLUDES += -I$(TORCH_INCLUDE)/torch/csrc/api/include
	endif
	CXXFLAGS += -DHAS_TORCH
	NVCCFLAGS += -DHAS_TORCH
else
	$(warning PyTorch detected but include path not found. PyTorch-dependent files will not build.)
	HAS_TORCH := 0
endif
endif

# Library flags
LDFLAGS := -lcudart -lcuda
ifeq ($(HAS_TORCH),1)
ifneq ($(TORCH_LIB),)
	LDFLAGS += -L$(TORCH_LIB) -ltorch -lc10 -ltorch_cuda
endif
endif

# ============================================================================
# Build Rules
# ============================================================================

.PHONY: all clean test lib dirs help check-cutlass check-env debug

all: check-env check-cutlass dirs $(TEST_BIN)

debug: NVCCFLAGS := -g -G -O0 -std=c++17 -DDEBUG -D_USE_MATH_DEFINES \
	-U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ \
	-U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__ \
	--expt-relaxed-constexpr --expt-extended-lambda \
	-Xcompiler -fPIC $(ARCH_FLAGS) $(FEATURE_FLAGS)
debug: CXXFLAGS := -g -O0 -std=c++17 -DDEBUG -fPIC
debug: check-env check-cutlass dirs $(TEST_BIN)
	@echo ""
	@echo "Debug build complete!"
	@echo "Run with: cuda-gdb $(TEST_BIN)"

lib: check-cutlass dirs $(BUILD_DIR)/$(LIB_NAME)

test: $(TEST_BIN)
	@echo "Running FlashMLA tests..."
	$(TEST_BIN)

# Create build directories
dirs:
	@mkdir -p $(BUILD_DIR)
	@mkdir -p $(BUILD_DIR)/smxx
	@mkdir -p $(BUILD_DIR)/sm90/decode/dense
	@mkdir -p $(BUILD_DIR)/sm90/decode/sparse_fp8
	@mkdir -p $(BUILD_DIR)/sm90/prefill/sparse
	@mkdir -p $(BUILD_DIR)/sm100/decode/sparse_fp8
	@mkdir -p $(BUILD_DIR)/sm100/prefill/dense
	@mkdir -p $(BUILD_DIR)/sm100/prefill/sparse
	@mkdir -p $(BIN_DIR)

# Check if CUTLASS submodule is initialized
# Check environment and display build configuration
check-env:
	@echo "==================================================================="
	@echo "FlashMLA Build Configuration"
	@echo "==================================================================="
	@echo "Python interpreter: $(PYTHON)"
	@echo "PyTorch detected: $(HAS_TORCH)"
ifeq ($(HAS_TORCH),1)
	@echo "PyTorch include: $(TORCH_INCLUDE)"
	@echo "PyTorch lib: $(TORCH_LIB)"
	@echo "Building full library with PyTorch-dependent kernels"
	@echo ""
	@echo "Note: Test driver uses core kernels only (7 files)"
	@echo "      PyTorch-dependent kernels (2 files) are for Python bindings"
else
	@echo "PyTorch not found - building core kernels only"
	@echo "Note: SM100 dense prefill kernels will be excluded"
	@echo ""
	@echo "Troubleshooting:"
	@echo "  1. Install PyTorch: pip install torch"
	@echo "  2. If PyTorch is in a different Python, try:"
	@echo "     make PYTHON=python3.12"
	@echo "     make PYTHON=/usr/bin/python3.12"
endif
	@echo "Architecture flags: $(ARCH_FLAGS)"
	@echo "==================================================================="
	@echo ""

check-cutlass:
	@if [ ! -d "$(CUTLASS_DIR)" ]; then \
		echo "Error: CUTLASS submodule not found. Initializing..."; \
		cd .. && git submodule update --init csrc/cutlass; \
	fi

# Compile CUDA source files
$(BUILD_DIR)/%.o: %.cu
	@echo "Compiling $<..."
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

# Compile C++ source files
$(BUILD_DIR)/%.o: %.cpp
	@echo "Compiling $<..."
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Build static library
$(BUILD_DIR)/$(LIB_NAME): $(CU_OBJECTS)
	@echo "Creating static library $(LIB_NAME)..."
	ar rcs $@ $^

# Build test executable (only use core kernels, not PyTorch-dependent ones)
$(TEST_BIN): $(TEST_OBJECT) $(CU_OBJECTS_CORE)
	@echo "Linking test executable..."
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS)

# Compile test driver
$(TEST_OBJECT): test_driver.cu
	@echo "Compiling test driver..."
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(BUILD_DIR) $(BIN_DIR)

# Display help
help:
	@echo "FlashMLA Makefile - Available targets:"
	@echo "  all          - Build everything (default)"
	@echo "  debug        - Build with debug symbols (-g -G -O0)"
	@echo "  lib          - Build static library only"
	@echo "  test         - Build and run tests"
	@echo "  clean        - Remove build artifacts"
	@echo "  info         - Display build configuration"
	@echo "  help         - Display this help message"
	@echo ""
	@echo "Environment variables:"
	@echo "  PYTHON                  - Python interpreter (default: python3)"
	@echo "  ENABLE_SM90             - Set to 1 to also build for SM90 (H100)"
	@echo "  FLASH_MLA_DISABLE_SM100 - Set to 1 to build only SM90"
	@echo "  FLASH_MLA_DISABLE_FP16  - Set to 1 to disable FP16 support"
	@echo ""
	@echo "Examples:"
	@echo "  make                               - Build for SM100 only (default)"
	@echo "  make ENABLE_SM90=1                 - Build for both SM90 and SM100"
	@echo "  make debug PYTHON=python3.12       - Build SM100 with debug info"
	@echo "  make PYTHON=python3.12             - Build with specific Python"
	@echo "  make FLASH_MLA_DISABLE_SM100=1     - Build for SM90 only"
	@echo "  make test                          - Build and run tests"

# ============================================================================
# Utility targets
# ============================================================================

.PHONY: info
info:
	@echo "Build Configuration:"
	@echo "  NVCC:          $(NVCC)"
	@echo "  CXX:           $(CXX)"
	@echo "  ARCH_FLAGS:    $(ARCH_FLAGS)"
	@echo "  HAS_TORCH:     $(HAS_TORCH)"
	@echo "  TORCH_INCLUDE: $(TORCH_INCLUDE)"
	@echo "  TORCH_LIB:     $(TORCH_LIB)"
	@echo "  CUTLASS_DIR:   $(CUTLASS_DIR)"
	@echo "  Core sources:  $(words $(CU_SOURCES_CORE)) files"
ifeq ($(HAS_TORCH),1)
	@echo "  Torch sources: $(words $(CU_SOURCES_TORCH)) files"
else
	@echo "  Torch sources: 0 files (PyTorch not available)"
endif
	@echo "  Total sources: $(words $(CU_SOURCES)) files"
