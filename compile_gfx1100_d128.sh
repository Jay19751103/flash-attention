!/bin/bash
# Compilation script for FMHA Forward Kernel Test on GFX1100

set -e

echo "=== Compiling FMHA Forward Kernel Test for GFX1100 ==="

# Configuration
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
CK_PATH="csrc/composable_kernel"
BUILD_DIR="build"
OUTPUT_BINARY="fmha_test_gfx11_d128"

# Kernel file to compile
KERNEL_FILE="${BUILD_DIR}/fmha_fwd_d128_fp16_batch_b64x64x32x128x32x128_r4x1x1_r4x1x1_w16x16x16_w16x16x16_qr_vr_npad_nlogits_nbias_nmask_nlse_dropout_nskip_nqscale_ntrload_gfx11.cpp"

# Check if kernel file exists
if [ ! -f "$KERNEL_FILE" ]; then
    echo "Error: Kernel file not found: $KERNEL_FILE"
    exit 1
fi

# Compiler settings
CXX="${ROCM_PATH}/bin/hipcc"
TARGET_ARCH="gfx1100"

# Include paths
INCLUDES=(
    -I"${CK_PATH}/include"
    -I"${CK_PATH}/example/ck_tile/01_fmha"
    -I"${BUILD_DIR}"
    -I.
)

# Compiler flags
CXXFLAGS=(
    -std=c++17
    -O3
    -fPIC
    --offload-arch=${TARGET_ARCH}
    -D__gfx11__
    -DCK_TILE_FMHA_FWD_FAST_EXP2=1
    -DNDEBUG
)

# Warning flags
WARNINGS=(
    -Wall
    -Wno-unused-function
    -Wno-unused-variable
)

# Linker flags
LDFLAGS=(
    -L"${ROCM_PATH}/lib"
    -lamdhip64
)

echo ""
echo "Compiler: $CXX"
echo "Target Architecture: $TARGET_ARCH"
echo "Kernel file: $KERNEL_FILE"
echo ""

# Compile command
echo "Compiling main program and kernel..."
$CXX \
    "${INCLUDES[@]}" \
    "${CXXFLAGS[@]}" \
    "${WARNINGS[@]}" \
    MAIN_gfx1100_d128.cpp \
    "$KERNEL_FILE" \
    "${LDFLAGS[@]}" \
    -o "$OUTPUT_BINARY"

echo ""
echo "=== Compilation successful! ==="
echo "Output binary: $OUTPUT_BINARY"
echo ""
echo "To run the test:"
echo "  ./$OUTPUT_BINARY [batch] [nhead_q] [nhead_k] [seqlen_q] [seqlen_k]"
echo ""
echo "Example:"
echo "  ./$OUTPUT_BINARY 2 8 8 512 512"
echo ""
