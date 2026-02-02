// SPDX-License-Identifier: MIT
// Simple test program for FMHA Forward Kernel on GFX1100
// This calls the generated kernel: fmha_fwd_d32_fp16_batch_b64x64x16x32x32x32_..._gfx11

#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>

// Include CK-Tile headers
#include "ck_tile/core.hpp"
#include "ck_tile/host/device_prop.hpp"
#include "ck_tile/host/kernel_launch.hpp"

// Include FMHA headers from the composable_kernel example
#include "csrc/composable_kernel/example/ck_tile/01_fmha/fmha_fwd.hpp"

// Forward declaration of the kernel function
// This function is defined in the generated kernel file
template<typename trait_, typename arch_t_>
float fmha_fwd_(const ck_tile::stream_config& s, fmha_fwd_args a);

// Simple helper to check HIP errors
#define HIP_CHECK(cmd)                                                                      \
    do {                                                                                    \
        hipError_t error = (cmd);                                                           \
        if (error != hipSuccess) {                                                          \
            std::cerr << "HIP Error: '" << hipGetErrorString(error) << "' at "              \
                      << __FILE__ << ":" << __LINE__ << std::endl;                          \
            exit(EXIT_FAILURE);                                                             \
        }                                                                                   \
    } while (0)

// Initialize tensor with random FP16 values
void init_tensor_fp16(ck_tile::half_t* data, size_t size, float scale = 1.0f) {
    for (size_t i = 0; i < size; i++) {
        float val = (static_cast<float>(rand()) / RAND_MAX - 0.5f) * scale;
        data[i] = ck_tile::type_convert<ck_tile::half_t>(val);
    }
}

int main(int argc, char** argv) {
    std::cout << "=== FMHA Forward Kernel Test for GFX1100 ===" << std::endl;
    
    // Parse command line arguments or use defaults
    int batch = (argc > 1) ? atoi(argv[1]) : 2;
    int nhead_q = (argc > 2) ? atoi(argv[2]) : 8;
    int nhead_k = (argc > 3) ? atoi(argv[3]) : 8;
    int seqlen_q = (argc > 4) ? atoi(argv[4]) : 512;
    int seqlen_k = (argc > 5) ? atoi(argv[5]) : 512;
    int hdim_q = 32;  // Fixed by kernel: d32
    int hdim_v = 32;  // Fixed by kernel
    
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Batch size: " << batch << std::endl;
    std::cout << "  Q heads: " << nhead_q << ", K/V heads: " << nhead_k << std::endl;
    std::cout << "  Q seqlen: " << seqlen_q << ", K/V seqlen: " << seqlen_k << std::endl;
    std::cout << "  Head dim: " << hdim_q << std::endl;
    
    // Calculate tensor sizes
    size_t q_size = batch * nhead_q * seqlen_q * hdim_q;
    size_t k_size = batch * nhead_k * seqlen_k * hdim_q;
    size_t v_size = batch * nhead_k * seqlen_k * hdim_v;
    size_t o_size = batch * nhead_q * seqlen_q * hdim_v;
    size_t lse_size = batch * nhead_q * seqlen_q;
    
    // Allocate host memory
    std::vector<ck_tile::half_t> h_q(q_size);
    std::vector<ck_tile::half_t> h_k(k_size);
    std::vector<ck_tile::half_t> h_v(v_size);
    std::vector<ck_tile::half_t> h_o(o_size);
    std::vector<float> h_lse(lse_size);
    
    // Initialize with random data
    std::cout << "\nInitializing input tensors..." << std::endl;
    srand(42);
    init_tensor_fp16(h_q.data(), q_size, 1.0f);
    init_tensor_fp16(h_k.data(), k_size, 1.0f);
    init_tensor_fp16(h_v.data(), v_size, 1.0f);
    
    // Allocate device memory
    std::cout << "Allocating device memory..." << std::endl;
    void *d_q, *d_k, *d_v, *d_o, *d_lse;
    HIP_CHECK(hipMalloc(&d_q, q_size * sizeof(ck_tile::half_t)));
    HIP_CHECK(hipMalloc(&d_k, k_size * sizeof(ck_tile::half_t)));
    HIP_CHECK(hipMalloc(&d_v, v_size * sizeof(ck_tile::half_t)));
    HIP_CHECK(hipMalloc(&d_o, o_size * sizeof(ck_tile::half_t)));
    HIP_CHECK(hipMalloc(&d_lse, lse_size * sizeof(float)));
    
    // Copy data to device
    std::cout << "Copying data to device..." << std::endl;
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_size * sizeof(ck_tile::half_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, h_k.data(), k_size * sizeof(ck_tile::half_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v.data(), v_size * sizeof(ck_tile::half_t), hipMemcpyHostToDevice));
    
    // Prepare kernel arguments
    std::cout << "Preparing kernel arguments..." << std::endl;
    fmha_fwd_args args;
    std::memset(&args, 0, sizeof(args));
    
    // Set pointers
    args.q_ptr = d_q;
    args.k_ptr = d_k;
    args.v_ptr = d_v;
    args.bias_ptr = nullptr;  // No bias
    args.q_descale_ptr = nullptr;
    args.k_descale_ptr = nullptr;
    args.v_descale_ptr = nullptr;
    args.rand_val_ptr = nullptr;  // No dropout
    args.lse_ptr = d_lse;
    args.o_ptr = d_o;
    
    // Set dimensions
    args.seqlen_q = seqlen_q;
    args.seqlen_k = seqlen_k;
    args.batch = batch;
    args.max_seqlen_q = seqlen_q;
    args.hdim_q = hdim_q;
    args.hdim_v = hdim_v;
    args.nhead_q = nhead_q;
    args.nhead_k = nhead_k;
    
    // Set scale (standard attention scale: 1/sqrt(d))
    args.scale_s = 1.0f / std::sqrt(static_cast<float>(hdim_q));
    args.logits_soft_cap = 0.0f;
    
    // Set strides (assuming batch-major, head-major layout: [batch, head, seqlen, dim])
    args.stride_q = hdim_q;
    args.stride_k = hdim_q;
    args.stride_v = hdim_v;
    args.stride_bias = 0;
    args.stride_randval = 0;
    args.stride_o = hdim_v;
    
    args.nhead_stride_q = seqlen_q * hdim_q;
    args.nhead_stride_k = seqlen_k * hdim_q;
    args.nhead_stride_v = seqlen_k * hdim_v;
    args.nhead_stride_bias = 0;
    args.nhead_stride_randval = 0;
    args.nhead_stride_lse = seqlen_q;
    args.nhead_stride_o = seqlen_q * hdim_v;
    
    args.batch_stride_q = nhead_q * seqlen_q * hdim_q;
    args.batch_stride_k = nhead_k * seqlen_k * hdim_q;
    args.batch_stride_v = nhead_k * seqlen_k * hdim_v;
    args.batch_stride_bias = 0;
    args.batch_stride_randval = 0;
    args.batch_stride_lse = nhead_q * seqlen_q;
    args.batch_stride_o = nhead_q * seqlen_q * hdim_v;
    
    // Mask settings (no mask)
    args.window_size_left = -1;
    args.window_size_right = -1;
    args.mask_type = 0;
    args.min_seqlen_q = seqlen_q;
    
    // Dropout settings (no dropout)
    args.p_drop = 0.0f;
    args.s_randval = false;
    args.drop_seed_offset = std::make_pair(static_cast<uint64_t>(0), static_cast<uint64_t>(0));
    
    // Create stream config
    ck_tile::stream_config stream_cfg{
        nullptr,  // stream (use default)
        true,     // flush L2
        1,        // log_level (print kernel name)
        1,        // warmup iterations
        5         // repeat iterations
    };
    
    std::cout << "\n=== Launching kernel ===" << std::endl;
    
    // Define the trait type for this kernel
    // This must match exactly with the trait definition in the kernel file
    using fmha_mask = ck_tile::SimplifiedGenericAttentionMask<false>;
    using trait = fmha_fwd_traits_<
        128, FmhaFwdFp16, false, 64, 64, 32, 128, 32, 128, true,
        ck_tile::BlockFmhaPipelineEnum::QRKSVS, false, fmha_mask,
        ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, true,
        ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, false, false, false, false, false, false
    >;
    
    // Launch the kernel
    float elapsed_ms = fmha_fwd_<trait, ck_tile::gfx11_t>(stream_cfg, args);
    
    std::cout << "\n=== Kernel execution completed ===" << std::endl;
    std::cout << "Average execution time: " << elapsed_ms << " ms" << std::endl;
    
    // Copy output back to host
    std::cout << "\nCopying output back to host..." << std::endl;
    HIP_CHECK(hipMemcpy(h_o.data(), d_o, o_size * sizeof(ck_tile::half_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(h_lse.data(), d_lse, lse_size * sizeof(float), hipMemcpyDeviceToHost));
    
    // Print some output samples
    std::cout << "\nOutput samples (first 10 values):" << std::endl;
    for (int i = 0; i < std::min(10, (int)o_size); i++) {
        std::cout << "  O[" << i << "] = " 
                  << ck_tile::type_convert<float>(h_o[i]) << std::endl;
    }
    
    std::cout << "\nLSE samples (first 10 values):" << std::endl;
    for (int i = 0; i < std::min(10, (int)lse_size); i++) {
        std::cout << "  LSE[" << i << "] = " << h_lse[i] << std::endl;
    }
    
    // Cleanup
    std::cout << "\nCleaning up..." << std::endl;
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_v));
    HIP_CHECK(hipFree(d_o));
    HIP_CHECK(hipFree(d_lse));
    
    std::cout << "\n=== Test completed successfully! ===" << std::endl;
    return 0;
}
