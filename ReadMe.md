# FlashAttention CUDA (Forward Pass) — FP32 + WMMA (Tensor Cores)

This repository contains my CUDA implementation of the **FlashAttention forward pass** algorithm.  
It includes both:
- a **reference FP32 kernel** for correctness verification, and  
- an optimized **FP16 + Tensor Core (WMMA)** kernel for high performance.

Tested on **Tesla T4 (CC 7.5)** via Google Colab with CUDA 12.4.

---

## Overview

FlashAttention improves efficiency by *not materializing the full N×N attention matrix*.  
Instead, it streams over **tiles of K/V**, keeping a numerically-stable running softmax per row.

Each block:
1. Loads a tile of **K** and **V** into shared memory.  
2. Computes partial logits `Q_tile × K_tileᵀ` using Tensor Cores.  
3. Updates per-row softmax statistics `(m_i, l_i)` for numerical stability.  
4. Accumulates partial outputs into `O_tile`.  
5. Moves to the next tile — never storing the full `QKᵀ`.

---

## Architecture Highlights

| Feature | Description |
|----------|-------------|
| **Tiling** | `Q_tile` (32 rows) × `K_tile` (64 rows) reused from shared memory |
| **Softmax** | Streaming softmax with `(m_i, l_i)` per row |
| **Tensor Cores** | WMMA 16×16 matmul blocks on FP16 inputs with FP32 accumulation |
| **Threads/block** | `dim3(16, 32)` → 512 threads per block |
| **Shared Memory** | Holds `K_tile`, `V_tile`, and partial `O_tile` |
| **Scalability** | Handles variable sequence lengths, multiple heads, causal/non-causal modes |

---
## About Repo
This repo includes two independent implementations inside flash_attn_wmma_clean.cu:

**CPU Reference** (float32, simple & clear)
- Function: flash_attn_cpu(...)
- Purpose: numerically stable baseline (softmax(QKᵀ/√D) V) used to validate GPU results.
- FP32 CUDA Baseline (no WMMA / Tensor Cores)

**Kernel** flash_attn_wmma_kernel(...)
- Uses FP16 inputs (Q/K/V) and FP32 accumulation with WMMA (16×16 tiles).
- Implements FlashAttention’s tiling (Q: 32 rows; K/V: 64 rows), streaming-softmax with running (m_i, l_i), and shared-memory reuse.
- This is the high-performance path.

- The main() test harness constructs FP16-quantized copies of the inputs so CPU and WMMA both consume equivalently quantized values for fair comparisons, then runs both GPU paths and compares to CPU.

##  How to Build and Run (on Linux / Colab)

```bash
# Compile
!nvcc -O3 -std=c++17 flash_attn_wmma_Sreehari.cu -o flash_attn_wmma_Sreehari \
  -gencode arch=compute_75,code=sm_75

# Run tests
./flash_attn_wmma_Sreehari

# Expected output
GPU: Tesla T4  cc 75
[tiny] B=1 H=1 N=16 D=32 causal=0  max_abs=4.47035e-08  max_rel=1.11759e-05  chk_cpu=-1.06567  chk_gpu=-1.06567
[small] B=1 H=2 N=64 D=64 causal=0  max_abs=0.00959685  max_rel=4.13315  chk_cpu=-35.7277  chk_gpu=-35.2897
[med] B=2 H=4 N=128 D=64 causal=0  max_abs=0.00870838  max_rel=4.9702  chk_cpu=-78.9735  chk_gpu=-77.5331
[med_causal] B=1 H=2 N=128 D=64 causal=1  max_abs=0.00997415  max_rel=4.59757  chk_cpu=-116.76  chk_gpu=-116.465
[big] B=1 H=2 N=256 D=64 causal=0  max_abs=0.00365778  max_rel=2.58746  chk_cpu=-128.161  chk_gpu=-126.607

