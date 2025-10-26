// FlashAttention (forward) – FP32 baseline + WMMA (Tensor Cores)
// - Streaming softmax (stable): running (m_i, l_i) per row across K/V tiles
// - WMMA path uses FP16 inputs and FP32 accumulation
// - grid.z = B*H (batch × head), grid.y tiles sequence rows, grid.x = 1 (stream K/V)
// - Tested on Tesla T4 (SM 7.5)

#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda.h>
#include <mma.h>

using namespace nvcuda;

// ----------------------- utilities -----------------------

#define CHECK_CUDA(expr) do {                               \
  cudaError_t _e = (expr);                                  \
  if (_e != cudaSuccess) {                                  \
    fprintf(stderr, "CUDA error %s at %s:%d\n",             \
            cudaGetErrorString(_e), __FILE__, __LINE__);    \
    return 1;                                               \
  }                                                         \
} while(0)

// deterministic RNG
static inline void fill_random(std::vector<float>& v, unsigned seed=0) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> U(-0.5f, 0.5f);
  for (auto& x : v) x = U(rng);
}

// ----------------------- CPU reference -----------------------
// Softmax(QK^T / sqrt(D)) V, per (B,H), causal optional.
// Inputs: float. Simple O(N^2 D) for clarity/correctness.
static void flash_attn_cpu(
    const float* Q, const float* K, const float* V,
    float* O, int B, int H, int N, int D, int Dv, bool causal)
{
  const float scale = 1.0f / std::sqrt((float)D);
  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < H; ++h) {
      const float* Qbh = Q + (size_t)(b*H + h)*N*D;
      const float* Kbh = K + (size_t)(b*H + h)*N*D;
      const float* Vbh = V + (size_t)(b*H + h)*N*Dv;
      float*       Obh = O + (size_t)(b*H + h)*N*Dv;

      // for each query row i
      for (int i = 0; i < N; ++i) {
        // 1) scores[i, j]
        std::vector<float> row(N);
        float max_s = -INFINITY;
        for (int j = 0; j < N; ++j) {
          float s = 0.f;
          if (!causal || j <= i) {
            const float* qi = &Qbh[i*D];
            const float* kj = &Kbh[j*D];
            for (int d = 0; d < D; ++d) s += qi[d] * kj[d];
            s *= scale;
          } else {
            s = -INFINITY;
          }
          row[j] = s;
          max_s = std::max(max_s, s);
        }
        // 2) softmax
        double denom = 0.0;
        for (int j = 0; j < N; ++j) {
          float e = (row[j] == -INFINITY) ? 0.f : std::exp(row[j] - max_s);
          row[j] = e;
          denom += e;
        }
        float inv = denom > 0.0 ? (float)(1.0 / denom) : 0.f;
        for (int j = 0; j < N; ++j) row[j] *= inv;

        // 3) O[i] = sum_j row[j] * V[j]
        float* out = &Obh[i*Dv];
        for (int dv = 0; dv < Dv; ++dv) out[dv] = 0.f;
        for (int j = 0; j < N; ++j) {
          const float w = row[j];
          const float* vj = &Vbh[j*Dv];
          for (int dv = 0; dv < Dv; ++dv) out[dv] += w * vj[dv];
        }
      }
    }
  }
}

// ----------------------- FP32 baseline kernel -----------------------
// Each block computes one query row (grid.x = N) for one (B,H) (grid.z = B*H).
// Shared memory holds: s_scores[N], s_exp[N]
__global__ void flash_attn_fp32_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, int D, int Dv, bool causal)
{
  const int bh = blockIdx.z;                 // which (B,H)
  const int qi = blockIdx.x;                 // which query row
  if (qi >= N) return;

  const float* Qbh = Q + (size_t)bh*N*D;
  const float* Kbh = K + (size_t)bh*N*D;
  const float* Vbh = V + (size_t)bh*N*Dv;
  float*       Obh = O + (size_t)bh*N*Dv;

  extern __shared__ float s_mem[];
  float* s_scores = s_mem;            // size N
  float* s_exp    = s_mem + N;        // size N

  // compute scores[qi, j]
  const float scale = 1.f / sqrtf((float)D);
  const int tx = threadIdx.x;

  for (int j = tx; j < N; j += blockDim.x) {
    float s = 0.f;
    if (!causal || j <= qi) {
      const float* qi_ptr = &Qbh[qi*D];
      const float* kj_ptr = &Kbh[j*D];
      for (int d = 0; d < D; ++d) s += qi_ptr[d] * kj_ptr[d];
      s *= scale;
    } else {
      s = -INFINITY;
    }
    s_scores[j] = s;
  }
  __syncthreads();

  // row-wise max
  float m = -INFINITY;
  for (int j = tx; j < N; j += blockDim.x) m = fmaxf(m, s_scores[j]);
  __shared__ float s_max;
  if (tx == 0) s_max = -INFINITY;
  __syncthreads();
  atomicMax((int*)&s_max, __float_as_int(m));
  __syncthreads();
  m = s_max;

  // softmax numerators
  //double denom = 0.0;
  for (int j = tx; j < N; j += blockDim.x) {
    float e = (s_scores[j] == -INFINITY) ? 0.f : expf(s_scores[j] - m);
    s_exp[j] = e;
  }
  __syncthreads();

  // reduce denom on one thread (simple; N<=few hundreds in tests)
  if (tx == 0) {
    double sum = 0.0;
    for (int j = 0; j < N; ++j) sum += s_exp[j];
    s_max = (float)sum; // reuse s_max as scratch for denom
  }
  __syncthreads();
  float inv = s_max > 0.f ? 1.f / s_max : 0.f;

  // O[qi] = sum_j softmax * V[j]
  for (int dv = tx; dv < Dv; dv += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < N; ++j)
      acc += s_exp[j] * inv * Vbh[j*Dv + dv];
    Obh[qi*Dv + dv] = acc;
  }
}

// ----------------------- WMMA kernel (Tensor Cores) -----------------------
// Block processes a 32-row Q tile (WMMA_ROWS=32). It streams over K/V tiles.
// Shared memory:
//   s_K (BK×D) in __half, s_V (BK×Dv) in __half, s_O (32×Dv) in float
// Per-row running stats across tiles: s_m_i[32], s_l_i[32]
static constexpr int WMMA_ROWS = 32;   // Q rows per block
static constexpr int BK        = 64;   // K/V rows per tile (must be multiple of 16)

__global__ void flash_attn_wmma_kernel(
    const __half* __restrict__ Q,  // [B*H, N, D]
    const __half* __restrict__ K,  // [B*H, N, D]
    const __half* __restrict__ V,  // [B*H, N, Dv]
    float* __restrict__ O,         // [B*H, N, Dv]
    int N, int D, int Dv, bool causal)
{
  if (D % 16 != 0) return; // WMMA requires D multiple of 16

  const int bh  = blockIdx.z;             // which (B,H)
  const int qtb = blockIdx.y;             // which 32-row tile of queries
  const int q0  = qtb * WMMA_ROWS;
  const int tx  = threadIdx.x;            // 0..15
  const int ty  = threadIdx.y;            // 0..31
  const int q_row = q0 + ty;
  if (q0 >= N) return;

  const __half* Qbh = Q + (size_t)bh*N*D;
  const __half* Kbh = K + (size_t)bh*N*D;
  const __half* Vbh = V + (size_t)bh*N*Dv;
  float*       Obh  = O + (size_t)bh*N*Dv;

  extern __shared__ __half s_tiles[];
  __half* s_K = s_tiles;                 // BK*D
  __half* s_V = s_K + (size_t)BK * D;    // BK*Dv
  float*  s_O = (float*)(s_V + (size_t)BK * Dv); // WMMA_ROWS*Dv

  __shared__ float s_m_i[WMMA_ROWS];     // running row max across tiles
  __shared__ float s_l_i[WMMA_ROWS];     // running row denom across tiles
  __shared__ float s_m_t[WMMA_ROWS];     // tile local max
  __shared__ float s_l_t[WMMA_ROWS];     // tile local denom

  // init running stats and local output buffer
  if (tx == 0) { s_m_i[ty] = -INFINITY; s_l_i[ty] = 0.f; }
  for (int dv = tx; dv < Dv; dv += blockDim.x) s_O[ty*Dv + dv] = 0.f;
  __syncthreads();

  const float scale = 1.f / sqrtf((float)D);
  const int num_k_tiles = (N + BK - 1) / BK;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int k0 = kt * BK;
    const int rows_this_tile = min(BK, N - k0);

    // load K/V tile to shared
    for (int r = ty; r < rows_this_tile; r += blockDim.y) {
      const __half* k_src = &Kbh[(k0 + r)*D];
      for (int d0 = tx; d0 < D;  d0 += blockDim.x) s_K[r*D  + d0] = k_src[d0];

      const __half* v_src = &Vbh[(k0 + r)*Dv];
      for (int d0 = tx; d0 < Dv; d0 += blockDim.x) s_V[r*Dv + d0] = v_src[d0];
    }
    __syncthreads();

    // reset tile stats and local s_O
    if (tx == 0) { s_m_t[ty] = -INFINITY; s_l_t[ty] = 0.f; }
    for (int dv = tx; dv < Dv; dv += blockDim.x) s_O[ty*Dv + dv] = 0.f;
    __syncthreads();

    // ---- WMMA accumulate: Q(32×D) × K_tile(D×rows_this_tile) → logits(32×rows_this_tile)
    // We break 32 rows into two 16-row fragments (lo: rows 0..15, hi: rows 16..31).
    __shared__ float s_logits_lo[16*16]; // row-major dump for per-row reads
    __shared__ float s_logits_hi[16*16];

    for (int kk = 0; kk < rows_this_tile; kk += 16) {
      const int cols = min(16, rows_this_tile - kk);

      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_lo, acc_hi;
      wmma::fill_fragment(acc_lo, 0.f);
      wmma::fill_fragment(acc_hi, 0.f);

      for (int d0 = 0; d0 < D; d0 += 16) {
        // A: Q subtiles (row-major)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_lo, a_hi;
        // B: K subtile from shared (col-major)
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;

        // rows 0..15
        wmma::load_matrix_sync(a_lo, &Qbh[(size_t)(q0 + 0)*D + d0], D);
        // rows 16..31 (if valid)
        if (q0 + 16 < N) {
          wmma::load_matrix_sync(a_hi, &Qbh[(size_t)(q0 + 16)*D + d0], D);
        }

        // K tile (col-major view for WMMA)
        wmma::load_matrix_sync(b_frag, &s_K[(size_t)kk*D + d0], D);

        // tensor core MAC
        wmma::mma_sync(acc_lo, a_lo, b_frag, acc_lo);
        if (q0 + 16 < N) wmma::mma_sync(acc_hi, a_hi, b_frag, acc_hi);
      }

      // dump accumulators so each row thread can read its row’s logits
      wmma::store_matrix_sync(s_logits_lo, acc_lo, 16, wmma::mem_row_major);
      if (q0 + 16 < N) wmma::store_matrix_sync(s_logits_hi, acc_hi, 16, wmma::mem_row_major);
      __syncthreads();

      // update per-row tile max s_m_t
      for (int r = ty; r < WMMA_ROWS; r += blockDim.y) {
        const int gq = q0 + r;
        if (gq >= N) continue;
        float m = s_m_t[r];
        for (int c = 0; c < cols; ++c) {
          const int gk = k0 + kk + c;
          float s = (r < 16 ? s_logits_lo[r*16 + c] : s_logits_hi[(r-16)*16 + c]) * scale;
          if (causal && gk > gq) s = -INFINITY;
          m = fmaxf(m, s);
        }
        s_m_t[r] = m;
      }
      __syncthreads();

      // accumulate per-row tile denom s_l_t and partial output s_O
      for (int r = ty; r < WMMA_ROWS; r += blockDim.y) {
        const int gq = q0 + r;
        if (gq >= N) continue;
        const float m = s_m_t[r];
        double tile_denom = 0.0;

        for (int c = 0; c < cols; ++c) {
          const int gk = k0 + kk + c;
          float s = (r < 16 ? s_logits_lo[r*16 + c] : s_logits_hi[(r-16)*16 + c]) * scale;
          if (causal && gk > gq) s = -INFINITY;
          const float w = (s == -INFINITY) ? 0.f : expf(s - m);
          tile_denom += w;

          const __half* vj = &s_V[(size_t)(gk - k0)*Dv];
          for (int dv = tx; dv < Dv; dv += blockDim.x)
            s_O[r*Dv + dv] += w * __half2float(vj[dv]);
        }
        s_l_t[r] += (float)tile_denom;
      }
      __syncthreads();
    } // end wmma over kk

    // normalize tile output by tile denom
    for (int r = ty; r < WMMA_ROWS; r += blockDim.y) {
      const int gq = q0 + r; if (gq >= N) continue;
      const float inv = (s_l_t[r] > 0.f) ? (1.f / s_l_t[r]) : 0.f;
      for (int dv = tx; dv < Dv; dv += blockDim.x)
        s_O[r*Dv + dv] *= inv;
    }
    __syncthreads();

    // merge this tile into running (m_i, l_i) and O
    for (int r = ty; r < WMMA_ROWS; r += blockDim.y) {
      const int gq = q0 + r; if (gq >= N) continue;

      const float mi = s_m_i[r], li = s_l_i[r];
      const float mt = s_m_t[r], lt = s_l_t[r];
      const float mnew = fmaxf(mi, mt);

      const float alpha = (li > 0.f) ? expf(mi - mnew) : 0.f;
      const float beta  = (lt > 0.f) ? (expf(mt - mnew) * lt) : 0.f;

      float* out = &Obh[gq*Dv];
      for (int dv = tx; dv < Dv; dv += blockDim.x)
        out[dv] = alpha * out[dv] + beta * s_O[r*Dv + dv];

      s_l_i[r] = alpha * li + beta;
      s_m_i[r] = mnew;

      // reset tile buffers for next K tile
      for (int dv = tx; dv < Dv; dv += blockDim.x)
        s_O[r*Dv + dv] = 0.f;
      s_l_t[r] = 0.f;
      s_m_t[r] = -INFINITY;
    }
    __syncthreads();
  } // end loop over K/V tiles

  // final per-row normalization by running denom
  if (q_row < N) {
    const float inv = (s_l_i[ty] > 1e-8f) ? (1.f / s_l_i[ty]) : 0.f;
    float* out = &Obh[q_row*Dv];
    for (int dv = tx; dv < Dv; dv += blockDim.x) out[dv] *= inv;
  }
}

// ----------------------- test driver (main) -----------------------

int main() {
  cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
  printf("GPU: %s  cc %d%d\n", prop.name, prop.major, prop.minor);

  struct Test { int B,H,N,D; bool causal; const char* name; };
  std::vector<Test> tests = {
    {1,1, 16, 32,false,"tiny"},
    {1,2, 64, 64,false,"small"},
    {2,4,128, 64,false,"med"},
    {1,2,128, 64,true, "med_causal"},
    {1,2,256, 64,false,"big"}
  };

  for (const auto& t : tests) {
    const int B=t.B, H=t.H, N=t.N, D=t.D, Dv=D; const bool causal=t.causal;
    const size_t BH = (size_t)B * H;
    const size_t szQK = BH * N * D;
    const size_t szV  = BH * N * Dv;
    const size_t szO  = BH * N * Dv;

    // host buffers
    std::vector<float> Q(szQK), K(szQK), V(szV), O_cpu(szO), O_gpu(szO);
    fill_random(Q, 0); fill_random(K, 1); fill_random(V, 2);

    // build "fair" CPU reference on half-quantized inputs
    std::vector<__half> Qh(szQK), Kh(szQK), Vh(szV);
    for (size_t i=0;i<szQK;i++) Qh[i] = __float2half(Q[i]);
    for (size_t i=0;i<szQK;i++) Kh[i] = __float2half(K[i]);
    for (size_t i=0;i<szV; i++) Vh[i] = __float2half(V[i]);

    std::vector<float> Q_ref(szQK), K_ref(szQK), V_ref(szV);
    for (size_t i=0;i<szQK;i++) Q_ref[i] = __half2float(Qh[i]);
    for (size_t i=0;i<szQK;i++) K_ref[i] = __half2float(Kh[i]);
    for (size_t i=0;i<szV; i++) V_ref[i] = __half2float(Vh[i]);

    flash_attn_cpu(Q_ref.data(), K_ref.data(), V_ref.data(),
                   O_cpu.data(), B, H, N, D, Dv, causal);

    // device buffers
    float *dQ=nullptr, *dK=nullptr, *dV=nullptr, *dO=nullptr;
    __half *dQh=nullptr, *dKh=nullptr, *dVh=nullptr;

    CHECK_CUDA(cudaMalloc(&dQ,  szQK*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dK,  szQK*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dV,  szV *sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dO,  szO *sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dQh, szQK*sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&dKh, szQK*sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&dVh, szV *sizeof(__half)));

    CHECK_CUDA(cudaMemcpy(dQ,  Q.data(),  szQK*sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dK,  K.data(),  szQK*sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dV,  V.data(),  szV *sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dQh, Qh.data(), szQK*sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dKh, Kh.data(), szQK*sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dVh, Vh.data(), szV *sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(dO, 0, szO*sizeof(float)));

    // --- FP32 baseline (optional timing/reference on GPU) ---
    {
      dim3 grid_fp32(N, 1, BH);
      int threads = 128;
      if (threads > N) threads = (N >= 64 ? 64 : 32);
      if (threads < 32) threads = 32;
      dim3 block_fp32(threads);
      size_t smem_fp32 = (size_t)2 * N * sizeof(float); // scores + exp
      flash_attn_fp32_kernel<<<grid_fp32, block_fp32, smem_fp32>>>(dQ, dK, dV, dO, N, D, Dv, causal);
      CHECK_CUDA(cudaDeviceSynchronize());
    }

    // --- WMMA (Tensor Core) forward w/ FP16 inputs ---
    {
      dim3 block_wmma(16, 32, 1);                      // 512 threads/block
      dim3 grid_wmma(1, (N + WMMA_ROWS - 1)/WMMA_ROWS, BH);
      size_t smem_bytes =
            (size_t)BK * D   * sizeof(__half)          // s_K
          + (size_t)BK * Dv  * sizeof(__half)          // s_V
          + (size_t)WMMA_ROWS * Dv * sizeof(float);    // s_O
      CHECK_CUDA(cudaMemset(dO, 0, szO*sizeof(float)));
      flash_attn_wmma_kernel<<<grid_wmma, block_wmma, smem_bytes>>>(dQh, dKh, dVh, dO, N, D, Dv, causal);
      CHECK_CUDA(cudaDeviceSynchronize());
    }

    // compare GPU WMMA vs CPU reference (built on quantized inputs)
    CHECK_CUDA(cudaMemcpy(O_gpu.data(), dO, szO*sizeof(float), cudaMemcpyDeviceToHost));

    float max_abs = 0.f, max_rel = 0.f;
    double sum_cpu = 0.0, sum_gpu = 0.0;
    for (size_t i=0;i<szO;i++) {
      float a = O_cpu[i], b = O_gpu[i];
      float ad = fabsf(a - b);
      float denom = fmaxf(fabsf(a), 1e-3f); // avoid tiny numbers blowing up rel err
      float rd = ad / denom;
      if (ad > max_abs) max_abs = ad;
      if (rd > max_rel) max_rel = rd;
      sum_cpu += a; sum_gpu += b;
    }
    printf("[%s] B=%d H=%d N=%d D=%d causal=%d  max_abs=%g  max_rel=%g  chk_cpu=%g  chk_gpu=%g\n",
           t.name, B, H, N, D, (int)causal, max_abs, max_rel, (float)sum_cpu, (float)sum_gpu);

    cudaFree(dQ);  cudaFree(dK);  cudaFree(dV);  cudaFree(dO);
    cudaFree(dQh); cudaFree(dKh); cudaFree(dVh);
  }

  return 0;
}
