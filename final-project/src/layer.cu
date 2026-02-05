#include "layer.h"
#include "config.h"
#include <iostream>
#include <sstream>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <mpi.h>


// ============================================================================
// Layer Implementations - Small building blocks
// ============================================================================

namespace tensor_ops{

// Matrix operations
void matmul(const Tensor& a, const Tensor& b, Tensor& c) {
    // a: (m, k), b: (k, n), c: (m, n)
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(1);
    
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (size_t p = 0; p < k; p++) {
                sum += a.at(i, p) * b.at(p, j);
            }
            c.at(i, j) = sum;
        }
    }
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c) {
    // a: (m, k), b: (n, k), c: (m, n)  [c = a @ b^T]
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(0);
    
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (size_t p = 0; p < k; p++) {
                sum += a.at(i, p) * b.at(j, p);
            }
            c.at(i, j) = sum;
        }
    }
}

// Element-wise operations
void add(const Tensor& a, const Tensor& b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] + b[i];
    }
}

void add_scalar(const Tensor& a, float b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] + b;
    }
}

void mul(const Tensor& a, const Tensor& b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] * b[i];
    }
}

void mul_scalar(const Tensor& a, float b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] * b;
    }
}

// Activation functions
void sigmoid(const Tensor& x, Tensor& y) {
    #pragma omp parallel for
    for (size_t i = 0; i < x.size(); i++) {
        y[i] = 1.0f / (1.0f + std::exp(-x[i]));
    }
}

void silu(const Tensor& x, Tensor& y) {
    #pragma omp parallel for
    for (size_t i = 0; i < x.size(); i++) {
        y[i] = x[i] / (1.0f + std::exp(-x[i]));
    }
}

void softmax(const Tensor& x, Tensor& y, int dim) {
    // For simplicity, assume dim=-1 (last dimension)
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t inner_size = x.size(-1);
    
    #pragma omp parallel for
    for (size_t i = 0; i < outer_size; i++) {
        // Find max for numerical stability
        float max_val = x[i * inner_size];
        for (size_t j = 1; j < inner_size; j++) {
            max_val = std::max(max_val, x[i * inner_size + j]);
        }
        
        // Compute exp and sum
        float sum = 0.0f;
        for (size_t j = 0; j < inner_size; j++) {
            y[i * inner_size + j] = std::exp(x[i * inner_size + j] - max_val);
            sum += y[i * inner_size + j];
        }
        
        // Normalize
        for (size_t j = 0; j < inner_size; j++) {
            y[i * inner_size + j] /= sum;
        }
    }
}

// Normalization
void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y) {
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t hidden_size = x.size(-1);
    
    #pragma omp parallel for
    for (size_t i = 0; i < outer_size; i++) {
        // Compute RMS
        float sum_sq = 0.0f;
        for (size_t j = 0; j < hidden_size; j++) {
            float val = x[i * hidden_size + j];
            sum_sq += val * val;
        }
        float rms = std::sqrt(sum_sq / hidden_size + eps);
        
        // Normalize and scale
        for (size_t j = 0; j < hidden_size; j++) {
            y[i * hidden_size + j] = (x[i * hidden_size + j] / rms) * weight[j];
        }
    }
}

// RoPE operations
void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta,
                             Tensor& cos, Tensor& sin) {
    // Compute frequency bands
    std::vector<float> inv_freq(head_dim / 2);
    for (size_t i = 0; i < head_dim / 2; i++) {
        inv_freq[i] = 1.0f / std::pow(theta, (float)(2 * i) / head_dim);
    }
    
    // Compute cos and sin for each position
    #pragma omp parallel for
    for (size_t pos = 0; pos < max_seq_len; pos++) {
        for (size_t i = 0; i < head_dim / 2; i++) {
            float angle = pos * inv_freq[i];
            cos.at(pos, i) = std::cos(angle);
            cos.at(pos, i + head_dim / 2) = std::cos(angle);
            sin.at(pos, i) = std::sin(angle);
            sin.at(pos, i + head_dim / 2) = std::sin(angle);
        }
    }
}

void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin) {
    // q: (batch, num_q_heads, seq_len, head_dim)
    // k: (batch, num_kv_heads, seq_len, head_dim)
    // cos, sin: (seq_len, head_dim)
    // 
    // Apply rotation: q_embed = (q * cos) + (rotate_half(q) * sin)
    // rotate_half: concat([-x2, x1]) where x1=x[..., :head_dim/2], x2=x[..., head_dim/2:]
    
    size_t batch = q.size(0);
    size_t num_q_heads = q.size(1);
    size_t num_kv_heads = k.size(1);
    size_t seq_len = q.size(2);
    size_t head_dim = q.size(3);
    size_t half_dim = head_dim / 2;
    
    // Rotate q
    #pragma omp parallel for collapse(4)
    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < num_q_heads; h++) {
            for (size_t s = 0; s < seq_len; s++) {
                for (size_t d = 0; d < half_dim; d++) {
                    float q1 = q.at(b, h, s, d);                  // first half
                    float q2 = q.at(b, h, s, d + half_dim);       // second half
                    
                    // q_rotated = q * cos + rotate_half(q) * sin
                    // rotate_half(q) = [-q2, q1]
                    q.at(b, h, s, d) = q1 * cos.at(s, d) + (-q2) * sin.at(s, d);
                    q.at(b, h, s, d + half_dim) = q2 * cos.at(s, d + half_dim) + q1 * sin.at(s, d + half_dim);
                }
            }
        }
    }
    
    // Rotate k (separate loop with correct num_kv_heads)
    #pragma omp parallel for collapse(4)
    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < num_kv_heads; h++) {
            for (size_t s = 0; s < seq_len; s++) {
                for (size_t d = 0; d < half_dim; d++) {
                    float k1 = k.at(b, h, s, d);
                    float k2 = k.at(b, h, s, d + half_dim);
                    
                    k.at(b, h, s, d) = k1 * cos.at(s, d) + (-k2) * sin.at(s, d);
                    k.at(b, h, s, d + half_dim) = k2 * cos.at(s, d + half_dim) + k1 * sin.at(s, d + half_dim);
                }
            }
        }
    }
}

// Grouped Query Attention operations
void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y) {
    if (n_rep == 1) {
        std::memcpy(y.data(), x.data(), x.size() * sizeof(float));
        return;
    }
    
    // x: (batch, num_kv_heads, seq_len, head_dim)
    // y: (batch, num_kv_heads * n_rep, seq_len, head_dim)
    size_t batch = x.size(0);
    size_t num_kv_heads = x.size(1);
    size_t seq_len = x.size(2);
    size_t head_dim = x.size(3);
    
    #pragma omp parallel for collapse(4)
    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < num_kv_heads; h++) {
            for (size_t r = 0; r < n_rep; r++) {
                for (size_t s = 0; s < seq_len; s++) {
                    size_t out_h = h * n_rep + r;
                    for (size_t d = 0; d < head_dim; d++) {
                        y.at(b, out_h, s, d) = x.at(b, h, s, d);
                    }
                }
            }
        }
    }
}

// Convolution operations
void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y) {
    // x: (batch, channels, seq_len) - Conv1d format
    // weight: (channels, 1, kernel_size) - grouped conv weights
    // bias: (channels) [optional]
    // y: (batch, channels, seq_len)
    
    size_t batch = x.size(0);
    size_t channels = x.size(1);
    size_t seq_len = x.size(2);
    size_t kernel_size = weight.size(2);
    
    // Allocate y if needed
    if (y.size() == 0) {
        y = Tensor({batch, channels, seq_len});
    }
    y.zero();
    
    #pragma omp parallel for collapse(3)
    for (size_t b = 0; b < batch; b++) {
        for (size_t c = 0; c < channels; c++) {
            for (size_t s = 0; s < seq_len; s++) {
                float sum = 0.0f;
                for (size_t k = 0; k < kernel_size; k++) {
                    int input_pos = (int)s - ((int)kernel_size - 1) + (int)k;
                    if (input_pos >= 0) {
                        sum += x.at(b, c, input_pos) * weight.at(c, 0, k);
                    }
                }
                if (bias != nullptr) {
                    sum += (*bias)[c];
                }
                y.at(b, c, s) = sum;
            }
        }
    }
}
} // namespace tensor_ops



//// Kernel /////


/////////////////////////////////////////////////////////////////////////////


#define BLOCK_WIDTH 16
#define WPT 4
#define RTS (BLOCK_WIDTH/WPT)
#define CEIL_DIV(M, N) ((M) + (N)-1) / (N)

__global__ void add_kernel(
  const float *x_in,
  const float *y_in,
  float *z_out,
  int n 
){
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if(i >= n) return;

  z_out[i] = x_in[i] + y_in[i];
}

__global__ void mul_kernel(
  const float *x_in,
  const float *y_in,
  float *z_out,
  int n 
){
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if(i >= n) return;

  z_out[i] = x_in[i] * y_in[i];
}

__global__ void silu_kernel(const float *x_in, float *y_out, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if(i >= n) return;

  y_out[i] = x_in[i] / (1.0f + exp(-x_in[i]));
}

const int WARPSIZE = 32;

template <int BM,int BN,int BK,int WM,int WN,int WNITER,int TM,int TN,int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS)
matmul_transposed_kernel(const float *__restrict__ A,
                         const float *__restrict__ B, // stored as [N x K]
                         float *__restrict__ C,
                         int M,int N,int K,float scale) {

  const uint tileRow = blockIdx.y;
  const uint tileCol = blockIdx.x;

  const uint warpIdx = threadIdx.x / WARPSIZE;
  const uint warpCol = warpIdx % (BN / WN);
  const uint warpRow = warpIdx / (BN / WN);

  constexpr uint WMITER = (WM * WN) / (WARPSIZE * TM * TN * WNITER);
  constexpr uint WSUBM  = WM / WMITER;
  constexpr uint WSUBN  = WN / WNITER;

  const uint lane        = threadIdx.x % WARPSIZE;
  const uint threadColInWarp = lane % (WSUBN / TN);
  const uint threadRowInWarp = lane / (WSUBN / TN);

  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[WMITER * TM * WNITER * TN] = {0.f};
  float regM[WMITER * TM];
  float regN[WNITER * TN];

  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColA = threadIdx.x % (BK / 4);
  constexpr uint rowStrideA = (NUM_THREADS * 4) / BK;

  static_assert(BK % 4 == 0, "BK must be divisible by 4 for vectorized loads");
  constexpr uint BK_VEC = BK / 4;

  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {

    // Load A tile (same as hw6)
    for (uint offset = 0; offset + rowStrideA <= BM; offset += rowStrideA) {
      uint rowInTile = innerRowA + offset;
      uint colInTile = innerColA * 4;

      uint globalRow = tileRow * BM + rowInTile;
      uint globalCol = bkIdx + colInTile;

      float4 tmp = {0.f,0.f,0.f,0.f};
      bool validRow = (globalRow < M);

      if (validRow && globalCol + 3 < K) {
        tmp = reinterpret_cast<const float4*>(
                &A[globalRow * K + globalCol])[0];
      } else if (validRow) {
        if (globalCol + 0 < K) tmp.x = A[globalRow * K + globalCol + 0];
        if (globalCol + 1 < K) tmp.y = A[globalRow * K + globalCol + 1];
        if (globalCol + 2 < K) tmp.z = A[globalRow * K + globalCol + 2];
        if (globalCol + 3 < K) tmp.w = A[globalRow * K + globalCol + 3];
      }

      As[(colInTile + 0) * BM + rowInTile] = tmp.x;
      As[(colInTile + 1) * BM + rowInTile] = tmp.y;
      As[(colInTile + 2) * BM + rowInTile] = tmp.z;
      As[(colInTile + 3) * BM + rowInTile] = tmp.w;
    }

    // Load B tile (B stored as [N x K]) using coalesced reads along K dimension.
    const uint totalVec = BN * BK_VEC;
    for (uint vecIdx = threadIdx.x; vecIdx < totalVec; vecIdx += NUM_THREADS) {
      uint nInTile = vecIdx / BK_VEC;      // column within BN
      uint kVec = vecIdx % BK_VEC;         // vector (4 elements) along BK

      uint globalN = tileCol * BN + nInTile;
      uint globalK = bkIdx + kVec * 4;

      float4 tmp = {0.f, 0.f, 0.f, 0.f};
      if (globalN < N && globalK < K) {
        const float* src = &B[globalN * K + globalK];
        if (globalK + 3 < K) {
          tmp = reinterpret_cast<const float4*>(src)[0];
        } else {
          if (globalK + 0 < K) tmp.x = src[0];
          if (globalK + 1 < K) tmp.y = src[1];
          if (globalK + 2 < K) tmp.z = src[2];
          if (globalK + 3 < K) tmp.w = src[3];
        }
      }

      uint baseRow = kVec * 4;
      Bs[(baseRow + 0) * BN + nInTile] = tmp.x;
      Bs[(baseRow + 1) * BN + nInTile] = tmp.y;
      Bs[(baseRow + 2) * BN + nInTile] = tmp.z;
      Bs[(baseRow + 3) * BN + nInTile] = tmp.w;
    }

    __syncthreads();

    // Compute phase identical to hw6 (uses As/Bs)
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx)
        for (uint i = 0; i < TM; ++i)
          regM[wSubRowIdx * TM + i] =
            As[dotIdx * BM + warpRow * WM + wSubRowIdx * WSUBM +
               threadRowInWarp * TM + i];

      for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx)
        for (uint i = 0; i < TN; ++i)
          regN[wSubColIdx * TN + i] =
            Bs[dotIdx * BN + warpCol * WN + wSubColIdx * WSUBN +
               threadColInWarp * TN + i];

      for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx)
        for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx)
          for (uint resIdxM = 0; resIdxM < TM; ++resIdxM)
            for (uint resIdxN = 0; resIdxN < TN; ++resIdxN)
              threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) +
                            (wSubColIdx * TN) + resIdxN] +=
                regM[wSubRowIdx * TM + resIdxM] *
                regN[wSubColIdx * TN + resIdxN];
    }
    __syncthreads();
  }

  // Writeback (same as hw6 but multiply by `scale`)
  for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx)
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx)
      for (uint resIdxM = 0; resIdxM < TM; ++resIdxM)
        for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4) {
          uint rowInBlock = warpRow * WM + wSubRowIdx * WSUBM +
                            threadRowInWarp * TM + resIdxM;
          uint colInBlock = warpCol * WN + wSubColIdx * WSUBN +
                            threadColInWarp * TN + resIdxN;

          uint globalRow = tileRow * BM + rowInBlock;
          uint globalCol = tileCol * BN + colInBlock;

          int idx =
            (wSubRowIdx * TM + resIdxM) * (WNITER * TN) + (wSubColIdx * TN) + resIdxN;

          float4 tmpValue;
          tmpValue.x = scale * threadResults[idx + 0];
          tmpValue.y = scale * threadResults[idx + 1];
          tmpValue.z = scale * threadResults[idx + 2];
          tmpValue.w = scale * threadResults[idx + 3];

          if (globalRow < M) {
            float* outRow = &C[globalRow * N + globalCol];
            if (globalCol + 3 < N) {
              reinterpret_cast<float4*>(outRow)[0] = tmpValue;
            } else {
              if (globalCol + 0 < N) outRow[0] = tmpValue.x;
              if (globalCol + 1 < N) outRow[1] = tmpValue.y;
              if (globalCol + 2 < N) outRow[2] = tmpValue.z;
              if (globalCol + 3 < N) outRow[3] = tmpValue.w;
            }
          }
        }
}

constexpr int GEMM_THREADS = 128;
constexpr int GEMM_BM = 128;
constexpr int GEMM_BN = 128;
constexpr int GEMM_BK = 16;
constexpr int GEMM_WM = 64;
constexpr int GEMM_WN = 64;
constexpr int GEMM_WNITER = 4;
constexpr int GEMM_TM = 8;
constexpr int GEMM_TN = 4;

void launch_matmul_transposed(const float* A,const float* B,float* C,
                              int M,int N,int K,float scale,cudaStream_t stream){
  dim3 block(GEMM_THREADS);
  dim3 grid(CEIL_DIV(N,GEMM_BN), CEIL_DIV(M,GEMM_BM));

  matmul_transposed_kernel<GEMM_BM,GEMM_BN,GEMM_BK,
                           GEMM_WM,GEMM_WN,GEMM_WNITER,
                           GEMM_TM,GEMM_TN,GEMM_THREADS>
      <<<grid, block, 0, stream>>>(
          const_cast<float*>(A),
          const_cast<float*>(B),
          C, M, N, K, scale);
}

__global__ void rmsnorm_kernel(
  const float* x, 
  const float* weight, 
  float eps, float* y, 
  int batch, int seq_len, int num_heads, int head_dim
){

  int b = blockIdx.z;
  int s = blockIdx.y;
  int h = blockIdx.x;
  int d = threadIdx.x;
  
  if(b >= batch || s >= seq_len || h >= num_heads || d >= head_dim) return;
  
  int base_idx = b * seq_len * num_heads * head_dim + s * num_heads * head_dim + h * head_dim;

  extern __shared__ float sdata[];

  const float val = x[base_idx + d];
  float sum_sq = val * val;
  sdata[d] = sum_sq;
  __syncthreads();

  // store in sdata[0]
  if (d == 0) {
    float sum = 0.0f;
    for (int i = 0; i < head_dim; i++) {
      sum += sdata[i];
    }
    sdata[0] = sum;
  }
  __syncthreads();

  float rms = sqrtf(sdata[0] / head_dim + eps);
  y[base_idx + d] = (val / rms) * weight[d];
}

__global__ void rmsnorm_full_kernel(
  const float* x,
  const float* weight,
  float eps,
  float* y,
  int hidden_size,
  int num_vecs
){
  int vec = blockIdx.x;
  int tid = threadIdx.x;

  if (vec >= num_vecs) return;

  int offset = vec * hidden_size;
  extern __shared__ float sdata[];

  float sum = 0.0f;
  for (int i = tid; i < hidden_size; i += blockDim.x) {
    float val = x[offset + i];
    sum += val * val;
  }

  sdata[tid] = sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sdata[tid] += sdata[tid + stride];
    }
    __syncthreads();
  }

  float inv_rms = rsqrtf(sdata[0] / hidden_size + eps);
  for (int i = tid; i < hidden_size; i += blockDim.x) {
    float val = x[offset + i];
    y[offset + i] = val * inv_rms * weight[i];
  }
}


__global__ void apply_rotary_pos_emb_kernel(
  const float *x_in,
  const float *cos, 
  const float *sin,
  float *x_out, 
  int batch, int seq_len, int num_heads, int head_dim
){
  int b = blockIdx.z;
  int s = blockIdx.y;
  int h = blockIdx.x;
  int d = threadIdx.x;

  int half = head_dim / 2;
  
  if(b >= batch || s >= seq_len || h >= num_heads || d >= half)
  return;

  int base_idx_in = b*seq_len*num_heads*head_dim + s*num_heads*head_dim + h*head_dim;
  int base_idx_out = b*num_heads*seq_len*head_dim + h*seq_len*head_dim + s*head_dim;

  const float x1 = x_in[base_idx_in + d];
  const float x2 = x_in[base_idx_in + d + half];

  const float c1 = cos[s * head_dim + d];
  const float s1 = sin[s * head_dim + d];
  const float c2 = cos[s * head_dim + d + half];
  const float s2 = sin[s * head_dim + d + half];

  x_out[base_idx_out+d]        = x1*c1 - x2*s1;
  x_out[base_idx_out+d + half] = x2*c2 + x1*s2;
}


__global__ void repeat_kv_kernel(
  const float *k_in,
  const float *v_in,
  float *k_out,
  float *v_out,
  int batch, int seq_len, int num_heads, 
  int num_kv_heads, int head_dim
){
  int num_kv_groups = num_heads / num_kv_heads;

  int b = blockIdx.z;
  int s = blockIdx.y;
  int h = blockIdx.x;
  int d = threadIdx.x;

  if (b >= batch || s >= seq_len || h >= num_kv_heads || d >= head_dim) return;

  int k_idx_in = b*num_kv_heads*seq_len*head_dim 
                  + h*seq_len*head_dim 
                  + s*head_dim 
                  + d;

  int v_idx_in = b*seq_len*num_kv_heads*head_dim 
                  + s*num_kv_heads*head_dim
                  + h*head_dim
                  + d;
 
  for(int r=0;r<num_kv_groups;r++){
    int out_h = h*num_kv_groups + r;

    int idx_out = b*num_heads*seq_len*head_dim
                  + out_h*seq_len*head_dim
                  + s*head_dim 
                  + d;

    k_out[idx_out] = k_in[k_idx_in];
    v_out[idx_out] = v_in[v_idx_in];

  }

}


__global__ void causal_mask_kernel(
  float* scores, int seq_len
){
  int i = blockIdx.y * blockDim.y + threadIdx.y; // row
  int j = blockIdx.x * blockDim.x + threadIdx.x; // col

  if (i >= seq_len || j >= seq_len) return;

  if (j > i) {
      scores[i * seq_len + j] = -INFINITY;
  }
}

__global__ void softmax_kernel(
  float* scores, int seq_len
){
  int row = blockIdx.x;      // i
    int col = threadIdx.x;     // j

    if (row >= seq_len || col >= seq_len) return;

    extern __shared__ float sdata[];  // size: seq_len

    int idx = row * seq_len + col;
    float x = scores[idx];

    // 1) row-wise max
    sdata[col] = x;
    __syncthreads();

    for (int stride = seq_len / 2; stride > 0; stride >>= 1) {
        if (col < stride) {
            float a = sdata[col];
            float b = sdata[col + stride];
            sdata[col] = a > b ? a : b;
        }
        __syncthreads();
    }

    float max_val = sdata[0];
    __syncthreads();

    // 2) exp(x - max) + row-wise sum
    float e = expf(x - max_val);
    sdata[col] = e;
    __syncthreads();

    for (int stride = seq_len / 2; stride > 0; stride >>= 1) {
        if (col < stride) {
            sdata[col] += sdata[col + stride];
        }
        __syncthreads();
    }

    float sum = sdata[0];
    __syncthreads();

    // 3) normalize in-place: scores = softmax(scores)
    scores[idx] = e / sum;
}

__global__ void transpose_attn_out_kernel(
  const float* attn_out,
  float* attn_out_transposed,
  int batch, int seq_len, int num_heads, int head_dim
){
  int b = blockIdx.z;
  int s = blockIdx.y;
  int h = blockIdx.x;
  int d = threadIdx.x;

  if (b >= batch || s >= seq_len || h >= num_heads || d >= head_dim) return;

  int hidden_size = num_heads * head_dim;

  // attn_out layout: [batch, num_heads, seq_len, head_dim]
  int in_idx =
      b * num_heads * seq_len * head_dim +
      h * seq_len * head_dim +
      s * head_dim +
      d;

  // attn_out_transposed layout: [batch * seq_len, hidden_size]
  int row = b * seq_len + s;
  int col = h * head_dim + d;
  int out_idx = row * hidden_size + col;

  attn_out_transposed[out_idx] = attn_out[in_idx];
}

#define SEQ_LEN 16
#define HEAD_DIM 64 // Assuming 64, change if needed
#define WARP_SIZE 32

__global__ void fused_attn_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float scale,
    int num_heads,
    int num_kv_heads,
    int batch_size,
    int seq_len,
    int head_dim
) {
    // 1. Identify which head and batch this Warp is processing
    int warpId = threadIdx.x / WARP_SIZE;
    int laneId = threadIdx.x % WARP_SIZE;
    
    // Global ID of the head this warp is working on
    int globalHeadIdx = blockIdx.x * (blockDim.x / WARP_SIZE) + warpId;
    
    if (globalHeadIdx >= batch_size * num_heads) return;

    int b = globalHeadIdx / num_heads;
    int h = globalHeadIdx % num_heads;
    (void)num_kv_heads; // Inputs already expanded to num_heads layout

    long long head_elems = (long long)seq_len * head_dim;
    long long batch_stride = (long long)num_heads * head_elems;

    long long base_offset = (long long)b * batch_stride + (long long)h * head_elems;
    long long q_offset = base_offset;
    long long k_offset = base_offset;
    long long v_offset = base_offset;
    long long o_offset = base_offset;

    extern __shared__ float smem[];

    int head_storage = seq_len * head_dim;
    float* warp_smem = smem + warpId * (3 * head_storage);
    float* s_Q = warp_smem;
    float* s_K = s_Q + head_storage;
    float* s_V = s_K + head_storage;

    // ----------------------------------------------------
    // 2. Cooperative Load Q, K, V into Shared Memory
    // ----------------------------------------------------
    for (int idx = laneId; idx < head_storage; idx += WARP_SIZE) {
        s_Q[idx] = Q[q_offset + idx];
        s_K[idx] = K[k_offset + idx];
        s_V[idx] = V[v_offset + idx];
    }
    

    __syncwarp(); 

    // ----------------------------------------------------
    // 3. Compute Attention Scores (Q * K^T)
    // ----------------------------------------------------
    for (int i = 0; i < seq_len; i++) {
        float score = -INFINITY;
        
        if (laneId < seq_len) {
            int col = laneId; 
            // Dot Product: Q[i] . K[col]
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += s_Q[i * head_dim + d] * s_K[col * head_dim + d];
            }
            score = dot * scale;

            // ----------------------------------------------------
            // 4. Causal Masking
            // ----------------------------------------------------
            if (col > i) {
                score = -INFINITY;
            }
        }

        // ----------------------------------------------------
        // 5. Softmax (Row-wise)
        // ----------------------------------------------------

        
        // A. Max Reduction
        float max_val = score;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            max_val = fmaxf(max_val, __shfl_down_sync(0xFFFFFFFF, max_val, offset));
        }
        max_val = __shfl_sync(0xFFFFFFFF, max_val, 0);
        
        // B. Exp and Sum
        float exp_val = (laneId < seq_len) ? expf(score - max_val) : 0.0f;

        float sum_val = exp_val;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            sum_val += __shfl_down_sync(0xFFFFFFFF, sum_val, offset);
        }
        sum_val = __shfl_sync(0xFFFFFFFF, sum_val, 0);
        
        // C. Normalize
        float attn_prob = (laneId < seq_len && sum_val > 0.0f)
                              ? exp_val / sum_val
                              : 0.0f;

        // ----------------------------------------------------
        // 6. Compute Output (Score * V) for Row i
        // ----------------------------------------------------
        for (int d = laneId; d < head_dim; d += WARP_SIZE) {
            float out_val = 0.0f;
            for (int k = 0; k < seq_len; k++) {
                float prob_k = __shfl_sync(0xFFFFFFFF, attn_prob, k);
                out_val += prob_k * s_V[k * head_dim + d];
            }
            O[o_offset + i * head_dim + d] = out_val;
        }
        __syncwarp();
    }
}

__global__ void transpose_kernel(
  const float* x_in,
  float *x_out,
  int batch, int M, int N
){

  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  int b = blockIdx.z;

  if(b >= batch || m >= M || n >= N) return;

  int in_idx  = b * M * N + m * N + n;
  int out_idx = b * N * M + n * M + m;

  x_out[out_idx] = x_in[in_idx];
}

__global__ void split_kernel(
  const float *x_in,
  float *x1_out,
  float *x2_out,
  float *x3_out,
  int batch, int seq_len, int hidden_size
){
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  int h = blockIdx.y * blockDim.y + threadIdx.y;
  int b = blockIdx.z;
  
  if(b >= batch || s >= seq_len || h >= hidden_size) return;

  int out_idx = b * hidden_size * seq_len + h * seq_len + s;
  int in1_idx = b * 3 * hidden_size * seq_len + h * seq_len + s;
  int in2_idx = b * 3 * hidden_size * seq_len + (h + hidden_size) * seq_len + s;
  int in3_idx = b * 3 * hidden_size * seq_len + (h + 2 * hidden_size) * seq_len + s;

  x1_out[out_idx] = x_in[in1_idx];
  x2_out[out_idx] = x_in[in2_idx];
  x3_out[out_idx] = x_in[in3_idx];
}

// TODO: Kernel Fusion (Step 2 - Step 7)
__global__ void fused_conv_kernel(
  const float* in_proj_out, // (batch, seq_len, 3*hidden_size)
  const float* conv_weight, // (hidden_size, kernel_size)
  float* y_pre_transposed, // (batch, seq_len, hidden_size)
  int batch, int seq_len, int hidden_size, int kernel_size
){
  // 1. Map thread to specific batch and hidden channel
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  int b = blockIdx.y;

  if(h >= hidden_size || b >= batch) return;

  float conv_history[4] = {0.0f};

  float local_conv_weights[4];
  for(int k=0; k<kernel_size; ++k) {
    local_conv_weights[k] = conv_weight[h * kernel_size + k];
  }

  for(int s=0;s<seq_len;s++){
    int base_idx = b * seq_len * 3 * hidden_size + s * 3 * hidden_size + h;

    float val_B = in_proj_out[base_idx];
    float val_C = in_proj_out[base_idx + hidden_size];
    float val_gate = in_proj_out[base_idx + 2 * hidden_size];


    float bx = val_B * val_gate;

    for(int k=3;k>0;k--){
      conv_history[k] = conv_history[k-1];
    }
    conv_history[0] = bx;

    float conv_res = 0.0f;
    
    for(int k=0;k<kernel_size;k++){
      conv_res += conv_history[kernel_size - 1 - k] * local_conv_weights[k];
    }

    float y_val = val_C * conv_res;

    // Output: (Batch, Seq_len, Hidden)
    int out_idx = b * seq_len * hidden_size + s * hidden_size + h;
    y_pre_transposed[out_idx] = y_val;
  }
}


__global__ void conv1d_kernel(
  const float *x_in,
  const float *conv_weight,
  float *x_out,
  int kernel_size,
  int batch, int seq_len, int hidden_size
){
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y * blockDim.y + threadIdx.y;
  int b = blockIdx.z;
  
  if(b >= batch || s >= seq_len || c >= hidden_size) return;

  float sum = 0.0f;
  int base_idx = b * hidden_size * seq_len + c * seq_len;
  
  for(int k=0; k < kernel_size; k++){
    int input_pos = s - (kernel_size - 1) + k;
    if(input_pos >= 0){
      sum += x_in[base_idx + input_pos] * conv_weight[c * kernel_size + k];
    }
  }

  x_out[base_idx + s] = sum;
}


__global__ void route_tokens_kernel(
  const float *router_logits,
  const float *expert_bias,
  int *top_k_indices,
  float *top_k_weights,
  int num_tokens, int num_experts, int num_experts_per_tok
){
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if(t >= num_tokens) return;

  float routing_weights[NUM_EXPERTS];
  float scores[NUM_EXPERTS];

  
  for(int e=0;e<num_experts;e++){
    // Apply sigmoid to get routing weights
    float logit = router_logits[t * num_experts + e];
    float w = 1.0f / (1.0f + expf(-logit));
    routing_weights[e] = w;

    // Prepare scores for selection (with bias if used)
    float s = 0.0f;
    if(USE_EXPERT_BIAS) s = w + expert_bias[e];
    else s = w;
    scores[e] = s;
  }

  // Sort and get top-k based on scores
  float selected_weights[NUM_EXPERTS_PER_TOK];
  int   selected_idx[NUM_EXPERTS_PER_TOK];

  for(int k=0;k<num_experts_per_tok;k++){
    int   best_e = -1;
    float best_score = -1e30f; // very negative

    for (int e = 0; e < num_experts; ++e) {
        if (scores[e] > best_score) {
            best_score = scores[e];
            best_e = e;
        }
    }

    selected_idx[k] = best_e;
    selected_weights[k]   = routing_weights[best_e];

    // mark as used so it isn't picked again
    scores[best_e] = -1e30f;
  }

  // Normalize by sum (not softmax!) - matches Python: routing_weights / routing_weights.sum()
  if(NORM_TOPK_PROB){
    float sum = 0.0f;
    for(int k=0;k<num_experts_per_tok;k++){
      sum += selected_weights[k];
    }
    if(sum > 1e-6f){
      float inv_sum = 1.f / sum;
      for(int k=0;k<num_experts_per_tok;k++){
        selected_weights[k] *= inv_sum;
      }
    }
  }

  // Apply scaling factor and store
  for(int k=0;k<num_experts_per_tok;k++){
    top_k_indices[t*num_experts_per_tok + k] = selected_idx[k];
    top_k_weights[t*num_experts_per_tok + k] = selected_weights[k] * ROUTED_SCALING_FACTOR;
  }
}

// Helper for vectorized float4 sum
__device__ __forceinline__ float dot_float4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

#define WARP_SIZE 32

// Helper: Warp Shuffle Reduction (Sum)
__device__ __forceinline__ float warpReduceSum(float val) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    val += __shfl_down_sync(0xffffffff, val, offset);
  return val;
}

/////////////////////////////////////////////////////////////////////////////



namespace tensor_gpu_ops{

void add(const float* d_a, const float* d_b, float* d_c, int n){
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    add_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
}

void mul(const float* d_a, const float* d_b, float* d_c, int n){
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    mul_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
}

void silu(const float* d_a, float* d_c, int n){
    int threads = 256;
    int blocks = CEIL_DIV(n, threads);
    silu_kernel<<<blocks, threads>>>(d_a, d_c, n);
}


} // namespace tensor_gpu_ops



namespace attn_gpu_ops{

struct AttnBuffers {
    float *q_proj = nullptr;
    float *k_proj = nullptr;
    float *v_proj = nullptr;
    float *o_proj = nullptr;
    float *q_norm = nullptr;
    float *k_norm = nullptr;

    float *q_proj_out = nullptr;
    float *k_proj_out = nullptr;
    float *v_proj_out = nullptr;
    float *q_normed = nullptr;
    float *k_normed = nullptr;
    float *q_transposed = nullptr;
    float *k_transposed = nullptr;
    float *k_repeated = nullptr;
    float *v_transposed = nullptr;
    float *attn_scores = nullptr;
    float *attn_out = nullptr;
    float *attn_out_transposed = nullptr;

    size_t q_proj_out_cap = 0;
    size_t k_proj_out_cap = 0;
    size_t v_proj_out_cap = 0;
    size_t q_normed_cap = 0;
    size_t k_normed_cap = 0;
    size_t q_transposed_cap = 0;
    size_t k_transposed_cap = 0;
    size_t k_repeated_cap = 0;
    size_t v_transposed_cap = 0;
    size_t attn_scores_cap = 0;
    size_t attn_out_cap = 0;
    size_t attn_out_transposed_cap = 0;

    int num_heads = 0;
    int head_dim = 0;
    int num_kv_heads = 0;
    size_t max_tokens = 0;
    int max_seq_len = 0;
    cudaStream_t stream_q = nullptr;
    cudaStream_t stream_k = nullptr;
    cudaStream_t stream_v = nullptr;
    cudaEvent_t event_q = nullptr;
    cudaEvent_t event_k = nullptr;
    cudaEvent_t event_v = nullptr;
    bool streams_initialized = false;
};

static std::vector<AttnBuffers> g_attn_buffers;

static AttnBuffers& get_attn_buf(int layer_idx) {
    if (g_attn_buffers.empty()) {
        g_attn_buffers.resize(NUM_HIDDEN_LAYERS);
    }
    return g_attn_buffers[layer_idx];
}

static void ensure_capacity(float **ptr, size_t &capacity, size_t required) {
    if (capacity >= required) return;
    if (*ptr) CHECK_CUDA(cudaFree(*ptr));
    CHECK_CUDA(cudaMalloc(ptr, required * sizeof(float)));
    capacity = required;
}

void attn_initialize(int layer_idx, int num_heads, int head_dim, int num_kv_heads,
                     const float *q_proj, const float *k_proj, 
                     const float *v_proj, const float *o_proj, const float *q_norm, const float *k_norm,
                     int max_batch, int max_seq_len) {
    AttnBuffers &buf = get_attn_buf(layer_idx);
    buf.num_heads = num_heads;
    buf.head_dim = head_dim;
    buf.num_kv_heads = num_kv_heads;
    buf.max_seq_len = max_seq_len;
    buf.max_tokens = (size_t)max_batch * max_seq_len;
    int hidden_size = num_heads * head_dim;

    CHECK_CUDA(cudaMalloc(&buf.q_proj, num_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.o_proj, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.q_norm, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.k_norm, head_dim * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(buf.q_proj, q_proj, num_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.k_proj, k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.v_proj, v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.o_proj, o_proj, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.q_norm, q_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.k_norm, k_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));

    size_t tokens = buf.max_tokens;
    ensure_capacity(&buf.q_proj_out, buf.q_proj_out_cap, tokens * num_heads * head_dim);
    ensure_capacity(&buf.k_proj_out, buf.k_proj_out_cap, tokens * num_kv_heads * head_dim);
    ensure_capacity(&buf.v_proj_out, buf.v_proj_out_cap, tokens * num_kv_heads * head_dim);
    ensure_capacity(&buf.q_normed, buf.q_normed_cap, tokens * num_heads * head_dim);
    ensure_capacity(&buf.k_normed, buf.k_normed_cap, tokens * num_kv_heads * head_dim);
    ensure_capacity(&buf.q_transposed, buf.q_transposed_cap, (size_t)max_batch * num_heads * max_seq_len * head_dim);
    ensure_capacity(&buf.k_transposed, buf.k_transposed_cap, (size_t)max_batch * num_kv_heads * max_seq_len * head_dim);
    ensure_capacity(&buf.k_repeated, buf.k_repeated_cap, (size_t)max_batch * num_heads * max_seq_len * head_dim);
    ensure_capacity(&buf.v_transposed, buf.v_transposed_cap, (size_t)max_batch * num_heads * max_seq_len * head_dim);
    ensure_capacity(&buf.attn_scores, buf.attn_scores_cap, (size_t)max_batch * num_heads * max_seq_len * max_seq_len);
    ensure_capacity(&buf.attn_out, buf.attn_out_cap, (size_t)max_batch * num_heads * max_seq_len * head_dim);
    ensure_capacity(&buf.attn_out_transposed, buf.attn_out_transposed_cap,
                    tokens * hidden_size);

    if (!buf.streams_initialized) {
        CHECK_CUDA(cudaStreamCreate(&buf.stream_q));
        CHECK_CUDA(cudaStreamCreate(&buf.stream_k));
        CHECK_CUDA(cudaStreamCreate(&buf.stream_v));
        CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_q, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_k, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_v, cudaEventDisableTiming));
        buf.streams_initialized = true;
    }
}


void attn(const float *x_gpu, const float *cos_gpu, const float *sin_gpu,
          float *output_gpu, int batch, int seq_len, int layer_idx) {
    AttnBuffers &buf = get_attn_buf(layer_idx);
    cudaStream_t s_q = buf.stream_q;
    cudaStream_t s_k = buf.stream_k;
    cudaStream_t s_v = buf.stream_v;
    int num_heads = buf.num_heads;
    int head_dim = buf.head_dim;
    int num_kv_heads = buf.num_kv_heads;
    int hidden_size = num_heads * head_dim;


    size_t tokens = (size_t)batch * seq_len;
    if (tokens > buf.max_tokens || seq_len > buf.max_seq_len) {
        fprintf(stderr, "Attention buffer overflow\n");
        exit(EXIT_FAILURE);
    }
    ensure_capacity(&buf.q_proj_out, buf.q_proj_out_cap, tokens * num_heads * head_dim);
    ensure_capacity(&buf.k_proj_out, buf.k_proj_out_cap, tokens * num_kv_heads * head_dim);
    ensure_capacity(&buf.v_proj_out, buf.v_proj_out_cap, tokens * num_kv_heads * head_dim);
    ensure_capacity(&buf.q_normed, buf.q_normed_cap, tokens * num_heads * head_dim);
    ensure_capacity(&buf.k_normed, buf.k_normed_cap, tokens * num_kv_heads * head_dim);
    ensure_capacity(&buf.q_transposed, buf.q_transposed_cap, (size_t)batch * num_heads * seq_len * head_dim);
    ensure_capacity(&buf.k_transposed, buf.k_transposed_cap, (size_t)batch * num_kv_heads * seq_len * head_dim);
    ensure_capacity(&buf.k_repeated, buf.k_repeated_cap, (size_t)batch * num_heads * seq_len * head_dim);
    ensure_capacity(&buf.v_transposed, buf.v_transposed_cap, (size_t)batch * num_heads * seq_len * head_dim);
    ensure_capacity(&buf.attn_scores, buf.attn_scores_cap, (size_t)batch * num_heads * seq_len * seq_len);
    ensure_capacity(&buf.attn_out, buf.attn_out_cap, (size_t)batch * num_heads * seq_len * head_dim);
    ensure_capacity(&buf.attn_out_transposed, buf.attn_out_transposed_cap, tokens * hidden_size);

    // TODO: Implement attention operation
    // (1) Project Q, K, V : x @ weight^T
    {
      launch_matmul_transposed(
        x_gpu, 
        buf.q_proj, 
        buf.q_proj_out, 
        batch * seq_len, 
        num_heads * head_dim, 
        hidden_size, 
        1.0f, s_q
      );

      launch_matmul_transposed(
        x_gpu, 
        buf.k_proj, 
        buf.k_proj_out, 
        batch * seq_len, 
        num_kv_heads * head_dim, 
        hidden_size, 
        1.0f, s_k
      );

      launch_matmul_transposed(
        x_gpu, 
        buf.v_proj, 
        buf.v_proj_out, 
        batch * seq_len, 
        num_kv_heads * head_dim, 
        hidden_size, 
        1.0f, s_v
      );
      CHECK_CUDA(cudaEventRecord(buf.event_v, s_v));
    }
  // (2) Apply RMS norm to Q and K
    {
      const float eps = 1e-5f;

      dim3 block_q_rms(head_dim);
      dim3 grid_q_rms(num_heads, seq_len, batch);
      size_t shmem_q = head_dim * sizeof(float);
      
      rmsnorm_kernel<<<grid_q_rms, block_q_rms, shmem_q, s_q>>>(
        buf.q_proj_out, 
        buf.q_norm, 
        eps, 
        buf.q_normed, 
        batch, 
        seq_len, 
        num_heads, 
        head_dim
      );

      dim3 block_k_rms(head_dim);
      dim3 grid_k_rms(num_kv_heads, seq_len, batch);
      size_t shmem_k = head_dim * sizeof(float);

      rmsnorm_kernel<<<grid_k_rms, block_k_rms, shmem_k, s_k>>>(
        buf.k_proj_out, 
        buf.k_norm, 
        eps, 
        buf.k_normed, 
        batch, 
        seq_len, 
        num_kv_heads, 
        head_dim
      );
    }


    // (3) Apply RoPE to Q and K
    {
      int half = head_dim / 2;
      dim3 block(half);
      dim3 grid(num_heads, seq_len, batch);

      apply_rotary_pos_emb_kernel<<<grid, block, 0, s_q>>>(
        buf.q_normed, 
        cos_gpu, 
        sin_gpu,
        buf.q_transposed, 
        batch, 
        seq_len, 
        num_heads,
        head_dim
      );

      dim3 block_k_rope(half);
      dim3 grid_k_rope(num_kv_heads, seq_len, batch);

      apply_rotary_pos_emb_kernel<<<grid_k_rope, block_k_rope, 0, s_k>>>(
        buf.k_normed, 
        cos_gpu, 
        sin_gpu, 
        buf.k_transposed, 
        batch, 
        seq_len, 
        num_kv_heads, 
        head_dim
      );
      CHECK_CUDA(cudaEventRecord(buf.event_q, s_q));
      CHECK_CUDA(cudaEventRecord(buf.event_k, s_k));
      CHECK_CUDA(cudaStreamWaitEvent(0, buf.event_q, 0));
      CHECK_CUDA(cudaStreamWaitEvent(0, buf.event_k, 0));
      CHECK_CUDA(cudaStreamWaitEvent(0, buf.event_v, 0));
    }

    // (4) Repeat K, V for GQA
    {
      dim3 block(head_dim);
      dim3 grid(num_kv_heads, seq_len, batch);

      repeat_kv_kernel<<<grid, block>>>(
        buf.k_transposed, 
        buf.v_proj_out, 
        buf.k_repeated, 
        buf.v_transposed, 
        batch, 
        seq_len, 
        num_heads, 
        num_kv_heads, 
        head_dim 
      );
    }

    // (5) Compute attention
    {
      int batch_heads = batch * num_heads;
      int warps_per_block = 4;
      int threads_per_block = warps_per_block * 32;
      
      int num_blocks = CEIL_DIV(batch_heads, warps_per_block);

      // Calculate shared memory size needed dynamically
      // 3 buffers * seq_len * head_dim floats * sizeof(float) * warps_per_block
      size_t smem_size = 3ULL * seq_len * head_dim * sizeof(float) * warps_per_block;

      float scale = 1.0f / sqrtf((float)head_dim);

      fused_attn_kernel<<<num_blocks, threads_per_block, smem_size>>>(
        buf.q_transposed,
        buf.k_repeated,
        buf.v_transposed,
        buf.attn_out,
        scale,
        num_heads,
        num_kv_heads,
        batch,
        seq_len,
        head_dim
      );
    }

    // (6) Output Projection
    {
      dim3 block(head_dim);
      dim3 grid(num_heads, seq_len, batch);

      transpose_attn_out_kernel<<<grid, block>>>(
          buf.attn_out,
          buf.attn_out_transposed,
          batch,
          seq_len, 
          num_heads, 
          head_dim
      );
    }

    // Then: output = attn_out_transposed @ o_proj^T
    //        A: [M x K] = [batch*seq_len, hidden_size]
    //        B: [N x K] = [hidden_size, hidden_size] (o_proj)
    //        C: [M x N] = [batch*seq_len, hidden_size]
    {
      int M= batch * seq_len;
      int K = hidden_size;
      int N = hidden_size;

      launch_matmul_transposed(
        buf.attn_out_transposed, 
        buf.o_proj, 
        output_gpu, 
        M, 
        N, 
        K, 
        1.0f, 
        0
      );
    }
}


void attn_finalize(int layer_idx) {
    AttnBuffers &buf = get_attn_buf(layer_idx);
    auto free_ptr = [](float *&ptr, size_t &cap) {
        if (ptr) {
            CHECK_CUDA(cudaFree(ptr));
            ptr = nullptr;
        }
        cap = 0;
    };

    auto free_weight = [](float *&ptr) {
        if (ptr) {
            CHECK_CUDA(cudaFree(ptr));
            ptr = nullptr;
        }
    };

    free_weight(buf.q_proj);
    free_weight(buf.k_proj);
    free_weight(buf.v_proj);
    free_weight(buf.o_proj);
    free_weight(buf.q_norm);
    free_weight(buf.k_norm);
    free_ptr(buf.q_proj_out, buf.q_proj_out_cap);
    free_ptr(buf.k_proj_out, buf.k_proj_out_cap);
    free_ptr(buf.v_proj_out, buf.v_proj_out_cap);
    free_ptr(buf.q_normed, buf.q_normed_cap);
    free_ptr(buf.k_normed, buf.k_normed_cap);
    free_ptr(buf.q_transposed, buf.q_transposed_cap);
    free_ptr(buf.k_transposed, buf.k_transposed_cap);
    free_ptr(buf.k_repeated, buf.k_repeated_cap);
    free_ptr(buf.v_transposed, buf.v_transposed_cap);
    free_ptr(buf.attn_scores, buf.attn_scores_cap);
    free_ptr(buf.attn_out, buf.attn_out_cap);
    free_ptr(buf.attn_out_transposed, buf.attn_out_transposed_cap);
    buf.num_heads = buf.head_dim = buf.num_kv_heads = 0;
    if (buf.streams_initialized) {
        CHECK_CUDA(cudaStreamDestroy(buf.stream_q));
        CHECK_CUDA(cudaStreamDestroy(buf.stream_k));
        CHECK_CUDA(cudaStreamDestroy(buf.stream_v));
        CHECK_CUDA(cudaEventDestroy(buf.event_q));
        CHECK_CUDA(cudaEventDestroy(buf.event_k));
        CHECK_CUDA(cudaEventDestroy(buf.event_v));
        buf.stream_q = buf.stream_k = buf.stream_v = nullptr;
        buf.event_q = buf.event_k = buf.event_v = nullptr;
        buf.streams_initialized = false;
    }
}



} // namespace attn_gpu_ops

namespace conv_gpu_ops{

struct ConvBuffers {
    float *conv_weight = nullptr;
    float *in_proj_weight = nullptr;
    float *out_proj_weight = nullptr;

    float *in_proj_out = nullptr;
    float *BCx = nullptr;
    float *B = nullptr;
    float *C = nullptr;
    float *x_gate = nullptr;
    float *Bx = nullptr;
    float *conv_out = nullptr;
    float *y_pre = nullptr;
    float *y_pre_transposed = nullptr;

    size_t in_proj_out_cap = 0;
    size_t BCx_cap = 0;
    size_t B_cap = 0;
    size_t C_cap = 0;
    size_t x_gate_cap = 0;
    size_t Bx_cap = 0;
    size_t conv_out_cap = 0;
    size_t y_pre_cap = 0;
    size_t y_pre_transposed_cap = 0;

    int hidden_size = 0;
    int kernel_size = 0;
    size_t max_tokens = 0;
    int max_batch = 0;
    int max_seq_len = 0;
};

static std::vector<ConvBuffers> g_conv_buffers;

static ConvBuffers& get_conv_buf(int layer_idx) {
    if (g_conv_buffers.empty()) {
        g_conv_buffers.resize(NUM_HIDDEN_LAYERS);
    }
    return g_conv_buffers[layer_idx];
}

static void ensure_capacity(float **ptr, size_t &cap, size_t elems) {
    if (cap >= elems) return;
    if (*ptr) CHECK_CUDA(cudaFree(*ptr));
    CHECK_CUDA(cudaMalloc(ptr, elems * sizeof(float)));
    cap = elems;
}

void conv_initialize(int layer_idx, int hidden_size, int kernel_size,
                     const float *conv_weight, const float *in_proj_weight, const float *out_proj_weight,
                     int max_batch, int max_seq_len) {

    ConvBuffers &buf = get_conv_buf(layer_idx);
    buf.hidden_size = hidden_size;
    buf.kernel_size = kernel_size;
    buf.max_batch = max_batch;
    buf.max_seq_len = max_seq_len;
    buf.max_tokens = (size_t)max_batch * max_seq_len;

    CHECK_CUDA(cudaMalloc(&buf.conv_weight, hidden_size * kernel_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.in_proj_weight, 3 * hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.out_proj_weight, hidden_size * hidden_size * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(buf.conv_weight, conv_weight, hidden_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.in_proj_weight, in_proj_weight, 3 * hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.out_proj_weight, out_proj_weight, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));

    size_t tokens = buf.max_tokens;
    ensure_capacity(&buf.in_proj_out, buf.in_proj_out_cap, tokens * 3 * hidden_size);
    ensure_capacity(&buf.BCx, buf.BCx_cap, (size_t)max_batch * 3 * hidden_size * max_seq_len);
    ensure_capacity(&buf.B, buf.B_cap, (size_t)max_batch * hidden_size * max_seq_len);
    ensure_capacity(&buf.C, buf.C_cap, (size_t)max_batch * hidden_size * max_seq_len);
    ensure_capacity(&buf.x_gate, buf.x_gate_cap, (size_t)max_batch * hidden_size * max_seq_len);
    ensure_capacity(&buf.Bx, buf.Bx_cap, (size_t)max_batch * hidden_size * max_seq_len);
    ensure_capacity(&buf.conv_out, buf.conv_out_cap, (size_t)max_batch * hidden_size * max_seq_len);
    ensure_capacity(&buf.y_pre, buf.y_pre_cap, (size_t)max_batch * hidden_size * max_seq_len);
    ensure_capacity(&buf.y_pre_transposed, buf.y_pre_transposed_cap, tokens * hidden_size);
}

void conv(const float *x_gpu, float *output_gpu, int batch, int seq_len, int layer_idx, int hidden_size, int kernel_size) {
    ConvBuffers &buf = get_conv_buf(layer_idx);
    int hidden = buf.hidden_size;
    (void)hidden_size;
    (void)kernel_size;
    if (batch > buf.max_batch || seq_len > buf.max_seq_len) {
        fprintf(stderr, "Conv buffer overflow\n");
        exit(EXIT_FAILURE);
    }

    size_t tokens = (size_t)batch * seq_len;
    ensure_capacity(&buf.in_proj_out, buf.in_proj_out_cap, tokens * 3 * hidden);
    ensure_capacity(&buf.BCx, buf.BCx_cap, (size_t)batch * 3 * hidden * seq_len);
    ensure_capacity(&buf.B, buf.B_cap, (size_t)batch * hidden * seq_len);
    ensure_capacity(&buf.C, buf.C_cap, (size_t)batch * hidden * seq_len);
    ensure_capacity(&buf.x_gate, buf.x_gate_cap, (size_t)batch * hidden * seq_len);
    ensure_capacity(&buf.Bx, buf.Bx_cap, (size_t)batch * hidden * seq_len);
    ensure_capacity(&buf.conv_out, buf.conv_out_cap, (size_t)batch * hidden * seq_len);
    ensure_capacity(&buf.y_pre, buf.y_pre_cap, (size_t)batch * hidden * seq_len);
    ensure_capacity(&buf.y_pre_transposed, buf.y_pre_transposed_cap, tokens * hidden);

    {
      launch_matmul_transposed(
        x_gpu, 
        buf.in_proj_weight, 
        buf.in_proj_out,
        batch * seq_len, 
        3 * hidden_size, 
        hidden_size, 
        1.0f, 0);
    }
    {
      dim3 block(256, 1);
      dim3 grid(
        CEIL_DIV(hidden_size, block.x),
        CEIL_DIV(batch, block.y)
      );
      fused_conv_kernel<<<grid, block>>>(
        buf.in_proj_out, 
        buf.conv_weight, 
        buf.y_pre_transposed, 
        batch, 
        seq_len, 
        hidden_size, 
        kernel_size
      );
    }
    
    launch_matmul_transposed(
      buf.y_pre_transposed, 
      buf.out_proj_weight, 
      output_gpu,
      batch * seq_len, 
      hidden_size, 
      hidden_size, 
      1.0f, 0
    );

}

void conv_finalize(int layer_idx) {
    ConvBuffers &buf = get_conv_buf(layer_idx);
    auto free_ptr = [](float *&ptr, size_t &cap) {
        if (ptr) {
            CHECK_CUDA(cudaFree(ptr));
            ptr = nullptr;
        }
        cap = 0;
    };
    auto free_weight = [](float *&ptr) {
        if (ptr) {
            CHECK_CUDA(cudaFree(ptr));
            ptr = nullptr;
        }
    };

    free_weight(buf.conv_weight);
    free_weight(buf.in_proj_weight);
    free_weight(buf.out_proj_weight);
    free_ptr(buf.in_proj_out, buf.in_proj_out_cap);
    free_ptr(buf.BCx, buf.BCx_cap);
    free_ptr(buf.B, buf.B_cap);
    free_ptr(buf.C, buf.C_cap);
    free_ptr(buf.x_gate, buf.x_gate_cap);
    free_ptr(buf.Bx, buf.Bx_cap);
    free_ptr(buf.conv_out, buf.conv_out_cap);
    free_ptr(buf.y_pre, buf.y_pre_cap);
    free_ptr(buf.y_pre_transposed, buf.y_pre_transposed_cap);
    buf.hidden_size = buf.kernel_size = 0;
}


} // namespace conv_gpu_ops


namespace moe_gpu_ops {

// ----------------------------------------------------------------------
// 1. Data Structures & Constants
// ----------------------------------------------------------------------

constexpr int kMoePipelineCount = 2;

struct MoeBuffers {
    float *gate_gpu = nullptr;
    float *expert_bias_gpu = nullptr;
    
    std::vector<float*> expert_w1_gpu;
    std::vector<float*> expert_w2_gpu;
    std::vector<float*> expert_w3_gpu;

    float *router_logits_gpu = nullptr;
    int *top_k_indices_gpu = nullptr;
    float *top_k_weights_gpu = nullptr;

    int *expert_token_counts = nullptr;   // [num_experts]
    int *expert_token_offsets = nullptr;  // [num_experts]
    int *sorted_token_indices = nullptr;  // [num_tokens * top_k]
    int *sorted_expert_indices = nullptr; // [num_tokens * top_k] (Optional debug)
    
    float *temp_x[kMoePipelineCount] = {nullptr};     // [num_tokens, hidden_size] per pipeline slot
    float *temp_gate[kMoePipelineCount] = {nullptr};  // [num_tokens, expert_hidden_size]
    float *temp_val[kMoePipelineCount] = {nullptr};   // [num_tokens, expert_hidden_size]
    float *temp_out[kMoePipelineCount] = {nullptr};   // [num_tokens, hidden_size]
    // ----------------------------

    size_t router_cap = 0;
    size_t topk_cap = 0;
    size_t dispatch_cap = 0;
    size_t slot_token_cap = 0;
    size_t slot_interm_cap = 0;

    int hidden_size = 0;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int expert_hidden_size = 0;
    int max_tokens = 0;
    MPI_Comm ep_comm = MPI_COMM_NULL;
    cudaStream_t pipeline_streams[kMoePipelineCount] = {nullptr};
    cudaStream_t stream_w1[kMoePipelineCount] = {nullptr};
    cudaStream_t stream_w3[kMoePipelineCount] = {nullptr};
    cudaEvent_t event_gather[kMoePipelineCount] = {nullptr};
    cudaEvent_t event_w1[kMoePipelineCount] = {nullptr};
    cudaEvent_t event_w3[kMoePipelineCount] = {nullptr};
    cudaEvent_t pipeline_done[kMoePipelineCount] = {nullptr};
    bool streams_initialized = false;
};

static std::vector<MoeBuffers> g_moe_buffers;

static MoeBuffers& get_moe_buf(int layer_idx) {
    if (g_moe_buffers.empty()) {
        g_moe_buffers.resize(NUM_HIDDEN_LAYERS);
    }
    return g_moe_buffers[layer_idx];
}

// ----------------------------------------------------------------------
// 2. Optimized Kernels
// ----------------------------------------------------------------------

__global__ void reset_counts_kernel(int* counts, int num_experts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_experts) {
        counts[idx] = 0;
    }
}

__global__ void count_expert_hits_kernel(
    const int* top_k_indices, 
    int* counts, 
    int total_activations,
    int expert_offset,
    int local_num_experts
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_activations) return;

    int expert_idx = top_k_indices[idx];
    
    // Only count if this expert is managed by this GPU
    if (expert_idx >= expert_offset && expert_idx < expert_offset + local_num_experts) {
        int local_idx = expert_idx - expert_offset;
        atomicAdd(&counts[local_idx], 1);
    }
}

__global__ void compute_offsets_kernel(int* counts, int* offsets, int num_experts) {
    if (threadIdx.x == 0) {
        int sum = 0;
        for (int i = 0; i < num_experts; i++) {
            offsets[i] = sum;
            sum += counts[i];
        }
    }
}

__global__ void sort_indices_kernel(
    const int* top_k_indices,
    int* offsets,
    int* sorted_indices, // Stores original token index (0..num_tokens-1)
    int total_activations,
    int num_experts_per_tok,
    int expert_offset,
    int local_num_experts
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_activations) return;

    int expert_idx = top_k_indices[idx];
    
    if (expert_idx >= expert_offset && expert_idx < expert_offset + local_num_experts) {
        int local_idx = expert_idx - expert_offset;
        // atomicAdd returns the old value, effectively giving us a unique slot
        int pos = atomicAdd(&offsets[local_idx], 1);
        
        // idx is (token_idx * k + k_th), we want actual token_idx
        int token_idx = idx / num_experts_per_tok;
        sorted_indices[pos] = token_idx;
    }
}

// Gather Input X into a contiguous buffer for GEMM
// We gather based on sorted_indices
__global__ void gather_input_kernel(
    const float* __restrict__ x,
    const int* __restrict__ sorted_indices,
    float* __restrict__ temp_x,
    int start_offset,
    int count,
    int hidden_size
) {
    // Grid: (count, hidden_size / 32) approximately
    int row = blockIdx.y; // 0 .. count-1
    int col_chunk = blockIdx.x * blockDim.x + threadIdx.x; 

    if (row >= count) return;
    
    int token_idx = sorted_indices[start_offset + row];
    
    if (col_chunk < hidden_size) {
        temp_x[row * hidden_size + col_chunk] = x[token_idx * hidden_size + col_chunk];
    }
}

// Apply SiLU * Val * RoutingWeight
__global__ void expert_silu_reduce_kernel(
    float* __restrict__ gate,  // [M, Exp_Hidden] -> In/Out
    const float* __restrict__ val,   // [M, Exp_Hidden]
    const int* __restrict__ sorted_indices, // To find original token for routing weight
    const float* __restrict__ top_k_weights,
    int start_offset,
    int M, 
    int expert_hidden_size,
    int num_experts_per_tok
) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= M || col >= expert_hidden_size) return;
    
    int idx = row * expert_hidden_size + col;
    float g = gate[idx];
    float v = val[idx];
    
    // SiLU
    float silu_g = g / (1.0f + expf(-g));

    // To keep implementation simple and robust without adding another gather buffer:
    gate[idx] = silu_g * v;
}

// Apply Routing Weight and Scatter Add to Final Output
__global__ void scatter_add_kernel(
    const float* __restrict__ temp_out,
    float* __restrict__ final_output,
    const int* __restrict__ sorted_indices,
    const int* __restrict__ top_k_indices,
    const float* __restrict__ top_k_weights,
    int start_offset,
    int M,
    int hidden_size,
    int num_experts_per_tok,
    int expert_id // Global Expert ID
) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= hidden_size) return;

    int token_idx = sorted_indices[start_offset + row];
    float val = temp_out[row * hidden_size + col];

    // Find routing weight
    float r_weight = 0.0f;
    int base = token_idx * num_experts_per_tok;
    for (int k = 0; k < num_experts_per_tok; k++) {
        if (top_k_indices[base + k] == expert_id) {
            r_weight = top_k_weights[base + k];
            break;
        }
    }

    atomicAdd(&final_output[token_idx * hidden_size + col], val * r_weight);
}


// ----------------------------------------------------------------------
// 3. Init / Finalize / Run
// ----------------------------------------------------------------------

static void ensure_opt_capacity(MoeBuffers &buf, size_t tokens, int hidden, int expert_hidden, int num_experts) {
    size_t topk_size = tokens * buf.num_experts_per_tok;
    
    // Indices and Offsets
    if (buf.dispatch_cap < topk_size) {
        if (buf.expert_token_counts) CHECK_CUDA(cudaFree(buf.expert_token_counts));
        if (buf.expert_token_offsets) CHECK_CUDA(cudaFree(buf.expert_token_offsets));
        if (buf.sorted_token_indices) CHECK_CUDA(cudaFree(buf.sorted_token_indices));
        
        CHECK_CUDA(cudaMalloc(&buf.expert_token_counts, num_experts * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&buf.expert_token_offsets, num_experts * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&buf.sorted_token_indices, topk_size * sizeof(int)));
        buf.dispatch_cap = topk_size;
    }
}

static void ensure_router_capacity(MoeBuffers &buf, size_t tokens) {
    size_t logits = tokens * buf.num_experts;
    if (buf.router_cap < logits) {
        if (buf.router_logits_gpu) CHECK_CUDA(cudaFree(buf.router_logits_gpu));
        CHECK_CUDA(cudaMalloc(&buf.router_logits_gpu, logits * sizeof(float)));
        buf.router_cap = logits;
    }
    size_t topk_elems = tokens * buf.num_experts_per_tok;
    if (buf.topk_cap < topk_elems) {
        if (buf.top_k_indices_gpu) CHECK_CUDA(cudaFree(buf.top_k_indices_gpu));
        if (buf.top_k_weights_gpu) CHECK_CUDA(cudaFree(buf.top_k_weights_gpu));
        CHECK_CUDA(cudaMalloc(&buf.top_k_indices_gpu, topk_elems * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&buf.top_k_weights_gpu, topk_elems * sizeof(float)));
        buf.topk_cap = topk_elems;
    }
}

static void ensure_pipeline_workspace(MoeBuffers &buf, size_t max_tokens_per_expert) {
    if (max_tokens_per_expert == 0) {
        return;
    }
    size_t required_tokens = max_tokens_per_expert;
    if (buf.slot_token_cap < required_tokens) {
        for (int slot = 0; slot < kMoePipelineCount; ++slot) {
            if (buf.temp_x[slot]) CHECK_CUDA(cudaFree(buf.temp_x[slot]));
            if (buf.temp_out[slot]) CHECK_CUDA(cudaFree(buf.temp_out[slot]));
            CHECK_CUDA(cudaMalloc(&buf.temp_x[slot], required_tokens * buf.hidden_size * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&buf.temp_out[slot], required_tokens * buf.hidden_size * sizeof(float)));
        }
        buf.slot_token_cap = required_tokens;
    }
    size_t required_interm = required_tokens * buf.expert_hidden_size;
    if (buf.slot_interm_cap < required_interm) {
        for (int slot = 0; slot < kMoePipelineCount; ++slot) {
            if (buf.temp_gate[slot]) CHECK_CUDA(cudaFree(buf.temp_gate[slot]));
            if (buf.temp_val[slot]) CHECK_CUDA(cudaFree(buf.temp_val[slot]));
            CHECK_CUDA(cudaMalloc(&buf.temp_gate[slot], required_interm * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&buf.temp_val[slot], required_interm * sizeof(float)));
        }
        buf.slot_interm_cap = required_interm;
    }
}

void moe_initialize(int layer_idx, int hidden_size, int num_experts,
                   int num_experts_per_tok, int expert_hidden_size,
                   const float *gate, float **expert_w1, float **expert_w2, float **expert_w3, const float *expert_bias,
                   int expert_offset, int local_num_experts, int max_tokens, MPI_Comm ep_comm) {

    MoeBuffers &buf = get_moe_buf(layer_idx);
    buf.hidden_size = hidden_size;
    buf.num_experts = num_experts;
    buf.num_experts_per_tok = num_experts_per_tok;
    buf.expert_hidden_size = expert_hidden_size;
    buf.max_tokens = max_tokens;
    if (buf.ep_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&buf.ep_comm);
        buf.ep_comm = MPI_COMM_NULL;
    }
    if (ep_comm != MPI_COMM_NULL) {
        MPI_Comm_dup(ep_comm, &buf.ep_comm);
    }

    CHECK_CUDA(cudaMalloc(&buf.gate_gpu, num_experts * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.expert_bias_gpu, num_experts * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(buf.gate_gpu, gate, num_experts * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    if (expert_bias) {
        CHECK_CUDA(cudaMemcpy(buf.expert_bias_gpu, expert_bias, num_experts * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        CHECK_CUDA(cudaMemset(buf.expert_bias_gpu, 0, num_experts * sizeof(float)));
    }

    buf.expert_w1_gpu.assign(num_experts, nullptr);
    buf.expert_w2_gpu.assign(num_experts, nullptr);
    buf.expert_w3_gpu.assign(num_experts, nullptr);

    int start_idx = expert_offset;
    int end_idx = expert_offset + local_num_experts;
    for (int i = start_idx; i < end_idx; i++) {
        CHECK_CUDA(cudaMalloc(&buf.expert_w1_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&buf.expert_w2_gpu[i], hidden_size * expert_hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&buf.expert_w3_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(buf.expert_w1_gpu[i], expert_w1[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(buf.expert_w2_gpu[i], expert_w2[i], hidden_size * expert_hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(buf.expert_w3_gpu[i], expert_w3[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    }

    ensure_router_capacity(buf, max_tokens);
    ensure_opt_capacity(buf, max_tokens, hidden_size, expert_hidden_size, num_experts);
    if (!buf.streams_initialized) {
        for (int slot = 0; slot < kMoePipelineCount; ++slot) {
            CHECK_CUDA(cudaStreamCreate(&buf.pipeline_streams[slot]));
            CHECK_CUDA(cudaStreamCreate(&buf.stream_w1[slot]));
            CHECK_CUDA(cudaStreamCreate(&buf.stream_w3[slot]));
            CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_gather[slot], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_w1[slot], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_w3[slot], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventCreateWithFlags(&buf.pipeline_done[slot], cudaEventDisableTiming));
            CHECK_CUDA(cudaEventRecord(buf.pipeline_done[slot], 0));
        }
        buf.streams_initialized = true;
    }
}


void moe(const float *x_gpu, float *output_gpu, int batch, int seq_len,
         int layer_idx, int expert_offset, int local_num_experts) {
    MoeBuffers &buf = get_moe_buf(layer_idx);
    int num_tokens = batch * seq_len;

    ensure_router_capacity(buf, num_tokens);
    ensure_opt_capacity(buf, num_tokens, buf.hidden_size, buf.expert_hidden_size, buf.num_experts);

    CHECK_CUDA(cudaMemset(output_gpu, 0, (size_t)num_tokens * buf.hidden_size * sizeof(float)));

    // 1. Router Logic (Dense GEMM + TopK)
    {
      int M = num_tokens;
      int N = buf.num_experts;
      int K = buf.hidden_size;

      launch_matmul_transposed(
        x_gpu, 
        buf.gate_gpu, 
        buf.router_logits_gpu, 
        M, N, K, 1.0f, 0
      );
    }
    {
      int threads = 512;
      dim3 block(threads);
      dim3 grid(CEIL_DIV(num_tokens, threads));
      route_tokens_kernel<<<grid, block>>>(
        buf.router_logits_gpu, buf.expert_bias_gpu, buf.top_k_indices_gpu, buf.top_k_weights_gpu,
        num_tokens, buf.num_experts, buf.num_experts_per_tok);
    }

    // 2. Count and Sort Tokens by Expert
    // This allows us to perform Batched GEMM per expert instead of Token-by-Token access
    int total_activations = num_tokens * buf.num_experts_per_tok;
    
    // 2a. Reset counts (for local experts only)
    reset_counts_kernel<<<CEIL_DIV(local_num_experts, 512), 512>>>(
        buf.expert_token_counts, local_num_experts);
        
    // 2b. Count hits
    count_expert_hits_kernel<<<CEIL_DIV(total_activations, 512), 512>>>(
        buf.top_k_indices_gpu, buf.expert_token_counts, total_activations, 
        expert_offset, local_num_experts);
        
    // 2c. Compute offsets (Prefix Sum) - single block is fast enough for small num_experts
    compute_offsets_kernel<<<1, 1>>>(
        buf.expert_token_counts, buf.expert_token_offsets, local_num_experts);
        
    std::vector<int> host_counts(local_num_experts);
    std::vector<int> host_offsets(local_num_experts);
    
    CHECK_CUDA(cudaMemcpy(host_counts.data(), buf.expert_token_counts, 
                          local_num_experts * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_offsets.data(), buf.expert_token_offsets, 
                          local_num_experts * sizeof(int), cudaMemcpyDeviceToHost));

    size_t max_tokens_per_expert = 0;
    for (int cnt : host_counts) {
        if (cnt > (int)max_tokens_per_expert) {
            max_tokens_per_expert = cnt;
        }
    }
    ensure_pipeline_workspace(buf, max_tokens_per_expert);
                          
    sort_indices_kernel<<<CEIL_DIV(total_activations, 512), 512>>>(
        buf.top_k_indices_gpu, buf.expert_token_offsets, buf.sorted_token_indices,
        total_activations, buf.num_experts_per_tok, expert_offset, local_num_experts);

    // 3. Process Experts (Grouped Execution)
    for (int i = 0; i < local_num_experts; i++) {
        int count = host_counts[i];
        if (count == 0) continue;

        int slot = i % kMoePipelineCount;
        CHECK_CUDA(cudaEventSynchronize(buf.pipeline_done[slot]));

        int start = host_offsets[i];
        int global_expert_id = expert_offset + i;
        cudaStream_t pipe_stream = buf.pipeline_streams[slot];
        cudaStream_t stream_w1 = buf.stream_w1[slot];
        cudaStream_t stream_w3 = buf.stream_w3[slot];
        float *temp_x = buf.temp_x[slot];
        float *temp_gate = buf.temp_gate[slot];
        float *temp_val = buf.temp_val[slot];
        float *temp_out = buf.temp_out[slot];
        
        // A. Gather Input X for this batch -> temp_x
        dim3 gather_block(512);
        dim3 gather_grid(CEIL_DIV(buf.hidden_size, 512), count);
        gather_input_kernel<<<gather_grid, gather_block, 0, pipe_stream>>>(
            x_gpu, buf.sorted_token_indices, temp_x, start, count, buf.hidden_size);
        CHECK_CUDA(cudaEventRecord(buf.event_gather[slot], pipe_stream));
        CHECK_CUDA(cudaStreamWaitEvent(stream_w1, buf.event_gather[slot], 0));
        CHECK_CUDA(cudaStreamWaitEvent(stream_w3, buf.event_gather[slot], 0));

        // B. Compute Gate & Val: temp_x @ W1^T, temp_x @ W3^T
        launch_matmul_transposed(
            temp_x, buf.expert_w1_gpu[global_expert_id], temp_gate,
            count, buf.expert_hidden_size, buf.hidden_size, 1.0f, stream_w1);

        launch_matmul_transposed(
            temp_x, buf.expert_w3_gpu[global_expert_id], temp_val,
            count, buf.expert_hidden_size, buf.hidden_size, 1.0f, stream_w3);
        CHECK_CUDA(cudaEventRecord(buf.event_w1[slot], stream_w1));
        CHECK_CUDA(cudaEventRecord(buf.event_w3[slot], stream_w3));
        CHECK_CUDA(cudaStreamWaitEvent(pipe_stream, buf.event_w1[slot], 0));
        CHECK_CUDA(cudaStreamWaitEvent(pipe_stream, buf.event_w3[slot], 0));
            
        // C. Activation (SiLU * Val)
        dim3 act_block(512);
        dim3 act_grid(CEIL_DIV(buf.expert_hidden_size, 512), count);
        expert_silu_reduce_kernel<<<act_grid, act_block, 0, pipe_stream>>>(
            temp_gate, temp_val, buf.sorted_token_indices, buf.top_k_weights_gpu,
            start, count, buf.expert_hidden_size, buf.num_experts_per_tok);
            
        // D. Output Projection: temp_gate @ W2^T -> temp_out
        launch_matmul_transposed(
            temp_gate, buf.expert_w2_gpu[global_expert_id], temp_out,
            count, buf.hidden_size, buf.expert_hidden_size, 1.0f, pipe_stream);
            
        // E. Scatter Add to Final Output
        dim3 scat_block(512);
        dim3 scat_grid(CEIL_DIV(buf.hidden_size, 512), count);
        scatter_add_kernel<<<scat_grid, scat_block, 0, pipe_stream>>>(
            temp_out, output_gpu, buf.sorted_token_indices, buf.top_k_indices_gpu, buf.top_k_weights_gpu,
            start, count, buf.hidden_size, buf.num_experts_per_tok, global_expert_id);

        CHECK_CUDA(cudaEventRecord(buf.pipeline_done[slot], pipe_stream));
    }
    
    CHECK_CUDA(cudaDeviceSynchronize());
    MPI_Comm comm = (buf.ep_comm == MPI_COMM_NULL) ? MPI_COMM_WORLD : buf.ep_comm;
    MPI_Allreduce(MPI_IN_PLACE, output_gpu, num_tokens * buf.hidden_size, MPI_FLOAT, MPI_SUM, comm);
}

void moe_finalize(int layer_idx) {
    MoeBuffers &buf = get_moe_buf(layer_idx);
    auto free_weight = [](float *&ptr) {
        if (ptr) { CHECK_CUDA(cudaFree(ptr)); ptr = nullptr; }
    };
    
    free_weight(buf.gate_gpu);
    free_weight(buf.expert_bias_gpu);
    
    for (auto &ptr : buf.expert_w1_gpu) if(ptr) CHECK_CUDA(cudaFree(ptr));
    for (auto &ptr : buf.expert_w2_gpu) if(ptr) CHECK_CUDA(cudaFree(ptr));
    for (auto &ptr : buf.expert_w3_gpu) if(ptr) CHECK_CUDA(cudaFree(ptr));
    buf.expert_w1_gpu.clear(); buf.expert_w2_gpu.clear(); buf.expert_w3_gpu.clear();

    if (buf.router_logits_gpu) { CHECK_CUDA(cudaFree(buf.router_logits_gpu)); buf.router_logits_gpu = nullptr; }
    if (buf.top_k_indices_gpu) { CHECK_CUDA(cudaFree(buf.top_k_indices_gpu)); buf.top_k_indices_gpu = nullptr; }
    if (buf.top_k_weights_gpu) { CHECK_CUDA(cudaFree(buf.top_k_weights_gpu)); buf.top_k_weights_gpu = nullptr; }

    // Free optimization buffers
    if (buf.expert_token_counts) { CHECK_CUDA(cudaFree(buf.expert_token_counts)); buf.expert_token_counts = nullptr; }
    if (buf.expert_token_offsets) { CHECK_CUDA(cudaFree(buf.expert_token_offsets)); buf.expert_token_offsets = nullptr; }
    if (buf.sorted_token_indices) { CHECK_CUDA(cudaFree(buf.sorted_token_indices)); buf.sorted_token_indices = nullptr; }
    for (int slot = 0; slot < kMoePipelineCount; ++slot) {
        if (buf.temp_x[slot]) { CHECK_CUDA(cudaFree(buf.temp_x[slot])); buf.temp_x[slot] = nullptr; }
        if (buf.temp_gate[slot]) { CHECK_CUDA(cudaFree(buf.temp_gate[slot])); buf.temp_gate[slot] = nullptr; }
        if (buf.temp_val[slot]) { CHECK_CUDA(cudaFree(buf.temp_val[slot])); buf.temp_val[slot] = nullptr; }
        if (buf.temp_out[slot]) { CHECK_CUDA(cudaFree(buf.temp_out[slot])); buf.temp_out[slot] = nullptr; }
    }

    buf.router_cap = buf.topk_cap = buf.dispatch_cap = 0;
    buf.slot_token_cap = buf.slot_interm_cap = 0;
    buf.hidden_size = buf.num_experts = buf.num_experts_per_tok = buf.expert_hidden_size = 0;
    if (buf.ep_comm != MPI_COMM_NULL) {
        MPI_Comm_free(&buf.ep_comm);
        buf.ep_comm = MPI_COMM_NULL;
    }
    if (buf.streams_initialized) {
        for (int slot = 0; slot < kMoePipelineCount; ++slot) {
            CHECK_CUDA(cudaStreamDestroy(buf.pipeline_streams[slot]));
            CHECK_CUDA(cudaStreamDestroy(buf.stream_w1[slot]));
            CHECK_CUDA(cudaStreamDestroy(buf.stream_w3[slot]));
            CHECK_CUDA(cudaEventDestroy(buf.event_gather[slot]));
            CHECK_CUDA(cudaEventDestroy(buf.event_w1[slot]));
            CHECK_CUDA(cudaEventDestroy(buf.event_w3[slot]));
            CHECK_CUDA(cudaEventDestroy(buf.pipeline_done[slot]));
            buf.pipeline_streams[slot] = nullptr;
            buf.stream_w1[slot] = nullptr;
            buf.stream_w3[slot] = nullptr;
            buf.event_gather[slot] = nullptr;
            buf.event_w1[slot] = nullptr;
            buf.event_w3[slot] = nullptr;
            buf.pipeline_done[slot] = nullptr;
        }
        buf.streams_initialized = false;
    }
}

} // namespace moe_gpu_ops


namespace mlp_gpu_ops{

struct MlpBuffers {
    float *gate = nullptr;
    float *gate_silu = nullptr;
    float *up = nullptr;
    float *hidden = nullptr;
    float *w1 = nullptr;
    float *w2 = nullptr;
    float *w3 = nullptr;

    size_t act_cap = 0;
    size_t hidden_cap = 0;

    int hidden_size = 0;
    int intermediate_size = 0;
    size_t max_tokens = 0;
    cudaStream_t stream_gate = nullptr;
    cudaStream_t stream_up = nullptr;
    cudaEvent_t event_gate = nullptr;
    cudaEvent_t event_up = nullptr;
    bool streams_initialized = false;
};

static std::vector<MlpBuffers> g_mlp_buffers;

static MlpBuffers& get_mlp_buf(int layer_idx) {
    if (g_mlp_buffers.empty()) {
        g_mlp_buffers.resize(NUM_HIDDEN_LAYERS);
    }
    return g_mlp_buffers[layer_idx];
}

static void ensure_act_capacity(MlpBuffers &buf, size_t elems) {
    if (buf.act_cap >= elems) return;
    if (buf.gate) CHECK_CUDA(cudaFree(buf.gate));
    if (buf.gate_silu) CHECK_CUDA(cudaFree(buf.gate_silu));
    if (buf.up) CHECK_CUDA(cudaFree(buf.up));
    buf.act_cap = elems;
    CHECK_CUDA(cudaMalloc(&buf.gate, elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.gate_silu, elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.up, elems * sizeof(float)));
}

static void ensure_hidden_capacity(MlpBuffers &buf, size_t elems) {
    if (buf.hidden_cap >= elems) return;
    if (buf.hidden) CHECK_CUDA(cudaFree(buf.hidden));
    buf.hidden_cap = elems;
    CHECK_CUDA(cudaMalloc(&buf.hidden, elems * sizeof(float)));
}

void mlp_initialize(int layer_idx, int hidden_size, int intermediate_size, const float* w1, const float* w2, const float* w3,
                    int max_batch, int max_seq_len){
    MlpBuffers &buf = get_mlp_buf(layer_idx);
    buf.hidden_size = hidden_size;
    buf.intermediate_size = intermediate_size;
    buf.max_tokens = (size_t)max_batch * max_seq_len;

    CHECK_CUDA(cudaMalloc(&buf.w1, intermediate_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.w2, hidden_size * intermediate_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.w3, intermediate_size * hidden_size * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(buf.w1, w1, intermediate_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.w2, w2, hidden_size * intermediate_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(buf.w3, w3, intermediate_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));

    size_t tokens = buf.max_tokens;
    ensure_act_capacity(buf, tokens * buf.intermediate_size);
    ensure_hidden_capacity(buf, tokens * buf.intermediate_size);
    if (!buf.streams_initialized) {
        CHECK_CUDA(cudaStreamCreate(&buf.stream_gate));
        CHECK_CUDA(cudaStreamCreate(&buf.stream_up));
        CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_gate, cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&buf.event_up, cudaEventDisableTiming));
        buf.streams_initialized = true;
    }
}

void mlp(const float* x_gpu, float* y_gpu, int batch, int seq_len, int layer_idx){
    MlpBuffers &buf = get_mlp_buf(layer_idx);
    size_t tokens = (size_t)batch * seq_len;
    if (tokens > buf.max_tokens) {
        fprintf(stderr, "MLP buffer overflow\n");
        exit(EXIT_FAILURE);
    }
    ensure_act_capacity(buf, tokens * buf.intermediate_size);
    ensure_hidden_capacity(buf, tokens * buf.intermediate_size);

    int M = batch * seq_len;
    int N = buf.intermediate_size;
    int K = buf.hidden_size;

    launch_matmul_transposed(
        x_gpu, 
        buf.w1, 
        buf.gate, 
        M, 
        N, 
        K, 
        1.0f, buf.stream_gate
      );
    launch_matmul_transposed(
        x_gpu, 
        buf.w3, 
        buf.up, 
        M, 
        N, 
        K, 
        1.0f, buf.stream_up
      );

    CHECK_CUDA(cudaEventRecord(buf.event_gate, buf.stream_gate));
    CHECK_CUDA(cudaEventRecord(buf.event_up, buf.stream_up));
    CHECK_CUDA(cudaStreamWaitEvent(0, buf.event_gate, 0));
    CHECK_CUDA(cudaStreamWaitEvent(0, buf.event_up, 0));

    tensor_gpu_ops::silu(buf.gate, buf.gate_silu, tokens * buf.intermediate_size);

    tensor_gpu_ops::mul(buf.gate_silu, buf.up, buf.hidden, tokens * buf.intermediate_size);

    int outN = buf.hidden_size;
    int outK = buf.intermediate_size;

    launch_matmul_transposed(
        buf.hidden, 
        buf.w2, 
        y_gpu, 
        M, 
        outN, 
        outK, 
        1.0f, 0
    );
}

void mlp_finalize(int layer_idx){
    MlpBuffers &buf = get_mlp_buf(layer_idx);
    auto free_ptr = [](float *&ptr) {
        if (ptr) {
            CHECK_CUDA(cudaFree(ptr));
            ptr = nullptr;
        }
    };
    free_ptr(buf.gate);
    free_ptr(buf.gate_silu);
    free_ptr(buf.up);
    free_ptr(buf.hidden);
    free_ptr(buf.w1);
    free_ptr(buf.w2);
    free_ptr(buf.w3);
    buf.act_cap = buf.hidden_cap = 0;
    buf.hidden_size = buf.intermediate_size = 0;
    if (buf.streams_initialized) {
        CHECK_CUDA(cudaStreamDestroy(buf.stream_gate));
        CHECK_CUDA(cudaStreamDestroy(buf.stream_up));
        CHECK_CUDA(cudaEventDestroy(buf.event_gate));
        CHECK_CUDA(cudaEventDestroy(buf.event_up));
        buf.stream_gate = buf.stream_up = nullptr;
        buf.event_gate = buf.event_up = nullptr;
        buf.streams_initialized = false;
    }
}


} // namespace mlp_gpu_ops

namespace rmsnorm_gpu_ops{

void rmsnorm(const float *x_gpu, float *y_gpu, const float* weight_gpu,
             int batch, int seq_len, int hidden_size){
    int num_vecs = batch * seq_len;
    if (num_vecs == 0) return;
    int threads = std::min(256, ((hidden_size + 31) / 32) * 32);
    size_t shmem = threads * sizeof(float);
    rmsnorm_full_kernel<<<num_vecs, threads, shmem>>>(
        x_gpu, weight_gpu, RMS_NORM_EPS, y_gpu, hidden_size, num_vecs
    );
}

} // namespace rmsnorm_gpu_ops
