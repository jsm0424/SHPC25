#include "attn.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

#define BLOCK_WIDTH 16
#define WPT 4
#define RTS (BLOCK_WIDTH/WPT)
#define CEIL_DIV(M, N) ((M) + (N)-1) / (N)

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)



__global__ void matmul_kernel(
  const float *A, 
  const float *B, 
  float *C,
  int M, int N, int K, float scale
){

  __shared__ float As[BLOCK_WIDTH][BLOCK_WIDTH];
  __shared__ float Bs[BLOCK_WIDTH][BLOCK_WIDTH+1];                  
  
  const int globalCol = BLOCK_WIDTH * blockIdx.x + threadIdx.x; // col
  const int globalRow = BLOCK_WIDTH * blockIdx.y + threadIdx.y; // row

  const int col = threadIdx.x;
  const int row = threadIdx.y;

  // initialize var
  const int numTiles = CEIL_DIV(K, BLOCK_WIDTH);
  float temp[WPT] = {0.0f};

  for(int t=0;t<numTiles;t++){
    const int ACol = BLOCK_WIDTH * t + col; const int ARow = globalRow;
    const int BCol = globalCol; const int BRow = BLOCK_WIDTH * t + row;
    
    // load to shared memory
    for(int w=0;w<WPT;w++){
      As[row+w*RTS][col] = (ARow + w*RTS < M && ACol < K) ? A[(ARow + w*RTS) * K + ACol] : 0.0f;
      Bs[row+w*RTS][col] = (BRow + w*RTS < K && BCol < N) ? B[(BRow + w*RTS) * N + BCol] : 0.0f;
    }
    
    __syncthreads();

    // computation
    for(int k=0;k<BLOCK_WIDTH;k++){
      for(int w=0;w<WPT;w++){
        temp[w] += As[row+w*RTS][k] * Bs[k][col];
      }
    }
    __syncthreads();
  }

  for(int w=0; w<WPT;w++){
    if((globalRow + w*RTS) < M && globalCol < N) {
      C[(globalRow+w*RTS)*N + globalCol] = scale * temp[w];
    }
  }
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

  const uint innerRowB = threadIdx.x / (BN / 4);
  const uint innerColB = threadIdx.x % (BN / 4);
  constexpr uint rowStrideB = NUM_THREADS / (BN / 4);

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

    // Load B tile but interpret B as [N x K]
    for (uint offset = 0; offset + rowStrideB <= BK; offset += rowStrideB) {
      uint rowInTile = innerRowB + offset;
      uint colInTile = innerColB * 4;

      uint globalK = bkIdx + rowInTile;             // K dimension
      uint globalN = tileCol * BN + colInTile;      // N dimension

      float4 tmp = {0.f,0.f,0.f,0.f};
      bool validK = (globalK < K);

      if (validK && globalN + 3 < N) {
        // Note: B is N x K, so index = n * K + k
        tmp.x = B[(globalN + 0) * K + globalK];
        tmp.y = B[(globalN + 1) * K + globalK];
        tmp.z = B[(globalN + 2) * K + globalK];
        tmp.w = B[(globalN + 3) * K + globalK];
      } else if (validK) {
        if (globalN + 0 < N) tmp.x = B[(globalN + 0) * K + globalK];
        if (globalN + 1 < N) tmp.y = B[(globalN + 1) * K + globalK];
        if (globalN + 2 < N) tmp.z = B[(globalN + 2) * K + globalK];
        if (globalN + 3 < N) tmp.w = B[(globalN + 3) * K + globalK];
      }

      reinterpret_cast<float4 *>(&Bs[rowInTile * BN + colInTile])[0] = tmp;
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
    // We launch (BlockSize / 32) warps per block.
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

    // Shared Memory to hold Q, K, V for this warp
    // We need separate storage for every warp in the block
    extern __shared__ float smem[];
    // Partition shared memory: Each warp needs space.
    // Size needed per warp: 
    // Q: 16*64, K: 16*64, V: 16*64. Total 3KB per warp. 
    // If block is 128 threads (4 warps), we need ~12KB. This fits easily.
    int head_storage = seq_len * head_dim;
    float* warp_smem = smem + warpId * (3 * head_storage);
    float* s_Q = warp_smem;
    float* s_K = s_Q + head_storage;
    float* s_V = s_K + head_storage;

    // ----------------------------------------------------
    // 2. Cooperative Load Q, K, V into Shared Memory
    // ----------------------------------------------------
    // Total floats to load per buffer: 16 * 64 = 1024.
    // 32 threads in a warp. Each thread loads 1024 / 32 = 32 floats.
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
        // We have `attn_prob` for Q[i] against all K (which is 16 weights).
        // We need to calculate: Output[i, :] = sum(attn_prob[j] * V[j, :])
        
        // We have 16 attn_probs distributed across threads 0..15.
        // We need to compute 64 output elements (HEAD_DIM).
        // Let's use all 32 threads to compute the 64 elements of the output row.
        
        // Each thread calculates 2 elements of the output row `i`.
        // Thread 0 handles d=0 and d=32.
        // Thread 1 handles d=1 and d=33...
        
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


static float *x_gpu, *cos_gpu, *sin_gpu;
static float *q_proj_gpu, *k_proj_gpu, *v_proj_gpu, *o_proj_gpu;
static float *q_norm_gpu, *k_norm_gpu, *output_gpu;
static float *q_proj_out_gpu, *k_proj_out_gpu, *v_proj_out_gpu;
static float *q_normed_gpu, *k_normed_gpu;
static float *q_transposed_gpu, *k_transposed_gpu, *k_repeated_gpu, *v_transposed_gpu;
static float *attn_scores_gpu, *attn_out_gpu, *attn_out_transposed_gpu;

static cudaStream_t stream_q, stream_k, stream_v;

void attn_initialize(int batch, int seq_len, int num_heads, int head_dim, int num_kv_heads,
                     float *cos, float *sin, float *q_proj, float *k_proj, 
                     float *v_proj, float *o_proj, float *q_norm, float *k_norm) {
    int hidden_size = num_heads * head_dim;
    
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&cos_gpu, seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sin_gpu, seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_proj_gpu, num_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&o_proj_gpu, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_norm_gpu, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_norm_gpu, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&q_proj_out_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_normed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_normed_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&q_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_transposed_gpu, batch * num_kv_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_repeated_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_scores_gpu, batch * num_heads * seq_len * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_out_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_out_transposed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(cos_gpu, cos, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sin_gpu, sin, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(q_proj_gpu, q_proj, num_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(k_proj_gpu, k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(v_proj_gpu, v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(o_proj_gpu, o_proj, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(q_norm_gpu, q_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(k_norm_gpu, k_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaStreamCreate(&stream_q));
    CHECK_CUDA(cudaStreamCreate(&stream_k));
    CHECK_CUDA(cudaStreamCreate(&stream_v));
}

void attn(float *x, float *cos, float *sin, float *q_proj, float *k_proj, 
          float *v_proj, float *o_proj, float *q_norm, float *k_norm, 
          float *output, int batch, int seq_len, int num_heads, 
          int head_dim, int num_kv_heads) {
    
    int hidden_size = num_heads * head_dim;
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    
    // TODO: Implement attention operation
    // (1) Project Q, K, V : x @ weight^T
    {
      launch_matmul_transposed(
        x_gpu, 
        q_proj_gpu, 
        q_proj_out_gpu, 
        batch * seq_len, 
        num_heads * head_dim, 
        hidden_size, 
        1.0f, stream_q
      );

      launch_matmul_transposed(
        x_gpu, 
        k_proj_gpu, 
        k_proj_out_gpu, 
        batch * seq_len, 
        num_kv_heads * head_dim, 
        hidden_size, 
        1.0f, stream_k
      );

      launch_matmul_transposed(
        x_gpu, 
        v_proj_gpu, 
        v_proj_out_gpu, 
        batch * seq_len, 
        num_kv_heads * head_dim, 
        hidden_size, 
        1.0f, stream_v
      );
    }


    // (2) Apply RMS norm to Q and K
    {
      const float eps = 1e-5f;

      dim3 block_q_rms(head_dim);
      dim3 grid_q_rms(num_heads, seq_len, batch);
      size_t shmem_q = head_dim * sizeof(float);
      
      rmsnorm_kernel<<<grid_q_rms, block_q_rms, shmem_q>>>(
        q_proj_out_gpu, 
        q_norm_gpu, 
        eps, 
        q_normed_gpu, 
        batch, 
        seq_len, 
        num_heads, 
        head_dim
      );

      dim3 block_k_rms(head_dim);
      dim3 grid_k_rms(num_kv_heads, seq_len, batch);
      size_t shmem_k = head_dim * sizeof(float);

      rmsnorm_kernel<<<grid_k_rms, block_k_rms, shmem_k>>>(
        k_proj_out_gpu, 
        k_norm_gpu, 
        eps, 
        k_normed_gpu, 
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

      apply_rotary_pos_emb_kernel<<<grid, block>>>(
        q_normed_gpu, 
        cos_gpu, 
        sin_gpu,
        q_transposed_gpu, 
        batch, 
        seq_len, 
        num_heads,
        head_dim
      );

      dim3 block_k_rope(half);
      dim3 grid_k_rope(num_kv_heads, seq_len, batch);

      apply_rotary_pos_emb_kernel<<<grid_k_rope, block_k_rope>>>(
        k_normed_gpu, cos_gpu, sin_gpu, k_transposed_gpu, batch, seq_len, num_kv_heads, head_dim
      );
    }
    

    // (4) Repeat K, V for GQA
    {
      dim3 block(head_dim);
      dim3 grid(num_kv_heads, seq_len, batch);

      repeat_kv_kernel<<<grid, block>>>(
        k_transposed_gpu, 
        v_proj_out_gpu, 
        k_repeated_gpu, 
        v_transposed_gpu, 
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
        q_transposed_gpu,
        k_repeated_gpu,
        v_transposed_gpu,
        attn_out_gpu,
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
          attn_out_gpu,
          attn_out_transposed_gpu,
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
        attn_out_transposed_gpu, 
        o_proj_gpu, 
        output_gpu, 
        M, 
        N, 
        K, 
        1.0f, 
        0
      );
    }

    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void attn_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(cos_gpu));
    CHECK_CUDA(cudaFree(sin_gpu));
    CHECK_CUDA(cudaFree(q_proj_gpu));
    CHECK_CUDA(cudaFree(k_proj_gpu));
    CHECK_CUDA(cudaFree(v_proj_gpu));
    CHECK_CUDA(cudaFree(o_proj_gpu));
    CHECK_CUDA(cudaFree(q_norm_gpu));
    CHECK_CUDA(cudaFree(k_norm_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    CHECK_CUDA(cudaFree(q_proj_out_gpu));
    CHECK_CUDA(cudaFree(k_proj_out_gpu));
    CHECK_CUDA(cudaFree(v_proj_out_gpu));
    CHECK_CUDA(cudaFree(q_normed_gpu));
    CHECK_CUDA(cudaFree(k_normed_gpu));
    CHECK_CUDA(cudaFree(q_transposed_gpu));
    CHECK_CUDA(cudaFree(k_transposed_gpu));
    CHECK_CUDA(cudaFree(k_repeated_gpu));
    CHECK_CUDA(cudaFree(v_transposed_gpu));
    CHECK_CUDA(cudaFree(attn_scores_gpu));
    CHECK_CUDA(cudaFree(attn_out_gpu));
    CHECK_CUDA(cudaFree(attn_out_transposed_gpu));

    CHECK_CUDA(cudaStreamDestroy(stream_q));
    CHECK_CUDA(cudaStreamDestroy(stream_k));
    CHECK_CUDA(cudaStreamDestroy(stream_v));
}
