#include "conv.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define KERNEL_MAX_SIZE 4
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

// conv.cu (place near the existing kernel definitions)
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

__global__ void element_wise_mul_kernel(
  const float *x_in,
  const float *y_in,
  float *z_out,
  int length 
){
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  if(i >= length) return;

  z_out[i] = x_in[i] * y_in[i];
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

  float conv_history[KERNEL_MAX_SIZE] = {0.0f};

  float local_conv_weights[KERNEL_MAX_SIZE];
  for(int k=0; k<kernel_size; ++k) {
    local_conv_weights[k] = conv_weight[h * kernel_size + k];
  }

  for(int s=0;s<seq_len;s++){
    int base_idx = b * seq_len * 3 * hidden_size + s * 3 * hidden_size + h;

    float val_B = in_proj_out[base_idx];
    float val_C = in_proj_out[base_idx + hidden_size];
    float val_gate = in_proj_out[base_idx + 2 * hidden_size];


    float bx = val_B * val_gate;

    for(int k=KERNEL_MAX_SIZE - 1;k>0;k--){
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

static float *x_gpu, *conv_weight_gpu, *in_proj_weight_gpu, *out_proj_weight_gpu, *output_gpu;
static float *in_proj_out_gpu, *BCx_gpu; // step 1, 2
static float *B_gpu, *C_gpu, *x_gate_gpu, *Bx_gpu; // step 3, 4
static float *conv_out_gpu, *y_pre_gpu, *y_pre_transposed_gpu; // step 5, 6, 7

void conv_initialize(int batch, int seq_len, int hidden_size, int kernel_size,
                     float *conv_weight, float *in_proj_weight, float *out_proj_weight) {
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_weight_gpu, hidden_size * kernel_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&in_proj_weight_gpu, 3 * hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&out_proj_weight_gpu, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));

    //new malloc
    CHECK_CUDA(cudaMalloc(&in_proj_out_gpu, batch * seq_len * 3 * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&BCx_gpu, batch * 3 * hidden_size * seq_len * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&B_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&C_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&x_gate_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&Bx_gpu, batch * hidden_size * seq_len * sizeof(float)));
    

    CHECK_CUDA(cudaMalloc(&conv_out_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_transposed_gpu, batch * seq_len * hidden_size * sizeof(float)));

    // memset
    CHECK_CUDA(cudaMemset(conv_out_gpu, 0, batch * hidden_size * seq_len * sizeof(float)));

    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(conv_weight_gpu, conv_weight, hidden_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(in_proj_weight_gpu, in_proj_weight, 3 * hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(out_proj_weight_gpu, out_proj_weight, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
}

void conv(float *x, float *conv_weight, float *in_proj_weight, float *out_proj_weight,
          float *output, int batch, int seq_len, int hidden_size, int kernel_size) {
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    // int intermediate_size = 3 * hidden_size;
    
    // TODO: Implement convolution operation

    // Step 1: in_proj: (batch, seq_len, hidden_size) -> (batch, seq_len, 3*hidden_size)

    launch_matmul_transposed(x_gpu, in_proj_weight_gpu, in_proj_out_gpu,
                         batch * seq_len, 3 * hidden_size, hidden_size, 1.0f, 0);

    {
      dim3 block(256, 1);
      dim3 grid(
        CEIL_DIV(hidden_size, block.x),
        CEIL_DIV(batch, block.y)
      );
      fused_conv_kernel<<<grid, block>>>(
        in_proj_out_gpu, conv_weight_gpu, y_pre_transposed_gpu, 
        batch, seq_len, hidden_size, kernel_size
      );
    }


    launch_matmul_transposed(y_pre_transposed_gpu, out_proj_weight_gpu, output_gpu,
                         batch * seq_len, hidden_size, hidden_size, 1.0f, 0);

    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void conv_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(conv_weight_gpu));
    CHECK_CUDA(cudaFree(in_proj_weight_gpu));
    CHECK_CUDA(cudaFree(out_proj_weight_gpu));
    CHECK_CUDA(cudaFree(output_gpu));

    CHECK_CUDA(cudaFree(in_proj_out_gpu));
    CHECK_CUDA(cudaFree(BCx_gpu));
    CHECK_CUDA(cudaFree(B_gpu));
    CHECK_CUDA(cudaFree(C_gpu));
    CHECK_CUDA(cudaFree(x_gate_gpu));
    CHECK_CUDA(cudaFree(Bx_gpu));
    CHECK_CUDA(cudaFree(conv_out_gpu));
    CHECK_CUDA(cudaFree(y_pre_gpu));
    CHECK_CUDA(cudaFree(y_pre_transposed_gpu));
}