#include "moe.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>
#include <cmath>

#define BLOCK_WIDTH 16
#define WPT 4
#define RTS (BLOCK_WIDTH/WPT)
#define CEIL_DIV(M, N) ((M) + (N)-1) / (N)

#define MAX_EXPERTS 32
#define MAX_TOPK 4
#define MAX_EXPERT_HIDDEN_SIZE 1792
#define MAX_HIDDEN_SIZE 2048

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

// Helper function for SiLU activation
__device__ __forceinline__ float silu_device(float x) {
    return x / (1.0f + expf(-x));
}

// MoE configuration flags (match src/model.cu behavior)
static const float ROUTED_SCALING_FACTOR = 1.0f;
static const bool NORM_TOPK_PROB = true;
static const bool USE_EXPERT_BIAS = true;

__global__ void matmul_transposed_kernel(
    const float *__restrict__ A, 
    const float *__restrict__ B, 
    float *__restrict__ C, 
    int M, int N, int K, float scale
){
    __shared__ float As[BLOCK_WIDTH][BLOCK_WIDTH];    
    __shared__ float Bs[BLOCK_WIDTH][BLOCK_WIDTH+1]; 

    // Thread Identifiers
    const int bx = blockIdx.x; 
    const int by = blockIdx.y;
    const int tx = threadIdx.x; // 0..15
    const int ty = threadIdx.y; // 0..3

    const int tid = ty * BLOCK_WIDTH + tx; 

    // Output Coordinates (Top-Left of the tile)
    const int row_start = by * BLOCK_WIDTH; // M dimension
    const int col_start = bx * BLOCK_WIDTH; // N dimension (Rows of B)

    float acc[WPT] = {0.0f};

    const int numTiles = CEIL_DIV(K, BLOCK_WIDTH);

    for (int t = 0; t < numTiles; ++t) {
        const int k_start = t * BLOCK_WIDTH;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int load_idx = tid + i * 64; 
            int r = load_idx / BLOCK_WIDTH; // Row inside tile
            int c = load_idx % BLOCK_WIDTH; // Col inside tile

            int global_r = row_start + r;
            int global_c = k_start + c;

            float val = 0.0f;
            if (global_r < M && global_c < K) {
                val = A[global_r * K + global_c];
            }
            As[r][c] = val;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int load_idx = tid + i * 64;
            int r = load_idx / BLOCK_WIDTH;
            int c = load_idx % BLOCK_WIDTH;

            int global_r = col_start + r;
            int global_c = k_start + c;

            float val = 0.0f;

            if (global_r < N && global_c < K) {
                val = B[global_r * K + global_c];
            }

            Bs[r][c] = val; 
        }

        __syncthreads();
        
        #pragma unroll
        for (int k = 0; k < BLOCK_WIDTH; ++k) {
            #pragma unroll
            for (int w = 0; w < WPT; ++w) {
                acc[w] += As[ty + w * RTS][k] * Bs[tx][k];
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int w = 0; w < WPT; ++w) {
        int global_row = row_start + ty + w * RTS;
        int global_col = col_start + tx;

        if (global_row < M && global_col < N) {
            C[global_row * N + global_col] = scale * acc[w];
        }
    }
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

  float routing_weights[MAX_EXPERTS];
  float scores[MAX_EXPERTS];

  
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
  float selected_weights[MAX_TOPK];
  int   selected_idx[MAX_TOPK];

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


#define WARP_SIZE 32

// Helper: Warp Shuffle Reduction (Sum)
__device__ __forceinline__ float warpReduceSum(float val) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    val += __shfl_down_sync(0xffffffff, val, offset);
  return val;
}

__global__ void process_experts_kernel(
    const float *__restrict__ x,
    const int *__restrict__ top_k_indices,
    const float *__restrict__ top_k_weights,
    float *__restrict__ output,
    const float * const * __restrict__ expert_w1,
    const float * const * __restrict__ expert_w2,
    const float * const * __restrict__ expert_w3,
    int num_tokens, int num_experts_per_tok,
    int hidden_size, int expert_hidden_size
){
    // 1. Setup Logic
    // One Block handles ONE (Token, Expert) pair.
    int t = blockIdx.x;              // Token index
    int k_pos = blockIdx.y;          // Top-K Expert Index
    
    // Safety check
    if(t >= num_tokens || k_pos >= num_experts_per_tok) return;

    // Identify the expert
    int expert_idx = top_k_indices[t * num_experts_per_tok + k_pos];
    float routing_weight = top_k_weights[t * num_experts_per_tok + k_pos];

    // Weight Pointers
    const float *W1 = expert_w1[expert_idx];
    const float *W2 = expert_w2[expert_idx];
    const float *W3 = expert_w3[expert_idx];

    // Input Pointer
    const float *x_t = x + t * hidden_size;

    // Shared Memory
    __shared__ float s_x[MAX_HIDDEN_SIZE];           // Cached Input
    __shared__ float s_gate[MAX_EXPERT_HIDDEN_SIZE]; // Intermediate Activation

    int tid = threadIdx.x;
    int lane_id = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    const float4* x_src_4 = reinterpret_cast<const float4*>(x_t);
    float4* s_x_dst_4 = reinterpret_cast<float4*>(s_x);
    int num_vec = hidden_size / 4;

    for (int i = tid; i < num_vec; i += blockDim.x) {
        s_x_dst_4[i] = x_src_4[i];
    }
    __syncthreads();

    
    for (int row = warp_id; row < expert_hidden_size; row += num_warps) {
        float sum_w1 = 0.0f;
        float sum_w3 = 0.0f;
        for (int i = lane_id; i < hidden_size; i += WARP_SIZE) {
            float val_x = s_x[i];
            sum_w1 += W1[row * hidden_size + i] * val_x;
            sum_w3 += W3[row * hidden_size + i] * val_x;
        }

        sum_w1 = warpReduceSum(sum_w1);
        sum_w3 = warpReduceSum(sum_w3);

        if (lane_id == 0) {
            float silu_val = sum_w1 / (1.0f + expf(-sum_w1));
            s_gate[row] = silu_val * sum_w3;
        }
    }
    __syncthreads();

    for (int h = warp_id; h < hidden_size; h += num_warps) {
        float sum_w2 = 0.0f;

        for (int i = lane_id; i < expert_hidden_size; i += WARP_SIZE) {
            float val_gate = s_gate[i];
            
            sum_w2 += W2[h * expert_hidden_size + i] * val_gate;
        }

        sum_w2 = warpReduceSum(sum_w2);

        if (lane_id == 0) {
            atomicAdd(&output[t * hidden_size + h], sum_w2 * routing_weight);
        }
    }
}

static float *x_gpu, *gate_gpu, *expert_bias_gpu, *output_gpu;
static float **expert_w1_gpu, **expert_w2_gpu, **expert_w3_gpu;
static float **expert_w1_gpu_ptrs, **expert_w2_gpu_ptrs, **expert_w3_gpu_ptrs;
static int g_num_experts = 0;

// new init
static float *router_logits_gpu; // step 1
static int *top_k_indices_gpu;
static float *top_k_weights_gpu; // step 2



void moe_initialize(int batch, int seq_len, int hidden_size, int num_experts, 
                   int num_experts_per_tok, int expert_hidden_size,
                   float *gate, float **expert_w1, float **expert_w2, float **expert_w3, float *expert_bias) {
    g_num_experts = num_experts;
    
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_gpu, num_experts * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&expert_bias_gpu, num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));

    // new malloc
    CHECK_CUDA(cudaMalloc(&router_logits_gpu, batch * seq_len * num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&top_k_indices_gpu, batch * seq_len * num_experts_per_tok * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&top_k_weights_gpu, batch * seq_len * num_experts_per_tok * sizeof(float)));
    
    // Allocate expert weights
    expert_w1_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w2_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w3_gpu = (float**)malloc(num_experts * sizeof(float*));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMalloc(&expert_w1_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w2_gpu[i], hidden_size * expert_hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w3_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
    }
    
    // Allocate device array of pointers
    CHECK_CUDA(cudaMalloc(&expert_w1_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w2_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w3_gpu_ptrs, num_experts * sizeof(float*)));
    
    CHECK_CUDA(cudaMemcpy(expert_w1_gpu_ptrs, expert_w1_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w2_gpu_ptrs, expert_w2_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w3_gpu_ptrs, expert_w3_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(gate_gpu, gate, num_experts * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_bias_gpu, expert_bias, num_experts * sizeof(float), cudaMemcpyHostToDevice));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMemcpy(expert_w1_gpu[i], expert_w1[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w2_gpu[i], expert_w2[i], hidden_size * expert_hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w3_gpu[i], expert_w3[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    }
}

void moe(float *x, float *gate, float **expert_w1, float **expert_w2, float **expert_w3,
         float *expert_bias, float *output, int batch, int seq_len, int hidden_size, 
         int num_experts, int num_experts_per_tok, int expert_hidden_size) {
    
    int num_tokens = batch * seq_len;
    
    // Initialize output to zero
    memset(output, 0, num_tokens * hidden_size * sizeof(float));
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, num_tokens * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(output_gpu, 0, num_tokens * hidden_size * sizeof(float)));
    
    // TODO: Implement MoE operation

    // Step 1: Compute router logits: x @ gate^T
    {
      int M = num_tokens;
      int N = num_experts;
      int K = hidden_size;
      dim3 block(BLOCK_WIDTH, BLOCK_WIDTH/WPT, 1);
      dim3 grid(
        CEIL_DIV(N, BLOCK_WIDTH), 
        CEIL_DIV(M, BLOCK_WIDTH), 
        1
      );
      matmul_transposed_kernel<<<grid, block>>>(
        x_gpu, 
        gate_gpu, 
        router_logits_gpu, 
        M, 
        N, 
        K, 
        1.0f
      );
    }


    // Step 2: Route tokens - apply sigmoid and select top-k
    
    {
      int threads = 512;
      dim3 block(threads);
      dim3 grid(
        CEIL_DIV(num_tokens, threads)
      );
      route_tokens_kernel<<<grid, block>>>(
        router_logits_gpu, 
        expert_bias_gpu, 
        top_k_indices_gpu, 
        top_k_weights_gpu, 
        num_tokens, 
        num_experts, 
        num_experts_per_tok
      );
    }

    // Step 4: Process each token through selected experts
    {
      dim3 grid(num_tokens, num_experts_per_tok);
      int block_size = 512;
      process_experts_kernel<<<grid, block_size>>>(
          x_gpu,
          top_k_indices_gpu,
          top_k_weights_gpu,
          output_gpu,
          expert_w1_gpu_ptrs,
          expert_w2_gpu_ptrs,
          expert_w3_gpu_ptrs,
          num_tokens,
          num_experts_per_tok,
          hidden_size,
          expert_hidden_size);
    }

    // Copy output back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, num_tokens * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void moe_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(gate_gpu));
    CHECK_CUDA(cudaFree(expert_bias_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    
    for (int i = 0; i < g_num_experts; i++) {
        CHECK_CUDA(cudaFree(expert_w1_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w2_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w3_gpu[i]));
    }
    
    CHECK_CUDA(cudaFree(expert_w1_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w2_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w3_gpu_ptrs));
    
    free(expert_w1_gpu);
    free(expert_w2_gpu);
    free(expert_w3_gpu);

    // new free
    CHECK_CUDA(cudaFree(router_logits_gpu));
    CHECK_CUDA(cudaFree(top_k_indices_gpu));
    CHECK_CUDA(cudaFree(top_k_weights_gpu));


}