#pragma once

#include "tensor.h"
#include "config.h"
#include <vector>
#include <memory>
#include <mpi.h>

// RMSNorm Layer
class RMSNorm {
public:
    RMSNorm(const std::string& weight_file);
    ~RMSNorm();
    void forward(const Tensor& x, Tensor& y);
    void forward_gpu(const float *x_gpu, float *y_gpu, int batch, int seq_len, int hidden_size);

    const Tensor& weight() const { return weight_; }
    float* weight_gpu() const { return weight_gpu_; }
    
private:
    Tensor weight_;
    float* weight_gpu_ = nullptr;
};

// Rotary Position Embedding
class RotaryEmbedding {
public:
    RotaryEmbedding();
    void forward(size_t seq_len, Tensor& cos, Tensor& sin);
    
private:
    Tensor cos_cached_;
    Tensor sin_cached_;
    size_t max_seq_len_;
};

// MLP Layer (Feed-Forward Network)
class MLP {
public:
    MLP(const std::string& w1_file, const std::string& w2_file,
        const std::string& w3_file, int layer_idx = -1,
        int max_batch = 1, int max_seq_len = 1);
    ~MLP();
    void forward(const Tensor& x, Tensor& y);
    void forward_gpu(const float* x_gpu, float *y_gpu, int batch, int seq_len);

    const Tensor& w1() const { return w1_; }
    const Tensor& w2() const { return w2_; }
    const Tensor& w3() const { return w3_; }
    
private:
    Tensor w1_;  // up projection
    Tensor w3_;  // gate projection
    Tensor w2_;  // down projection
    int layer_idx_ = -1;
    bool gpu_initialized_ = false;
};

// Sparse MoE Block
class SparseMoeBlock {
public:
    SparseMoeBlock(int layer_idx, int ep_size, int ep_rank, MPI_Comm ep_comm, int max_tokens = 1);
    ~SparseMoeBlock();
    void forward(const Tensor& x, Tensor& y, Tensor& router_logits);
    void forward_gpu(const float *x_gpu, float* y_gpu, int batch, int seq_len);
    
private:
    Tensor gate_;  // router
    std::vector<MLP> experts_;
    Tensor expert_bias_;  // optional
    int layer_idx_ = -1;
    int expert_start_ = 0;
    int local_num_experts_ = 0;
    bool gpu_initialized_ = false;
    
    void route_tokens(const Tensor& router_logits, std::vector<int>& top_k_indices,
                     std::vector<float>& top_k_weights);
};

// Multi-Head Attention
class Attention {
public:
    Attention(int layer_idx, int max_batch = 1, int max_seq_len = 1);
    ~Attention();
    void forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                 const Tensor* attention_mask, Tensor& output);
    void forward_gpu(const float *x_gpu, const float *cos_gpu, const float *sin_gpu, float* output_gpu, int batch, int seq_len);
    
private:
    Tensor q_proj_;
    Tensor k_proj_;
    Tensor v_proj_;
    Tensor o_proj_;
    std::unique_ptr<RMSNorm> q_layernorm_;
   std::unique_ptr<RMSNorm> k_layernorm_;
    int layer_idx_;
    bool gpu_initialized_ = false;
};

// Short Convolution (Mamba-style)
class ShortConv {
public:
    ShortConv(int layer_idx, int max_batch = 1, int max_seq_len = 1);
    ~ShortConv();
    void forward(const Tensor& x, Tensor& y);
    void forward_gpu(const float *x_gpu, float *y_gpu, int batch, int seq_len);
    
private:
    Tensor conv_weight_;
    Tensor conv_bias_;
    Tensor in_proj_weight_;
    Tensor in_proj_bias_;
    Tensor out_proj_weight_;
    Tensor out_proj_bias_;
    int layer_idx_;
    bool gpu_initialized_ = false;
};

// Decoder Layer
class DecoderLayer {
public:
    DecoderLayer(int layer_idx, bool is_attention_layer, int ep_size, int ep_rank,
                 MPI_Comm ep_comm, int max_batch = 1, int seq_len = 1);
    ~DecoderLayer();
    void forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                 const Tensor* attention_mask, Tensor& output);
    void forward_gpu(const float *x_gpu, const float *cos_gpu, const float *sin_gpu, float *output_gpu, int batch, int seq_len);
    void set_workspace(float* normed_input, float* attn_out,
                       float* hidden_states, float* normed_hidden,
                       float* ffn_out);
    
    bool is_attention_layer() const { return is_attention_layer_; }
    
private:
    int layer_idx_;
    bool is_attention_layer_;
    
    // Components
    std::unique_ptr<RMSNorm> input_layernorm_;
    std::unique_ptr<RMSNorm> post_attention_layernorm_;
    
    // Either attention or conv
    std::unique_ptr<Attention> self_attn_;
    std::unique_ptr<ShortConv> short_conv_;
    
    // Either MoE block (layers >= 2) or dense MLP (layers 0-1)
    std::unique_ptr<SparseMoeBlock> moe_block_;
    std::unique_ptr<MLP> dense_mlp_;

    int max_batch_ = 1;
    int max_seq_len_ = 1;
    float* normed_input_gpu_ = nullptr;
    float* attn_out_gpu_ = nullptr;
    float* hidden_states_gpu_ = nullptr;
    float* normed_hidden_gpu_ = nullptr;
    float* ffn_out_gpu_ = nullptr;
};

namespace tensor_gpu_ops{
void add(const float* d_a, const float* d_b, float* d_c, int n);
void mul(const float* d_a, const float* d_b, float* d_c, int n);
void silu(const float* d_a, float* d_c, int n);


void matmul_transposed_host(const float* A, const float* B, float* C,
                            int M, int N, int K, float scale);
}


namespace attn_gpu_ops{
void attn_initialize(int layer_idx, int num_heads, int head_dim, int num_kv_heads,
                     const float *q_proj, const float *k_proj,
                     const float *v_proj, const float *o_proj,
                     const float *q_norm, const float *k_norm,
                     int max_batch = 1, int max_seq_len = 1);
void attn(const float *x, const float *cos, const float *sin,
          float *output, int batch, int seq_len, int layer_idx);
void attn_finalize(int layer_idx);

} // attn_gpu_ops

namespace conv_gpu_ops{
void conv_initialize(int layer_idx, int hidden_size, int kernel_size,
                     const float *conv_weight, const float *in_proj_weight, const float *out_proj_weight,
                     int max_batch = 1, int max_seq_len = 1);
void conv(const float *x, float *output, int batch, int seq_len, int layer_idx, int hidden_size, int kernel_size);
void conv_finalize(int layer_idx);
} // conv_gpu_ops


namespace moe_gpu_ops{

void moe_initialize(int layer_idx, int hidden_size, int num_experts,
                    int num_experts_per_tok, int expert_hidden_size,
                    const float *gate, float **expert_w1, float **expert_w2, float **expert_w3, const float *expert_bias,
                    int expert_offset, int local_num_experts, int max_tokens, MPI_Comm ep_comm);
void moe(const float *x, float *output, int batch, int seq_len,
         int layer_idx, int expert_offset, int local_num_experts);
void moe_finalize(int layer_idx);

} // moe_gpu_ops

namespace mlp_gpu_ops{

void mlp_initialize(int layer_idx, int hidden_size, int intermediate_size,
                    const float* w1, const float* w2, const float* w3,
                    int max_batch = 1, int max_seq_len = 1);
void mlp(const float* x, float* y, int batch, int seq_len, int layer_idx);
void mlp_finalize(int layer_idx);


} // mlp_gpu_ops

namespace rmsnorm_gpu_ops{

void rmsnorm(const float *x_gpu, float *y_gpu, const float* weight_gpu,
             int batch, int seq_len, int hidden_size);

} // rmsnorm_gpu_ops

