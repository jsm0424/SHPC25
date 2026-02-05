#include "model.h"
#include "model_loader.h"
#include "config.h"
#include "layer.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstring>
#include <stdexcept>
#include <mpi.h>
#include <cuda_runtime.h>

// Global model loader (definition)
std::unique_ptr<ModelLoader> g_model_loader;

namespace {

__global__ void gather_embeddings_kernel(
    const int* __restrict__ input_ids,
    const float* __restrict__ embeddings,
    float* __restrict__ hidden_states,
    int num_tokens,
    int hidden_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(num_tokens) * hidden_size;
    if (idx >= total) return;
    int token_idx = idx / hidden_size;
    int hidden_idx = idx % hidden_size;
    int token_id = input_ids[token_idx];
    hidden_states[idx] = embeddings[(size_t)token_id * hidden_size + hidden_idx];
}

__global__ void gather_last_token_kernel(
    const float* __restrict__ hidden_states,
    float* __restrict__ last_hidden,
    int batch,
    int seq_len,
    int hidden_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(batch) * hidden_size;
    if (idx >= total) return;
    int b = idx / hidden_size;
    int h = idx % hidden_size;
    size_t src_index = ((size_t)b * seq_len + (seq_len - 1)) * hidden_size + h;
    last_hidden[idx] = hidden_states[src_index];
}

void launch_embedding_lookup(
    const int* input_ids_gpu,
    const float* embed_gpu,
    float* hidden_gpu,
    int num_tokens,
    int hidden_size) {
    size_t total = static_cast<size_t>(num_tokens) * hidden_size;
    if (total == 0) return;
    constexpr int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    gather_embeddings_kernel<<<blocks, threads>>>(
        input_ids_gpu, embed_gpu, hidden_gpu, num_tokens, hidden_size);
}

void launch_last_token_gather(
    const float* hidden_states_gpu,
    float* last_hidden_gpu,
    int batch,
    int seq_len,
    int hidden_size) {
    size_t total = static_cast<size_t>(batch) * hidden_size;
    if (total == 0) return;
    constexpr int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    gather_last_token_kernel<<<blocks, threads>>>(
        hidden_states_gpu, last_hidden_gpu, batch, seq_len, hidden_size);
}

} // namespace

extern void launch_matmul_transposed(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    float scale,
    cudaStream_t stream);

// ============================================================================
// Small Block Implementations
// ============================================================================

// RMSNorm implementation
RMSNorm::RMSNorm(const std::string& weight_file) {
    weight_ = Tensor::load_from_file(weight_file);

    int hidden_size = weight_.size(0);
    CHECK_CUDA(cudaMalloc(&weight_gpu_, hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(weight_gpu_, weight_.data(),
                          hidden_size * sizeof(float),
                          cudaMemcpyHostToDevice));
}

RMSNorm::~RMSNorm() {
    if (weight_gpu_) {
        CHECK_CUDA(cudaFree(weight_gpu_));
        weight_gpu_ = nullptr;
    }
}

void RMSNorm::forward(const Tensor& x, Tensor& y) {
    tensor_ops::rms_norm(x, weight_, RMS_NORM_EPS, y);
}

void RMSNorm::forward_gpu(const float *x_gpu, float *y_gpu, int batch, int seq_len, int hidden_size){
    rmsnorm_gpu_ops::rmsnorm(
        x_gpu, y_gpu, weight_gpu_, batch, seq_len, hidden_size
    );
}


// RotaryEmbedding implementation
RotaryEmbedding::RotaryEmbedding() : max_seq_len_(MAX_POSITION_EMBEDDINGS) {
    cos_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    sin_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    tensor_ops::compute_rope_embeddings(HEAD_DIM, max_seq_len_, ROPE_THETA, 
                                       cos_cached_, sin_cached_);
}

void RotaryEmbedding::forward(size_t seq_len, Tensor& cos, Tensor& sin) {
    // Return cached values for the given sequence length
    // cos, sin should be: (seq_len, head_dim)
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < seq_len; i++) {
        for (size_t j = 0; j < HEAD_DIM; j++) {
            cos.at(i, j) = cos_cached_.at(i, j);
            sin.at(i, j) = sin_cached_.at(i, j);
        }
    }
}
/////////////////////////////////////////////////////////////////////////////

// ============================================================================
// Large Block Implementations - Complex layers and modules
// ============================================================================




// MLP (Feed-Forward Network) implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file,
         int layer_idx, int max_batch, int max_seq_len)
    : layer_idx_(layer_idx) {
    w1_ = Tensor::load_from_file(w1_file);
    w2_ = Tensor::load_from_file(w2_file);
    w3_ = Tensor::load_from_file(w3_file);

    // If this MLP is a MoE expert (path contains ".experts."), we DO NOT
    // initialize the MLP GPU buffers. Those experts are handled by moe_gpu_ops.
    if (w1_file.find(".experts.") == std::string::npos && layer_idx_ >= 0) {
        mlp_gpu_ops::mlp_initialize(
            layer_idx_,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            w1_.data(),
            w2_.data(),
            w3_.data(),
            max_batch,
            max_seq_len
        );
        gpu_initialized_ = true;
    }
}

void MLP::forward_gpu(const float *x_gpu, float *y_gpu, int batch, int seq_len){
    if (!gpu_initialized_) {
        throw std::runtime_error("Dense MLP GPU buffers not initialized.");
    }
    mlp_gpu_ops::mlp(
        x_gpu, y_gpu,
        batch, seq_len, layer_idx_
    );
}

MLP::~MLP() {
    if (gpu_initialized_) {
        mlp_gpu_ops::mlp_finalize(layer_idx_);
        gpu_initialized_ = false;
    }
}

// SparseMoeBlock implementation
SparseMoeBlock::SparseMoeBlock(
    int layer_idx, int ep_size, int ep_rank, MPI_Comm ep_comm, int max_tokens
    ) : layer_idx_(layer_idx) {
    
    int experts_per_rank = NUM_EXPERTS / ep_size;
    expert_start_ = ep_rank * experts_per_rank;
    int expert_end = (ep_rank == ep_size - 1) ? NUM_EXPERTS : expert_start_ + experts_per_rank;

    local_num_experts_ = expert_end - expert_start_;

    // Load gate weights (router)
    std::stringstream ss;
    ss << "layers." << layer_idx << ".feed_forward.gate.weight";
    gate_ = Tensor::load_from_file(ss.str());

    std::vector<float*> w1_ptrs(NUM_EXPERTS);
    std::vector<float*> w2_ptrs(NUM_EXPERTS);
    std::vector<float*> w3_ptrs(NUM_EXPERTS);

    // Load expert weights
    experts_.reserve(local_num_experts_);
    for (int i = expert_start_; i < expert_end; i++) {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w3.weight";
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str(), -1);

        size_t local_idx = i - expert_start_;
        w1_ptrs[i] = const_cast<float*>(experts_[local_idx].w1().data());
        w2_ptrs[i] = const_cast<float*>(experts_[local_idx].w2().data());
        w3_ptrs[i] = const_cast<float*>(experts_[local_idx].w3().data());
    }

    // Load expert bias if used
    if (USE_EXPERT_BIAS) {
        std::stringstream ss_bias;
        ss_bias << "layers." << layer_idx << ".feed_forward.expert_bias";
        expert_bias_ = Tensor::load_from_file(ss_bias.str());
    }

    moe_gpu_ops::moe_initialize(
        layer_idx_,
        HIDDEN_SIZE,
        NUM_EXPERTS,
        NUM_EXPERTS_PER_TOK,
        MOE_INTERMEDIATE_SIZE,
        gate_.data(),
        w1_ptrs.data(),
        w2_ptrs.data(),
        w3_ptrs.data(),
        expert_bias_.data(),
        expert_start_,
        local_num_experts_,
        max_tokens,
        ep_comm
    );
    gpu_initialized_ = true;
}

void SparseMoeBlock::forward_gpu(const float *x_gpu, float *y_gpu, int batch, int seq_len){
    moe_gpu_ops::moe(
        x_gpu, y_gpu, 
        batch, seq_len, layer_idx_, expert_start_, local_num_experts_
    );
}

SparseMoeBlock::~SparseMoeBlock() {
    if (gpu_initialized_) {
        moe_gpu_ops::moe_finalize(layer_idx_);
        gpu_initialized_ = false;
    }
}


// Attention implementation
Attention::Attention(int layer_idx, int max_batch, int max_seq_len) : layer_idx_(layer_idx) {
    std::stringstream ss_q, ss_k, ss_v, ss_o, ss_q_ln, ss_k_ln;
    ss_q << "layers." << layer_idx << ".self_attn.q_proj.weight";
    ss_k << "layers." << layer_idx << ".self_attn.k_proj.weight";
    ss_v << "layers." << layer_idx << ".self_attn.v_proj.weight";
    ss_o << "layers." << layer_idx << ".self_attn.out_proj.weight";
    ss_q_ln << "layers." << layer_idx << ".self_attn.q_layernorm.weight";
    ss_k_ln << "layers." << layer_idx << ".self_attn.k_layernorm.weight";
    
    q_proj_ = Tensor::load_from_file(ss_q.str());
    k_proj_ = Tensor::load_from_file(ss_k.str());
    v_proj_ = Tensor::load_from_file(ss_v.str());
    o_proj_ = Tensor::load_from_file(ss_o.str());
    
    q_layernorm_ = std::make_unique<RMSNorm>(ss_q_ln.str());
    k_layernorm_ = std::make_unique<RMSNorm>(ss_k_ln.str());

    attn_gpu_ops::attn_initialize(
        layer_idx_,
        NUM_ATTENTION_HEADS, 
        HEAD_DIM, 
        NUM_KEY_VALUE_HEADS, 
        q_proj_.data(), 
        k_proj_.data(), 
        v_proj_.data(), 
        o_proj_.data(), 
        q_layernorm_->weight().data(), 
        k_layernorm_->weight().data(),
        max_batch,
        max_seq_len
    );
    gpu_initialized_ = true;
}


void Attention::forward_gpu(const float *x_gpu, const float *cos_gpu, const float *sin_gpu, float* output_gpu, int batch, int seq_len){

    attn_gpu_ops::attn(
        x_gpu, cos_gpu, sin_gpu, output_gpu, batch, seq_len, layer_idx_
    );
}

Attention::~Attention() {
    if (gpu_initialized_) {
        attn_gpu_ops::attn_finalize(layer_idx_);
        gpu_initialized_ = false;
    }
}

// ShortConv implementation
ShortConv::ShortConv(int layer_idx, int max_batch, int max_seq_len) : layer_idx_(layer_idx) {
    std::stringstream ss_conv, ss_in, ss_out;
    ss_conv << "layers." << layer_idx << ".conv.conv.weight";
    ss_in << "layers." << layer_idx << ".conv.in_proj.weight";
    ss_out << "layers." << layer_idx << ".conv.out_proj.weight";
    
    conv_weight_ = Tensor::load_from_file(ss_conv.str());
    in_proj_weight_ = Tensor::load_from_file(ss_in.str());
    out_proj_weight_ = Tensor::load_from_file(ss_out.str());
    
    // Load biases if they exist
    if (USE_CONV_BIAS) {
        std::stringstream ss_conv_bias, ss_in_bias, ss_out_bias;
        ss_conv_bias << "layers." << layer_idx << ".conv.conv.bias";
        ss_in_bias << "layers." << layer_idx << ".conv.in_proj.bias";
        ss_out_bias << "layers." << layer_idx << ".conv.out_proj.bias";
        
        if (g_model_loader->has_tensor(ss_conv_bias.str())) {
            conv_bias_ = Tensor::load_from_file(ss_conv_bias.str());
        }
        if (g_model_loader->has_tensor(ss_in_bias.str())) {
            in_proj_bias_ = Tensor::load_from_file(ss_in_bias.str());
        }
        if (g_model_loader->has_tensor(ss_out_bias.str())) {
            out_proj_bias_ = Tensor::load_from_file(ss_out_bias.str());
        }
    }

    conv_gpu_ops::conv_initialize(
        layer_idx_,
        HIDDEN_SIZE,
        CONV_L_CACHE,
        conv_weight_.data(),
        in_proj_weight_.data(),
        out_proj_weight_.data(),
        max_batch,
        max_seq_len
    );
    gpu_initialized_ = true;
}

void ShortConv::forward_gpu(const float* x_gpu, float *y_gpu, int batch, int seq_len) {
    if (!gpu_initialized_) {
        throw std::runtime_error("ShortConv GPU buffers not initialized.");
    }
    conv_gpu_ops::conv(
        x_gpu, y_gpu, 
        batch, seq_len, layer_idx_, HIDDEN_SIZE, CONV_L_CACHE
    );
}

ShortConv::~ShortConv() {
    if (gpu_initialized_) {
        conv_gpu_ops::conv_finalize(layer_idx_);
        gpu_initialized_ = false;
    }
}

// DecoderLayer implementation
DecoderLayer::DecoderLayer(int layer_idx, bool is_attention_layer, int ep_size, int ep_rank,
                           MPI_Comm ep_comm, int max_batch, int seq_len)
    : layer_idx_(layer_idx),
      is_attention_layer_(is_attention_layer),
      max_batch_(max_batch),
      max_seq_len_(seq_len) {
    
    // Load normalization layers
    std::stringstream ss_norm1, ss_norm2;
    ss_norm1 << "layers." << layer_idx << ".operator_norm.weight";
    ss_norm2 << "layers." << layer_idx << ".ffn_norm.weight";
    
    input_layernorm_ = std::make_unique<RMSNorm>(ss_norm1.str());
    post_attention_layernorm_ = std::make_unique<RMSNorm>(ss_norm2.str());
    
    // Load attention or conv
    if (is_attention_layer) {
        self_attn_ = std::make_unique<Attention>(layer_idx, max_batch, seq_len);
    } else {
        short_conv_ = std::make_unique<ShortConv>(layer_idx, max_batch, seq_len);
    }

    
    // Load MoE block (only for layers >= num_dense_layers, first layers are dense)
    if (static_cast<size_t>(layer_idx) >= NUM_DENSE_LAYERS) {
        moe_block_ = std::make_unique<SparseMoeBlock>(layer_idx, ep_size, ep_rank,
                                                      ep_comm, max_batch * seq_len);
    } else {
        // Dense layer - load simple MLP
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.w3.weight";
        dense_mlp_ = std::make_unique<MLP>(ss_w1.str(), ss_w2.str(), ss_w3.str(),
                                           layer_idx, max_batch, seq_len);
    }
    normed_input_gpu_ = nullptr;
    attn_out_gpu_ = nullptr;
    hidden_states_gpu_ = nullptr;
    normed_hidden_gpu_ = nullptr;
    ffn_out_gpu_ = nullptr;
}

DecoderLayer::~DecoderLayer() {
    // Workspace buffers are owned by LFM2Model; nothing to free here.
}

void DecoderLayer::set_workspace(
    float* normed_input,
    float* attn_out,
    float* hidden_states,
    float* normed_hidden,
    float* ffn_out
) {
    normed_input_gpu_ = normed_input;
    attn_out_gpu_ = attn_out;
    hidden_states_gpu_ = hidden_states;
    normed_hidden_gpu_ = normed_hidden;
    ffn_out_gpu_ = ffn_out;
}

void DecoderLayer::forward_gpu(
    const float* x_gpu, 
    const float* cos_gpu, 
    const float* sin_gpu, 
    float* output_gpu,
    int batch, int seq_len
    ) {
    
    if (batch > max_batch_ || seq_len > max_seq_len_) {
        fprintf(stderr, "DecoderLayer batch/seq exceeded allocation\n");
        exit(EXIT_FAILURE);
    }
    if (!normed_input_gpu_ || !attn_out_gpu_ || !hidden_states_gpu_ ||
        !normed_hidden_gpu_ || !ffn_out_gpu_) {
        throw std::runtime_error("DecoderLayer workspace not initialized");
    }
    int hidden_size = HIDDEN_SIZE;
    float *normed_input_gpu = normed_input_gpu_;
    float *attn_out_gpu = attn_out_gpu_;
    float *hidden_states_gpu = hidden_states_gpu_;
    float *normed_hidden_gpu = normed_hidden_gpu_;
    float *ffn_out_gpu = ffn_out_gpu_;

    // Input norm
    input_layernorm_->forward_gpu(x_gpu, normed_input_gpu, batch, seq_len, hidden_size);
    
    // Attention or Conv
    if (is_attention_layer_) {
        self_attn_->forward_gpu(
            normed_input_gpu, cos_gpu, sin_gpu, attn_out_gpu, batch, seq_len
        );
    } else {
        short_conv_->forward_gpu(
            normed_input_gpu, attn_out_gpu, batch, seq_len
        );
    }
    
    // Residual connection
    tensor_gpu_ops::add(x_gpu, attn_out_gpu, hidden_states_gpu, batch * seq_len * hidden_size);
    
    // Post attention norm
    post_attention_layernorm_->forward_gpu(
        hidden_states_gpu, normed_hidden_gpu, batch, seq_len, hidden_size
    );
    
    // MoE block or dense MLP
    if (moe_block_) {
        // MoE layer (layers >= 2)
        moe_block_->forward_gpu(
            normed_hidden_gpu, ffn_out_gpu, batch, seq_len
        );
    } else {
        // Dense layer (layers 0-1)
        dense_mlp_->forward_gpu(
            normed_hidden_gpu, ffn_out_gpu, batch, seq_len
        );
    }
    
    // Residual connection
    tensor_gpu_ops::add(hidden_states_gpu, ffn_out_gpu, output_gpu, batch * seq_len * hidden_size);
}


// ============================================================================
// LFM2Model Implementation - Complete model
// ============================================================================

LFM2Model::LFM2Model(const std::string& model_file, int ep_size, int ep_rank,
                     MPI_Comm ep_comm, int max_batch, int seq_len)
    : ep_world_size_(ep_size),
      ep_rank_(ep_rank),
      max_batch_(max_batch),
      seq_len_(seq_len),
      hidden_size_(HIDDEN_SIZE) {
    std::cout << "Loading LFM2-8B-A1B model from " << model_file << std::endl;
    if (ep_comm != MPI_COMM_NULL) {
        MPI_Comm_dup(ep_comm, &ep_comm_);
    }
    
    // Initialize global model loader
    g_model_loader = std::make_unique<ModelLoader>(model_file);
    
    load_embeddings();
    load_layers();
    allocate_layer_workspaces();
    load_output_layers();
    
    // Initialize RoPE
    rotary_emb_ = std::make_unique<RotaryEmbedding>();

    size_t token_elems = (size_t)max_batch_ * seq_len_ * hidden_size_;
    CHECK_CUDA(cudaMalloc(&hidden_gpu_, token_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu_, token_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&normed_output_gpu_, token_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&last_hidden_gpu_, (size_t)max_batch_ * hidden_size_ * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&logits_gpu_, (size_t)max_batch_ * VOCAB_SIZE * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&input_ids_gpu_, (size_t)max_batch_ * seq_len_ * sizeof(int)));
    size_t rope_bytes = (size_t)seq_len_ * HEAD_DIM * sizeof(float);
    CHECK_CUDA(cudaMalloc(&cos_gpu_, rope_bytes));
    CHECK_CUDA(cudaMalloc(&sin_gpu_, rope_bytes));
    prepare_rope_embeddings();
    
    std::cout << "Model loaded successfully!" << std::endl;
}

LFM2Model::~LFM2Model() {
    if (hidden_gpu_) CHECK_CUDA(cudaFree(hidden_gpu_));
    if (output_gpu_) CHECK_CUDA(cudaFree(output_gpu_));
    if (normed_output_gpu_) CHECK_CUDA(cudaFree(normed_output_gpu_));
    if (cos_gpu_) CHECK_CUDA(cudaFree(cos_gpu_));
    if (sin_gpu_) CHECK_CUDA(cudaFree(sin_gpu_));
    if (last_hidden_gpu_) CHECK_CUDA(cudaFree(last_hidden_gpu_));
    if (logits_gpu_) CHECK_CUDA(cudaFree(logits_gpu_));
    if (input_ids_gpu_) CHECK_CUDA(cudaFree(input_ids_gpu_));
    if (lm_head_gpu_ && !lm_head_tied_) CHECK_CUDA(cudaFree(lm_head_gpu_));
    if (embed_tokens_gpu_) CHECK_CUDA(cudaFree(embed_tokens_gpu_));
    if (workspace_normed_input_gpu_) CHECK_CUDA(cudaFree(workspace_normed_input_gpu_));
    if (workspace_attn_out_gpu_) CHECK_CUDA(cudaFree(workspace_attn_out_gpu_));
    if (workspace_hidden_states_gpu_) CHECK_CUDA(cudaFree(workspace_hidden_states_gpu_));
    if (workspace_normed_hidden_gpu_) CHECK_CUDA(cudaFree(workspace_normed_hidden_gpu_));
    if (workspace_ffn_out_gpu_) CHECK_CUDA(cudaFree(workspace_ffn_out_gpu_));
    if (ep_comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&ep_comm_);
        ep_comm_ = MPI_COMM_NULL;
    }
}

void LFM2Model::load_embeddings() {
    std::cout << "Loading embeddings..." << std::endl;
    embed_tokens_ = Tensor::load_from_file("embed_tokens.weight");
    std::cout << "  Embeddings shape: " << embed_tokens_.size(0) << " x " << embed_tokens_.size(1) << std::endl;
    upload_embeddings_to_gpu();
}

void LFM2Model::load_layers() {
    std::cout << "Loading " << NUM_HIDDEN_LAYERS << " decoder layers..." << std::endl;
    
    // Read layer types from config.h LAYER_TYPES array
    // 0 = full_attention, 1 = conv
    layers_.reserve(NUM_HIDDEN_LAYERS);
    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        bool is_attention = (LAYER_TYPES[i] == 0);
        std::cout << "  Layer " << i << ": " << (is_attention ? "Attention" : "Conv") << std::endl;
        layers_.push_back(std::make_unique<DecoderLayer>(i, is_attention,
                                                         ep_world_size_, ep_rank_,
                                                         ep_comm_, max_batch_, seq_len_));
    }
}

void LFM2Model::allocate_layer_workspaces() {
    size_t workspace_bytes = (size_t)max_batch_ * seq_len_ * hidden_size_ * sizeof(float);
    auto alloc_if_needed = [&](float** ptr) {
        if (*ptr == nullptr) {
            CHECK_CUDA(cudaMalloc(ptr, workspace_bytes));
        }
    };
    alloc_if_needed(&workspace_normed_input_gpu_);
    alloc_if_needed(&workspace_attn_out_gpu_);
    alloc_if_needed(&workspace_hidden_states_gpu_);
    alloc_if_needed(&workspace_normed_hidden_gpu_);
    alloc_if_needed(&workspace_ffn_out_gpu_);

    for (auto& layer : layers_) {
        layer->set_workspace(
            workspace_normed_input_gpu_,
            workspace_attn_out_gpu_,
            workspace_hidden_states_gpu_,
            workspace_normed_hidden_gpu_,
            workspace_ffn_out_gpu_);
    }
}

void LFM2Model::upload_embeddings_to_gpu() {
    size_t total_elems = embed_tokens_.size();
    if (total_elems == 0) {
        throw std::runtime_error("Embeddings tensor is empty");
    }
    size_t bytes = total_elems * sizeof(float);
    if (!embed_tokens_gpu_) {
        CHECK_CUDA(cudaMalloc(&embed_tokens_gpu_, bytes));
    }
    CHECK_CUDA(cudaMemcpy(embed_tokens_gpu_, embed_tokens_.data(), bytes, cudaMemcpyHostToDevice));
}

void LFM2Model::upload_lm_head_to_gpu() {
    if (lm_head_tied_) {
        lm_head_gpu_ = embed_tokens_gpu_;
        return;
    }
    size_t total_elems = lm_head_.size();
    if (total_elems == 0) {
        throw std::runtime_error("LM head tensor is empty");
    }
    size_t bytes = total_elems * sizeof(float);
    if (!lm_head_gpu_) {
        CHECK_CUDA(cudaMalloc(&lm_head_gpu_, bytes));
    }
    CHECK_CUDA(cudaMemcpy(lm_head_gpu_, lm_head_.data(), bytes, cudaMemcpyHostToDevice));
}

void LFM2Model::prepare_rope_embeddings() {
    if (rope_ready_) return;
    Tensor cos({static_cast<size_t>(seq_len_), HEAD_DIM});
    Tensor sin({static_cast<size_t>(seq_len_), HEAD_DIM});
    rotary_emb_->forward(seq_len_, cos, sin);
    size_t rope_bytes = (size_t)seq_len_ * HEAD_DIM * sizeof(float);
    CHECK_CUDA(cudaMemcpy(cos_gpu_, cos.data(), rope_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sin_gpu_, sin.data(), rope_bytes, cudaMemcpyHostToDevice));
    rope_ready_ = true;
}

void LFM2Model::load_output_layers() {
    std::cout << "Loading output layers..." << std::endl;
    
    norm_ = std::make_unique<RMSNorm>("embedding_norm.weight");
    
    // LM head might share weights with embeddings
    if (g_model_loader->has_tensor("lm_head.weight")) {
        lm_head_ = Tensor::load_from_file("lm_head.weight");
        lm_head_tied_ = false;
    } else {
        // Use tied weights (same as embeddings)
        lm_head_ = embed_tokens_;
        lm_head_tied_ = true;
        std::cout << "  Using tied weights for LM head" << std::endl;
    }
    upload_lm_head_to_gpu();
}

void LFM2Model::forward(const std::vector<int>& input_ids, Tensor& logits) {
    std::vector<std::vector<int>> batch_inputs(1);
    batch_inputs[0] = input_ids;
    forward_batch(batch_inputs, logits);
}

void LFM2Model::forward_batch(const int* input_ids, size_t batch, Tensor& logits) {
    if (batch == 0) {
        logits = Tensor({0, VOCAB_SIZE});
        return;
    }
    if (batch > (size_t)max_batch_) {
        fprintf(stderr, "Batch size %zu exceeds MAX_BATCH=%d\n", batch, max_batch_);
        exit(EXIT_FAILURE);
    }
    size_t seq_len = seq_len_;
    size_t hidden_size = hidden_size_;
    
    size_t token_count = batch * seq_len;
    size_t input_bytes = token_count * sizeof(int);
    if (token_count > 0) {
        if (input_ids == nullptr) {
            throw std::runtime_error("Input pointer is null");
        }
        CHECK_CUDA(cudaMemcpyAsync(input_ids_gpu_, input_ids,
                                   input_bytes, cudaMemcpyHostToDevice, 0));
        launch_embedding_lookup(input_ids_gpu_, embed_tokens_gpu_, hidden_gpu_,
                                static_cast<int>(token_count), (int)hidden_size);
    }
    
    for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
        layers_[i]->forward_gpu(
            hidden_gpu_, cos_gpu_, sin_gpu_, output_gpu_,
            (int)batch, (int)seq_len
        );
        std::swap(hidden_gpu_, output_gpu_);
    }
    
    norm_->forward_gpu(
        hidden_gpu_, normed_output_gpu_, (int)batch, (int)seq_len, (int)hidden_size
    );
    
    launch_last_token_gather(
        normed_output_gpu_, last_hidden_gpu_, (int)batch, (int)seq_len, (int)hidden_size
    );

    launch_matmul_transposed(
        last_hidden_gpu_, lm_head_gpu_, logits_gpu_,
        (int)batch, (int)VOCAB_SIZE, (int)hidden_size, 1.0f, nullptr
    );

    size_t logits_elems = batch * VOCAB_SIZE;
    host_logits_buffer_.resize(logits_elems);
    if (logits_elems > 0) {
        CHECK_CUDA(cudaMemcpy(host_logits_buffer_.data(), logits_gpu_,
                              logits_elems * sizeof(float), cudaMemcpyDeviceToHost));
    }
    logits = Tensor({batch, VOCAB_SIZE}, host_logits_buffer_.data());
}

void LFM2Model::forward_batch(const std::vector<std::vector<int>>& input_batch, Tensor& logits) {
    size_t batch = input_batch.size();
    if (batch == 0) {
        logits = Tensor({0, VOCAB_SIZE});
        return;
    }
    size_t seq_len = seq_len_;
    host_input_buffer_.resize(batch * seq_len);
    for (size_t b = 0; b < batch; ++b) {
        if (input_batch[b].size() != seq_len) {
            fprintf(stderr, "Input sequence length mismatch\n");
            exit(EXIT_FAILURE);
        }
        std::copy(input_batch[b].begin(), input_batch[b].end(),
                  host_input_buffer_.begin() + b * seq_len);
    }
    forward_batch(host_input_buffer_.data(), batch, logits);
}
