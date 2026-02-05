#pragma once

#include "tensor.h"
#include "layer.h"
#include "config.h"
#include "model_loader.h"
#include <vector>
#include <memory>
#include <string>
#include <mpi.h>

// Global model loader (defined in model.cu)
extern std::unique_ptr<ModelLoader> g_model_loader;

class LFM2Model {
public:
    LFM2Model(const std::string& model_file, int ep_size, int ep_rank,
              MPI_Comm ep_comm, int max_batch, int seq_len);
    ~LFM2Model();
    
    // Forward pass
    void forward(const std::vector<int>& input_ids, Tensor& logits);
    void forward_batch(const std::vector<std::vector<int>>& input_batch, Tensor& logits);
    void forward_batch(const int* input_ids, size_t batch, Tensor& logits);
    
private:
    int ep_world_size_;
    int ep_rank_;
    int max_batch_;
    int seq_len_;
    size_t hidden_size_;
    MPI_Comm ep_comm_ = MPI_COMM_NULL;

    float* hidden_gpu_ = nullptr;
    float* output_gpu_ = nullptr;
    float* cos_gpu_ = nullptr;
    float* sin_gpu_ = nullptr;
    float* normed_output_gpu_ = nullptr;
    float* last_hidden_gpu_ = nullptr;
    float* logits_gpu_ = nullptr;
    float* embed_tokens_gpu_ = nullptr;
    float* lm_head_gpu_ = nullptr;
    int* input_ids_gpu_ = nullptr;
    bool lm_head_tied_ = false;
    std::vector<int> host_input_buffer_;
    std::vector<float> host_logits_buffer_;
    float* workspace_normed_input_gpu_ = nullptr;
    float* workspace_attn_out_gpu_ = nullptr;
    float* workspace_hidden_states_gpu_ = nullptr;
    float* workspace_normed_hidden_gpu_ = nullptr;
    float* workspace_ffn_out_gpu_ = nullptr;
    bool rope_ready_ = false;

    std::unique_ptr<ModelLoader> loader_;
    
    // Embeddings
    Tensor embed_tokens_;
    
    // Decoder layers
    std::vector<std::unique_ptr<DecoderLayer>> layers_;
    
    // Final norm
    std::unique_ptr<RMSNorm> norm_;
    
    // LM head (output projection)
    Tensor lm_head_;
    
    // RoPE
    std::unique_ptr<RotaryEmbedding> rotary_emb_;
    
    // Helper functions
    void load_embeddings();
    void load_layers();
    void load_output_layers();
    void allocate_layer_workspaces();
    void upload_embeddings_to_gpu();
    void upload_lm_head_to_gpu();
    void prepare_rope_embeddings();
};
