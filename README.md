# LFM2-8B-A1B MoE Inference Optimization

A high-performance inference CUDA code for the **LFM2-8B-A1B** Mixture of Experts (MoE) model, optimized for a distributed 16-GPU cluster.

## 📊 Performance
* **Throughput:** **904.7 samples/sec** (Full model)
* **Accuracy:** Verified **100% prediction accuracy** at $1 \times 10^{-3}$ threshold
* **Scaling:** Distributed across 4 nodes with 16x NVIDIA RTX TITAN GPUs

### Block-level Throughput
| Block | Throughput (Tokens/sec) |
| :--- | :--- |
| **Attention** | 167,031 |
| **Convolution** | 127,448 |
| **MoE** | 7,902 |
