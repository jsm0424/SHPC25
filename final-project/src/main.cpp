#include <cuda_runtime.h>
#include <mpi.h>

#include "model.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <vector>
#include <cstring>
#include <cmath>
#include <unistd.h>

constexpr size_t MAX_BATCH = 128;

static int num_samples = 1024;
static bool run_validation = false;
static bool run_warmup = false;
static int requested_ep_size = 2;
static int requested_dp_size = 8;

double get_time() {
  struct timespec tv;
  clock_gettime(CLOCK_MONOTONIC, &tv);

  return tv.tv_sec + tv.tv_nsec * 1e-9;
}

// Helper function to read int32 from file
int32_t read_int32(std::ifstream& file) {
    int32_t value;
    file.read(reinterpret_cast<char*>(&value), sizeof(int32_t));
    return value;
}

// Helper function to read float from file
float read_float(std::ifstream& file) {
    float value;
    file.read(reinterpret_cast<char*>(&value), sizeof(float));
    return value;
}

// Helper function to write int32 to file
void write_int32(std::ofstream& file, int32_t value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(int32_t));
}

// Helper function to write float to file
void write_float(std::ofstream& file, float value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(float));
}

void print_help() {
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank == 0) {
    fprintf(stdout,
            " Usage: ./main  [-n 'num_samples'] [-e 'ep_size'] [-d 'dp_size'] [-v] [-w] [-h]\n");
    fprintf(stdout, " Options:\n");
    fprintf(stdout, "  -n: Number of input samples (default: 1)\n");
    fprintf(stdout, "  -e: Expert parallel group size (default: 4)\n");
    fprintf(stdout, "  -d: Data parallel group count (default: auto)\n");
    fprintf(stdout, "  -v: Enable validation (default: OFF)\n");
    fprintf(stdout, "  -w: Enable warm-up (default: OFF)\n");
    fprintf(stdout, "  -h: Print manual and options (default: OFF)\n");
  }
}

void parse_args(int argc, char **argv) {
  int args;
  while ((args = getopt(argc, argv, "n:e:d:vwh")) != -1) {
    switch (args) {
      case 'n': num_samples = atoi(optarg); break;
      case 'e': requested_ep_size = atoi(optarg); break;
      case 'd': requested_dp_size = atoi(optarg); break;
      case 'v': run_validation = true; break;
      case 'w': run_warmup = true; break;
      case 'h':
        print_help();
        exit(0);
        break;
      default:
        print_help();
        exit(0);
        break;
    }
  }
  
  int mpi_rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  if (mpi_rank == 0) {
    fprintf(stdout, "\n=============================================\n");
    fprintf(stdout, " Model: LFM2-8B-A1B\n");
    fprintf(stdout, "---------------------------------------------\n");
    fprintf(stdout, " Validation: %s\n", run_validation ? "ON" : "OFF");
    fprintf(stdout, " Warm-up: %s\n", run_warmup ? "ON" : "OFF");
    fprintf(stdout, " Number of samples: %d\n", num_samples);
    fprintf(stdout, "=============================================\n\n");
  }
}

int main(int argc, char* argv[]) {
    int mpi_rank, mpi_size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    parse_args(argc, argv);

    int ep_size = requested_ep_size;
    int dp_size = requested_dp_size;
    if (ep_size <= 0) {
        if (mpi_rank == 0) {
            fprintf(stderr, "Invalid expert parallel size: %d\n", ep_size);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (dp_size <= 0) {
        if (mpi_size % ep_size != 0) {
            if (mpi_rank == 0) {
                fprintf(stderr, "MPI world size %d is not divisible by EP size %d\n",
                        mpi_size, ep_size);
            }
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        dp_size = mpi_size / ep_size;
    }
    if (ep_size * dp_size != mpi_size) {
        if (mpi_rank == 0) {
            fprintf(stderr, "EP (%d) x DP (%d) must equal MPI world size (%d)\n",
                    ep_size, dp_size, mpi_size);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Choose GPU for this rank
    int num_devices = 0;
    cudaGetDeviceCount(&num_devices);

    int local_device = mpi_rank % num_devices;
    CHECK_CUDA(cudaSetDevice(local_device));
    
    // Configuration
    std::string model_file = "/mnt/ramdisk/model.bin";
    std::string input_file = "data/inputs.bin";
    std::string output_file = "data/outputs.bin";

    int dp_group = mpi_rank / ep_size;
    int ep_rank = mpi_rank % ep_size;

    MPI_Comm ep_comm;
    MPI_Comm_split(MPI_COMM_WORLD, dp_group, ep_rank, &ep_comm);

    MPI_Comm dp_leader_comm = MPI_COMM_NULL;
    if (ep_rank == 0) {
        MPI_Comm_split(MPI_COMM_WORLD, 0, dp_group, &dp_leader_comm);
    } else {
        MPI_Comm_split(MPI_COMM_WORLD, MPI_UNDEFINED, mpi_rank, &dp_leader_comm);
    }

    if (mpi_rank == 0) {
        std::cout << "MPI size = " << mpi_size
                  << ", GPU count = " << num_devices << std::endl;
        std::cout << "Expert parallel size = " << ep_size
                  << ", Data parallel groups = " << dp_size << std::endl;
    }
    std::cout << "[Rank " << mpi_rank << "] using GPU " << local_device << std::endl;


    ////////////////////////////////////////////////////////////////////
    // INITIALIZATION                                                 //
    ////////////////////////////////////////////////////////////////////

    int *inputs = nullptr;
    int *global_inputs = nullptr;
    float *outputs = nullptr;
    int32_t total_samples = 0;
    int32_t seq_length = 0;

    /* Only MPI process rank 0 has the inputs and outputs */
    if (mpi_rank == 0) fprintf(stdout, "Initializing inputs and outputs...");
    
    if (mpi_rank == 0) {
        // Read input file to get dimensions and data
        std::ifstream infile(input_file, std::ios::binary);
        if (!infile) {
            fprintf(stderr, "Failed to open input file: %s\n", input_file.c_str());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        total_samples = read_int32(infile);
        seq_length = read_int32(infile);

        fprintf(stdout, "Done!\n");
        fprintf(stdout, "Input file info:\n");
        fprintf(stdout, "  Total samples: %d\n", total_samples);
        fprintf(stdout, "  Sequence length: %d\n", seq_length);
        fprintf(stdout, "  Processing samples: %d\n", num_samples);
        fprintf(stdout, "\n");

        // Allocate pinned memory for inputs
        CHECK_CUDA(cudaMallocHost(&global_inputs, (size_t)num_samples * seq_length * sizeof(int)));
        
        // Read all input samples into buffer
        for (int i = 0; i < num_samples; i++) {
            std::vector<int32_t> temp_input(seq_length);
            infile.read(reinterpret_cast<char*>(temp_input.data()), seq_length * sizeof(int32_t));
            
            if (!infile && i < num_samples - 1) {
                fprintf(stderr, "Warning: Could only read %d samples\n", i);
                break;
            }
            
            // Copy to pinned memory buffer
            for (int j = 0; j < seq_length; j++) {
                global_inputs[i * seq_length + j] = static_cast<int>(temp_input[j]);
            }
        }
        
        infile.close();
    }

    MPI_Bcast(&num_samples, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&seq_length,  1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> group_counts(dp_size, 0);
    std::vector<int> group_offsets(dp_size, 0);
    if (mpi_rank == 0) {
        int base = num_samples / dp_size;
        int rem = num_samples % dp_size;
        int offset = 0;
        for (int g = 0; g < dp_size; ++g) {
            int count = base + (g < rem ? 1 : 0);
            group_counts[g] = count;
            group_offsets[g] = offset;
            offset += count;
        }
    }
    if (dp_size > 0) {
        MPI_Bcast(group_counts.data(), dp_size, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(group_offsets.data(), dp_size, MPI_INT, 0, MPI_COMM_WORLD);
    }

    int local_num = group_counts.empty() ? num_samples : group_counts[dp_group];
    int start_idx = group_offsets.empty() ? 0 : group_offsets[dp_group];
    int end_idx = start_idx + local_num;

    size_t local_input_elems = (size_t)local_num * seq_length;
    if (local_input_elems > 0) {
        CHECK_CUDA(cudaMallocHost(&inputs, local_input_elems * sizeof(int)));
    }

    if (dp_leader_comm != MPI_COMM_NULL) {
        std::vector<int> scatter_counts;
        std::vector<int> scatter_displs;
        if (mpi_rank == 0) {
            scatter_counts.resize(dp_size);
            scatter_displs.resize(dp_size);
            for (int g = 0; g < dp_size; ++g) {
                scatter_counts[g] = group_counts[g] * seq_length;
                scatter_displs[g] = group_offsets[g] * seq_length;
            }
        }
        int recv_count = local_num * seq_length;
        MPI_Scatterv(global_inputs,
                     scatter_counts.empty() ? nullptr : scatter_counts.data(),
                     scatter_displs.empty() ? nullptr : scatter_displs.data(),
                     MPI_INT,
                     inputs,
                     recv_count,
                     MPI_INT,
                     0,
                     dp_leader_comm);
    }

    if (global_inputs) {
        CHECK_CUDA(cudaFreeHost(global_inputs));
        global_inputs = nullptr;
    }

    if (local_num > 0) {
        MPI_Bcast(inputs, local_num * seq_length, MPI_INT, 0, ep_comm);
    }

    std::cout << "[Rank " << mpi_rank << "] processing samples ["
              << start_idx << ", " << end_idx << ") ("
              << local_num << " samples)" << std::endl;

    

    /*  Allocate local output buffer for this rank */
    float* local_outputs = nullptr; // pinned local outputs
    if (ep_rank == 0 && local_num > 0) {
        size_t local_elems = (size_t)local_num * VOCAB_SIZE;
        CHECK_CUDA(cudaMallocHost(&local_outputs,
                                  local_elems * sizeof(float)));
    }

    {
        // Load model (scoped so destructors run before MPI_Finalize)
        if (mpi_rank == 0) fprintf(stdout, "Loading model from %s...", model_file.c_str());
        LFM2Model model(model_file, ep_size, ep_rank, ep_comm, MAX_BATCH, seq_length);
        

        /* Warm-up */
        if (run_warmup && local_num > 0) {
            if (mpi_rank == 0) fprintf(stdout, "Warming up...");
            std::vector<std::vector<int>> warmup_input(1, std::vector<int>(seq_length));
            for (int i = 0; i < seq_length; ++i) {
                warmup_input[0][i] = inputs[i];
            }
            Tensor warmup_logits;
            for (int i = 0; i < 3; i++) {
                model.forward_batch(warmup_input, warmup_logits);
                MPI_Barrier(MPI_COMM_WORLD);
            }
            if (mpi_rank == 0) fprintf(stdout, "Done!\n\n");
        }

        ////////////////////////////////////////////////////////////////////
        // MODEL COMPUTATION                                              //
        ////////////////////////////////////////////////////////////////////

        CHECK_CUDA(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);

        double st = 0.0, et = 0.0;

        if (mpi_rank == 0) {
            fprintf(stdout, "Generating...");
            fflush(stdout);
        }

        if (mpi_rank == 0) st = get_time();

        /* Call the main computation */
        int processed = 0;
        while (processed < local_num) {
            int batch_size = std::min<int>(MAX_BATCH, local_num - processed);
            const int* batch_ptr = inputs + (size_t)processed * seq_length;

            Tensor logits;
            model.forward_batch(batch_ptr, batch_size, logits);

            if (ep_rank == 0 && batch_size > 0) {
                size_t copy_elems = (size_t)batch_size * VOCAB_SIZE;
                std::memcpy(
                    local_outputs + (size_t)processed * VOCAB_SIZE,
                    logits.data(),
                    copy_elems * sizeof(float));
            }

            processed += batch_size;
        }

        CHECK_CUDA(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);

        if (mpi_rank == 0) {
            et = get_time();
            /* Print the result */
            fprintf(stdout, "Done!\n");
            fprintf(stdout, "Elapsed time: %lf (sec)\n", et - st);
            fprintf(stdout, "Throughput: %lf (samples/sec)\n\n", 
                    num_samples / (et - st));
        }
    }

    ////////////////////////////////////////////////////////////////////
    // FINALIZATION                                                   //
    ////////////////////////////////////////////////////////////////////

    /* Gather outputs to rank 0 */
    if (dp_leader_comm != MPI_COMM_NULL) {
        std::vector<int> gather_counts;
        std::vector<int> gather_displs;
        if (mpi_rank == 0) {
            size_t total_output_elems = (size_t)num_samples * VOCAB_SIZE;
            if (total_output_elems > 0) {
                CHECK_CUDA(cudaMallocHost(&outputs, total_output_elems * sizeof(float)));
            } else {
                outputs = nullptr;
            }
            gather_counts.resize(dp_size);
            gather_displs.resize(dp_size);
            for (int g = 0; g < dp_size; ++g) {
                gather_counts[g] = group_counts[g] * VOCAB_SIZE;
                gather_displs[g] = group_offsets[g] * VOCAB_SIZE;
            }
        }
        int send_count = local_num * VOCAB_SIZE;
        MPI_Gatherv(local_outputs,
                    send_count,
                    MPI_FLOAT,
                    outputs,
                    gather_counts.empty() ? nullptr : gather_counts.data(),
                    gather_displs.empty() ? nullptr : gather_displs.data(),
                    MPI_FLOAT,
                    0,
                    dp_leader_comm);
    }

    if (mpi_rank == 0 && outputs) {
        /* Save outputs */
        fprintf(stdout, "Saving outputs to %s...", output_file.c_str());
        std::ofstream outfile(output_file, std::ios::binary);
        write_int32(outfile, num_samples);
        write_int32(outfile, VOCAB_SIZE);
        if (outputs && num_samples > 0) {
            outfile.write(reinterpret_cast<const char*>(outputs), num_samples * VOCAB_SIZE * sizeof(float));
        }
        outfile.close();
        fprintf(stdout, "Done!\n");

        if (run_validation) {
            std::string answer_file = "data/answers.bin";
            std::ifstream ansfile(answer_file, std::ios::binary);

            std::cout << "=" << std::string(58, '=') << std::endl;
            std::cout << "Validating against reference answers..." << std::endl;
            std::cout << "=" << std::string(58, '=') << std::endl;
            std::cout << std::endl;
        
            // Read answer file header
            int32_t ans_num_samples = read_int32(ansfile);
            int32_t ans_vocab_size = read_int32(ansfile);
        
            // Reopen outputs.bin to read for comparison
            std::ifstream outfile_read(output_file, std::ios::binary);
            int32_t out_num_samples = read_int32(outfile_read);
            (void)read_int32(outfile_read); // out_vocab_size - not used
        
            int num_compare = std::min(num_samples, std::min(ans_num_samples, out_num_samples));
            std::cout << "Comparing " << num_compare << " samples..." << std::endl;
            std::cout << "Threshold: 1e-3" << std::endl;
        
            const float THRESHOLD = 1e-3f;
            int total_values = 0;
            int mismatches = 0;

            int top1_matches = 0;
            int first_mismatch_idx = -1;
            float first_mismatch_output = 0.0f;
            float first_mismatch_answer = 0.0f;
            
            for (int sample_idx = 0; sample_idx < num_compare; sample_idx++) {
                std::vector<float> output_logits(VOCAB_SIZE);
                std::vector<float> answer_logits(VOCAB_SIZE);
                
                // Read logits from both files
                for (size_t i = 0; i < VOCAB_SIZE; i++) {
                    output_logits[i] = read_float(outfile_read);
                }
                
                for (int32_t i = 0; i < ans_vocab_size; i++) {
                    if (i < static_cast<int32_t>(VOCAB_SIZE)) {
                        answer_logits[i] = read_float(ansfile);
                    } else {
                        read_float(ansfile); // Skip extra values
                    }
                }
                
                // Compare values
                for (size_t i = 0; i < VOCAB_SIZE; i++) {
                    float diff = std::abs(output_logits[i] - answer_logits[i]);
                    total_values++;
                    
                    if (diff > THRESHOLD) {
                        if (first_mismatch_idx == -1) {
                            first_mismatch_idx = sample_idx * VOCAB_SIZE + i;
                            first_mismatch_output = output_logits[i];
                            first_mismatch_answer = answer_logits[i];
                        }
                        mismatches++;
                    }
                }
                
                // Check top-1 prediction
                int top1_output = std::max_element(output_logits.begin(), output_logits.end()) - output_logits.begin();
                int top1_answer = std::max_element(answer_logits.begin(), answer_logits.end()) - answer_logits.begin();
                
                if (top1_output == top1_answer) {
                    top1_matches++;
                }
            }
            
            outfile_read.close();
            ansfile.close();
            
            std::cout << std::endl;
            
            // Print top-1 accuracy
            float top1_accuracy = (float)top1_matches / num_compare * 100.0f;
            std::cout << "Top-1 Prediction Accuracy: " << top1_accuracy << "% " 
                      << "(" << top1_matches << "/" << num_compare << ")" << std::endl;
            
            // Final verdict
            if (mismatches == 0) {
                fprintf(stdout, "VALID\n");
            } else {
                fprintf(stdout, "INVALID\n");
                if (first_mismatch_idx != -1) {
                    int sample_num = first_mismatch_idx / VOCAB_SIZE;
                    int vocab_idx = first_mismatch_idx % VOCAB_SIZE;
                    fprintf(stdout, "First mismatch at sample[%d], vocab[%d] "
                            "(output[%d]=%.6f <-> answer[%d]=%.6f)\n",
                            sample_num, vocab_idx, first_mismatch_idx, first_mismatch_output,
                            first_mismatch_idx, first_mismatch_answer);
                }
                fprintf(stdout, "Total mismatches: %d/%d\n", mismatches, total_values);
            }
        }

    }

    if (outputs) {
        CHECK_CUDA(cudaFreeHost(outputs));
        outputs = nullptr;
    }
    if (local_outputs) {
        CHECK_CUDA(cudaFreeHost(local_outputs));
    }
    if (inputs) {
        CHECK_CUDA(cudaFreeHost(inputs));
    }

    /* MPI Finalization */
    MPI_Finalize();
    return 0;
}
