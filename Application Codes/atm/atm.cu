#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <random>

#include <cuda_error_handling.h>

// We're using a custom flag to indicate clustering support.
#ifdef TM_INCLUDE_CLUSTERING
#define _CG_HAS_CLUSTER_GROUP
#endif

#include <cooperative_groups.h>

#include <CLI11/CLI11.hpp>

// Create typedefs for the type used to represent the value in a bank account.
// For now, using simple signed 32-bit integers.
typedef int32_t account_t;

// How much money is transferred at most within a single transaction.
#define MAXIMUM_TX_AMOUNT 10000

// A single bank account for the ATM benchmark.
// Should work out to 8 bytes size.
struct BankAccount {
  // Lock for this account to protect against race conditions.
  // 1 if currently locked, 0 if unlocked.
  uint32_t lock;
  // Actual monetary valued stored within this account.
  account_t value;
};

// A single transaction between two accounts.
// Assumes that the total number of accounts is within 2^16, i.e. < ~65k.
struct Transaction {
  uint16_t from;
  uint16_t to;
  account_t amount;
};

// Busy-spin for a number of cycles in the device.
__device__ inline void waitRandomCycles() {
  // Wait between 0 and 1024 cycles.
  clock_t cycles_to_wait = (threadIdx.x % 32) * 32;

  clock_t start_clock = clock();
  clock_t clock_offset = 0;
  while (clock_offset < cycles_to_wait) {
    clock_offset = clock() - start_clock;
  }
}

__global__ void atmKernel_globalMem(BankAccount *cu_accs, size_t total_accounts, Transaction *txs,
                                    size_t total_transactions, bool use_random_backoff) {
  // This thread's ID across all threads on the GPU.
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

  // Every iteration moves across the entire pool of transactions in a step-size
  // equal to the total amount of threads running on the GPU.
  for (size_t i = tid; i < total_transactions; i += blockDim.x * gridDim.x) {
    // Grab the tx.
    Transaction tx = txs[i];

    // `from` and `to` the same? Nothing to do then.
    if (tx.from == tx.to) {
      continue;
    }

    // Attempt to acquire both locks.
    bool success = false;
    if (atomicCAS(&cu_accs[tx.from].lock, 0, 1) == 0) {
      if (atomicCAS(&cu_accs[tx.to].lock, 0, 1) == 0) {
        // Great! Note down our success and execute the tx.
        success = true;
        cu_accs[tx.from].value -= tx.amount;
        cu_accs[tx.to].value += tx.amount;
        // Release the inner lock.
        atomicExch(&cu_accs[tx.to].lock, 0);
      }
      // Release the outer lock.
      atomicExch(&cu_accs[tx.from].lock, 0);
    }

    // Check if this succeded.
    // If it didn't we have to try again.
    if (!success) {
      i -= blockDim.x * gridDim.x;

      if (use_random_backoff) {
        waitRandomCycles();
      }
    }
  }
}

__global__ void atmKernel_sharedMem(BankAccount *cu_accs, size_t total_accounts, Transaction *txs,
                                    size_t total_transactions, bool use_random_backoff) {
  // Set up shared memory.
  // Size is set up dynamically at launch time.
  extern __shared__ BankAccount smem_accs[];

  // This thread's ID across all threads on the GPU.
  // size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t tid = threadIdx.x;

  // Copy over the bank accounts into shared memory.
  for (size_t i = tid; i < total_accounts; i += blockDim.x) {
    smem_accs[i] = cu_accs[i];
  }

  __syncthreads();

  // Every iteration moves across the entire pool of transactions in a step-size
  // equal to the total amount of threads running on the GPU.
  for (size_t i = tid; i < total_transactions; i += blockDim.x * gridDim.x) {
    // Grab the tx.
    Transaction tx = txs[i];

    // `from` and `to` the same? Nothing to do then.
    if (tx.from == tx.to) {
      continue;
    }

    // Attempt to acquire both locks.
    bool success = false;
    if (atomicCAS(&smem_accs[tx.from].lock, 0, 1) == 0) {
      if (atomicCAS(&smem_accs[tx.to].lock, 0, 1) == 0) {
        // Great! Note down our success and execute the tx.
        success = true;
        smem_accs[tx.from].value -= tx.amount;
        smem_accs[tx.to].value += tx.amount;
        // Release the inner lock.
        atomicExch(&smem_accs[tx.to].lock, 0);
      }
      // Release the outer lock.
      atomicExch(&smem_accs[tx.from].lock, 0);
    }

    // Check if this succeded.
    // If it didn't we have to try again.
    if (!success) {
      i -= blockDim.x * gridDim.x;

      if (use_random_backoff) {
        waitRandomCycles();
      }
    }
  }

  __syncthreads();

  // Finally, write back to main memory.
  for (size_t i = tid; i < total_accounts; i += blockDim.x) {
    cu_accs[i] = smem_accs[i];
  }
}

// Only include clustering in builds where it is explicitly enabled.
#ifdef TM_INCLUDE_CLUSTERING
__global__ void atmKernel_clusterCentralized(BankAccount *cu_accs, size_t total_accounts, Transaction *txs,
                                             size_t total_transactions, bool use_random_backoff) {
  // Set up clustering.
  cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
  size_t cluster_size = cluster.num_blocks();
  size_t tid = cluster.thread_rank();
  size_t bid = cluster.block_rank();
  // dim3 bdim = cluster.dim_blocks();
  // dim3 bidx = cluster.block_index();
  // size_t bid = bidx.z * bdim.x * bdim.y + bidx.y * bdim.x + bidx.x;

  // Size is set up dynamically at launch time.
  extern __shared__ BankAccount smem_accs_tb0[];

  // Copy over the bank accounts into shared memory.
  // Only the 0th thread block needs to do this, since it holds the bank
  // accounts.
  if (bid == 0) {
    for (size_t i = tid; i < total_accounts; i += blockDim.x) {
      smem_accs_tb0[i] = cu_accs[i];
    }
  }

  cluster.sync();

  // All TBs in the TBC should work on the shared memory of the 0th TB.
  BankAccount *smem_accs = cluster.map_shared_rank(smem_accs_tb0, 0);

  // Every iteration moves across the entire pool of transactions in a step-size
  // equal to the total amount of threads running on the GPU.
  for (size_t i = tid; i < total_transactions; i += blockDim.x * cluster_size) {
    // Grab the tx.
    Transaction tx = txs[i];

    // `from` and `to` the same? Nothing to do then.
    if (tx.from == tx.to) {
      continue;
    }

    // Attempt to acquire both locks.
    bool success = false;
    if (atomicCAS(&smem_accs[tx.from].lock, 0, 1) == 0) {
      if (atomicCAS(&smem_accs[tx.to].lock, 0, 1) == 0) {
        // Great! Note down our success and execute the tx.
        success = true;
        smem_accs[tx.from].value -= tx.amount;
        smem_accs[tx.to].value += tx.amount;
        // Release the inner lock.
        atomicExch(&smem_accs[tx.to].lock, 0);
      }
      // Release the outer lock.
      atomicExch(&smem_accs[tx.from].lock, 0);
    }

    // Check if this succeded.
    // If it didn't we have to try again.
    if (!success) {
      i -= blockDim.x * cluster_size;

      if (use_random_backoff) {
        waitRandomCycles();
      }
    }
  }

  cluster.sync();

  // Finally, write back to main memory.
  if (bid == 0) {
    for (size_t i = tid; i < total_accounts; i += blockDim.x) {
      cu_accs[i] = smem_accs_tb0[i];
    }
  }
}

__global__ void atmKernel_clusterDistributed(BankAccount *cu_accs, size_t total_accounts, Transaction *txs,
                                             size_t total_transactions, bool use_random_backoff) {
  // Set up clustering.
  cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
  size_t cluster_size = cluster.num_blocks();
  size_t thread_local_idx = threadIdx.x;
  size_t thread_cluster_idx = cluster.thread_rank();
  size_t block_rank = cluster.block_rank();
  // dim3 bdim = cluster.dim_blocks();
  // dim3 bidx = cluster.block_index();
  // size_t bid = bidx.z * bdim.x * bdim.y + bidx.y * bdim.x + bidx.x;

  // Translate the cluster size into its respective bitmask.
  // 16 -> 15 which is 0b...1111 in binary.
  //  8 ->  7 which is 0b...0111 in binary.
  //  4 ->  3 which is 0b...0011 in binary.
  //  2 ->  1 which is 0b...0001 in binary.
  size_t cluster_bitmask = cluster_size - 1;

  // Before launch we validated that this divides cleanly, i.e. no ceil division is required.
  size_t accounts_per_sm = total_accounts / cluster_size;

  // Size is set up dynamically at launch time.
  extern __shared__ BankAccount smem_accs[];

  // Copy over the bank accounts into shared memory.
  for (size_t i = thread_local_idx; i < accounts_per_sm; i += blockDim.x) {
    // Offset the global access by this TB's block rank.
    smem_accs[i] = cu_accs[i * cluster_size + block_rank];
  }

  // Ensure everything is copied before starting.
  cluster.sync();

  // Store distributed shared memory pointers ahead of time in an array.
  // Also ensure that the pointer to this thread block's memory is actually just a pointer to the smem.
  // We always reserve 16 pointers here, even though we only
  BankAccount *dsmem[16];
  for (size_t i = 0; i < cluster_size; ++i) {
    if (i == block_rank) {
      dsmem[i] = smem_accs;
    } else {
      dsmem[i] = cluster.map_shared_rank(smem_accs, i);
    }
  }

  // Every iteration moves across the entire pool of transactions in a step-size
  // equal to the total amount of threads running on the GPU.
  for (size_t i = thread_cluster_idx; i < total_transactions; i += blockDim.x * cluster_size) {
    // Grab the tx.
    Transaction tx = txs[i];

    // `from` and `to` the same? Nothing to do then.
    if (tx.from == tx.to) {
      continue;
    }

    // Acquire the pointers to the from and to bank accounts in (distributed) shared memory.
    BankAccount *from_account = dsmem[tx.from & cluster_bitmask] + (tx.from / cluster_size);
    BankAccount *to_account = dsmem[tx.to & cluster_bitmask] + (tx.to / cluster_size);

    // Attempt to acquire both locks.
    bool success = false;
    if (atomicCAS(&from_account->lock, 0, 1) == 0) {
      if (atomicCAS(&to_account->lock, 0, 1) == 0) {
        // Great! Note down our success and execute the tx.
        success = true;
        from_account->value -= tx.amount;
        to_account->value += tx.amount;
        // Release the inner lock.
        atomicExch(&to_account->lock, 0);
      }
      // Release the outer lock.
      atomicExch(&from_account->lock, 0);
    }

    // Check if this succeded.
    // If it didn't we have to try again.
    if (!success) {
      i -= blockDim.x * cluster_size;

      if (use_random_backoff) {
        waitRandomCycles();
      }
    }
  }

  cluster.sync();

  // Finally, write back to main memory.
  for (size_t i = thread_local_idx; i < accounts_per_sm; i += blockDim.x) {
    // printf("cu_accs[%4lu] = %6d\n", block_rank * accounts_per_sm + 1, smem_accs[i].value);
    // Offset the global access by this TB's block rank.
    // cu_accs[block_rank * accounts_per_sm + i] = smem_accs[i];
    cu_accs[i * cluster_size + block_rank] = smem_accs[i];
  }
}
#endif

void cpuAtm(Transaction *txs, size_t total_transactions, BankAccount *accs, size_t total_accounts) {
  // No need for locking in a simple single-threaded execution context.
  for (size_t i = 0; i < total_transactions; ++i) {
    accs[txs[i].from].value -= txs[i].amount;
    accs[txs[i].to].value += txs[i].amount;
  }
}

// Assumes an array with sufficient space has been allocated and initializes it
// with a set of random transactions.
void prepareTransactions(Transaction *txs, size_t total_transactions, size_t total_accounts) {
  // Use a Mersenne Twister to generate the transactions.
  std::random_device rd;
  std::mt19937 rng(rd());
  // Uniformly distribute from and to accounts.
  std::uniform_int_distribution<uint16_t> acc_dist(0, total_accounts - 1);
  // Transactions have to be at least one cent, up to 100 EUR.
  std::uniform_int_distribution<account_t> val_dist(1, MAXIMUM_TX_AMOUNT);

  // Initialize all the transactions.
  for (size_t i = 0; i < total_transactions; ++i) {
    txs[i] = Transaction{
        .from = acc_dist(rng),
        .to = acc_dist(rng),
        .amount = val_dist(rng),
    };
  }
}

// Set up the bank accounts for the benchmark.
// We simply initialize every account to 0 since negative balances are OK.
void prepareBankAccounts(BankAccount *accs, size_t total_accounts) {
  for (size_t i = 0; i < total_accounts; ++i) {
    accs[i].lock = 0;
    accs[i].value = 0;
  }
}

enum class BenchmarkMode { global, shared, clusterDistributed, clusterCentralized };

int main(int argc, char *argv[]) {
  // Use CLI11 to parse arguments for the benchmark.
  CLI::App app("ATM Microbenchmark");

  // Options for the program with defaults.
  BenchmarkMode bmode = BenchmarkMode::global;
  // Map translating between enum variants and their corresponding strings.
  std::map<std::string, BenchmarkMode> bmode_map{{"global", BenchmarkMode::global},
                                                 {"shared", BenchmarkMode::shared},
                                                 {"cluster-centralized", BenchmarkMode::clusterCentralized},
                                                 {"cluster-distributed", BenchmarkMode::clusterDistributed}};
  // And the reverse.
  std::map<BenchmarkMode, std::string> bmode_mapr{{BenchmarkMode::global, "global"},
                                                  {BenchmarkMode::shared, "shared"},
                                                  {BenchmarkMode::clusterCentralized, "cluster-centralized"},
                                                  {BenchmarkMode::clusterDistributed, "cluster-distributed"}};
  app.add_option(
         "--mode", bmode,
         "Determine the fundamental mode of operation for the benchmark.\n"
         "  global:\n"
         "    Accounts are stored and synchronized in global memory and can be accessed by multiple thread blocks.\n"
         "  shared:\n"
         "    Accounts are stored in a single TB's shared memory and can only be accessed by that one TB.\n"
         "    '--total-thread-blocks' must have a value of '1'\n"
         "  cluster-centralized:\n"
         "    Launches all thread blocks as a thread block cluster. Accounts are stored in a single TB's shared "
         "memory\n"
         "    and can be accessed by any TB within the cluster by utlizing the SM-to-SM interconnect.\n"
         "    '--total-thread-blocks' must be a valid TBC size, i.e. '1/2/4/8/16'.\n"
         "  cluster-distributed:\n"
         "    Launches all thread blocks as a thread block cluster. Accounts are distributed across the shared "
         "memories\n"
         "    of all thread blocks / SMs, with all TBs exchanging data (and locks) via the SM-to-SM interconnect.\n"
         "    '--total-thread-blocks' must be a valid TBC size, i.e. '1/2/4/8/16'.")
      ->required()
      ->transform(CLI::CheckedTransformer(bmode_map, CLI::ignore_case))
      ->capture_default_str();

  bool use_random_backoff = false;
  app.add_flag("--use-random-backoff", use_random_backoff,
               "Instead of immediately attempting to take the locks again wait for a small, random amount of time to "
               "minimize contention.")
      ->capture_default_str();

  size_t total_accounts = 1024;
  app.add_option("--total-accounts", total_accounts,
                 "The total number of bank accounts in the simulation. Fewer bank accounts spell higher contention.")
      ->capture_default_str();

  size_t threads_per_block = 1024;
  app.add_option("--threads-per-block", threads_per_block, "The number of threads per thread block.")
      ->capture_default_str();

  size_t total_thread_blocks = 16;
  app.add_option("--total-thread-blocks", total_thread_blocks,
                 "Total number of thread blocks to create on kernel launch.")
      ->capture_default_str();

  size_t total_transactions = 1000000;
  app.add_option(
         "--total-transactions", total_transactions,
         "Total number of transactions to execute. Will be evenly divided across all threads in all thread blocks.")
      ->capture_default_str();

  size_t cluster_dim_x = 1;
  app.add_option("--cluster-dim-x", cluster_dim_x, "Cluster Dimension x (only relevant in '--mode cluster')")
      ->capture_default_str();
  size_t cluster_dim_y = 1;
  app.add_option("--cluster-dim-y", cluster_dim_y, "Cluster Dimension y (only relevant in '--mode cluster')")
      ->capture_default_str();
  size_t cluster_dim_z = 1;
  app.add_option("--cluster-dim-z", cluster_dim_z, "Cluster Dimension z (only relevant in '--mode cluster')")
      ->capture_default_str();

  // Actually parse the arguments.
  CLI11_PARSE(app, argc, argv);

  // Calculate the number of transactions processed per thread:
  size_t transactions_per_thread = total_transactions / (total_thread_blocks * threads_per_block);

  // Validate input.
  if (bmode == BenchmarkMode::shared && total_thread_blocks != 1) {
    std::cout << "Invalid configuration! '--mode shared' requires '--total-thread-blocks 1'." << std::endl;
    exit(1);
  } else if (bmode == BenchmarkMode::clusterCentralized || bmode == BenchmarkMode::clusterDistributed) {
    // In cluster mode, check that the total no. of TBs is a power of 2.
    if (!(total_thread_blocks == 1 || total_thread_blocks == 2 || total_thread_blocks == 4 ||
          total_thread_blocks == 8 || total_thread_blocks == 16)) {
      std::cout << "Invalid config! In cluster modes '--total-thread-blocks' must be one of 1/2/4/8/16" << std::endl;
      exit(1);
    }
    // In cluster mode the cluster dimensions have to match the total TB count.
    size_t cluster_size = cluster_dim_x * cluster_dim_y * cluster_dim_z;
    if (cluster_size != total_thread_blocks) {
      std::cout << "Invalid config! The '--cluster-dim-#' properties don't match the '--total-thread-blocks'."
                << std::endl;
      exit(1);
    }
  }

  // Ensure that the total number of accounts can be cleanly divided accross all thread blocks in the cluster.
  if (bmode == BenchmarkMode::clusterDistributed) {
    if (total_accounts % total_thread_blocks != 0) {
      std::cout << "Invalid config! '--total-accounts' must be divisible by '--total-thread-blocks' in '--mode "
                   "cluster-distributed'."
                << std::endl;
      exit(1);
    }
  }

  // Print out the settings for the logs.
  std::cout << app.get_description() << '\n'
            << "--mode " << bmode_mapr[bmode] << '\n'
            << "--total-accounts " << total_accounts << '\n'
            << "--threads-per-block " << threads_per_block << '\n'
            << "--total-thread-blocks " << total_thread_blocks << '\n'
            << "--total-transactions " << total_transactions << '\n'
            << "--cluster-dim-x " << cluster_dim_x << '\n'
            << "--cluster-dim-y " << cluster_dim_y << '\n'
            << "--cluster-dim-z " << cluster_dim_z << '\n'
            << "Transactions per thread (lower bound): " << transactions_per_thread << std::endl;

  // Reserve memory for and prepare the transactions.
  Transaction *txs = new Transaction[total_transactions];
  prepareTransactions(txs, total_transactions, total_accounts);

  // Run the benchmark in CPU as a comparison point.
  BankAccount *cpu_accs = new BankAccount[total_accounts];
  prepareBankAccounts(cpu_accs, total_accounts);
  std::cout << "Running benchmark on CPU for comparison data ..." << std::endl;
  cpuAtm(txs, total_transactions, cpu_accs, total_accounts);
  std::cout << "Running benchmark on CPU for comparison data ... done!" << std::endl;

  // Next, prepare GPU execution.
  BankAccount *gpu_accs = new BankAccount[total_accounts];
  prepareBankAccounts(gpu_accs, total_accounts);

  // Reserve memory on the GPU.
  BankAccount *cu_accs;
  CUDA_CHECK(cudaMalloc((void **)&cu_accs, total_accounts * sizeof(BankAccount)));
  Transaction *cu_txs;
  CUDA_CHECK(cudaMalloc((void **)&cu_txs, total_transactions * sizeof(Transaction)));

  // Copy over the data.
  CUDA_CHECK(cudaMemcpy(cu_accs, gpu_accs, total_accounts * sizeof(BankAccount), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(cu_txs, txs, total_transactions * sizeof(Transaction), cudaMemcpyHostToDevice));

  // Precalculate the size of shared memory, if used.
  size_t smem_size = total_accounts * sizeof(BankAccount);

  // Actually invoke the kernel on the GPU depending on mode.
  if (bmode == BenchmarkMode::global) {
    std::cout << "Running benchmark with '--mode global' on GPU ..." << std::endl;
    atmKernel_globalMem<<<total_thread_blocks, threads_per_block>>>(cu_accs, total_accounts, cu_txs, total_transactions,
                                                                    use_random_backoff);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "Running benchmark with '--mode global' on GPU ... done!" << std::endl;
  } else if (bmode == BenchmarkMode::shared) {
    std::cout << "Running benchmark with '--mode shared' on GPU ..." << std::endl;
    atmKernel_sharedMem<<<total_thread_blocks, threads_per_block, smem_size>>>(cu_accs, total_accounts, cu_txs,
                                                                               total_transactions, use_random_backoff);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "Running benchmark with '--mode shared' on GPU ... done!" << std::endl;
  } else if (bmode == BenchmarkMode::clusterCentralized || bmode == BenchmarkMode::clusterDistributed) {
#ifdef TM_INCLUDE_CLUSTERING
    // Recalculate the smem-size for the distributed benchmark.
    // Further up we validated that this division has no remainder, so no need to perform ceil-division here.
    if (bmode == BenchmarkMode::clusterDistributed) {
      smem_size = (total_accounts / total_thread_blocks) * sizeof(BankAccount);
    }

    // Set function attributes to allow launching a cluster size of 16.
    CUDA_CHECK(cudaFuncSetAttribute(atmKernel_clusterCentralized, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    CUDA_CHECK(cudaFuncSetAttribute(atmKernel_clusterDistributed, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));

    // Prepare the launch attributes where we actually configure the cluster size.
    cudaLaunchConfig_t config = {0};
    config.gridDim = dim3(cluster_dim_x, cluster_dim_y, cluster_dim_z);
    config.blockDim = threads_per_block;
    config.dynamicSmemBytes = smem_size;

    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = cluster_dim_x;
    attribute[0].val.clusterDim.y = cluster_dim_y;
    attribute[0].val.clusterDim.z = cluster_dim_z;

    config.attrs = attribute;
    config.numAttrs = 1;

    if (bmode == BenchmarkMode::clusterCentralized) {
      std::cout << "Running benchmark with '--mode cluster-centralized' on GPU ..." << std::endl;
      cudaLaunchKernelEx(&config, atmKernel_clusterCentralized, cu_accs, total_accounts, cu_txs, total_transactions,
                         use_random_backoff);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::cout << "Running benchmark with '--mode cluster-centralized' on GPU ... done!" << std::endl;
    } else if (bmode == BenchmarkMode::clusterDistributed) {
      std::cout << "Running benchmark with '--mode cluster-distributed' on GPU ..." << std::endl;
      cudaLaunchKernelEx(&config, atmKernel_clusterDistributed, cu_accs, total_accounts, cu_txs, total_transactions,
                         use_random_backoff);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::cout << "Running benchmark with '--mode cluster-distributed' on GPU ... done!" << std::endl;
    }
#else
    std::cout << "Cannot launch kernel: Cluster support was not compiled into this binary.\n"
              << "Check your build flags." << std::endl;
    exit(1);
#endif
  }

  // std::cout << getLastCudaError() << std::endl;

  // Copy back the results.
  CUDA_CHECK(cudaMemcpy(gpu_accs, cu_accs, total_accounts * sizeof(BankAccount), cudaMemcpyDeviceToHost));

  // Free the memory.
  CUDA_CHECK(cudaFree(cu_accs));
  CUDA_CHECK(cudaFree(cu_txs));

  // Check for errors.
  // Compare CPU and GPU accounts.
  for (size_t i = 0; i < total_accounts; ++i) {
    // printf("cpu_accs[%4lu] = %6d | gpu_accs[%4lu] = %6d\n", i, cpu_accs[i].value, i, gpu_accs[i].value);
    if (cpu_accs[i].value != gpu_accs[i].value) {
      std::cout << "Account value mismatch - benchmark produced incorrect results." << std::endl;
      return EXIT_FAILURE;
    }
  }

  std::cout << "Benchmark finished successfully." << std::endl;
  return EXIT_SUCCESS;
}
