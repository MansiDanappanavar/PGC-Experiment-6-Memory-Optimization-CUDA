# Parallel & GPU Computing Lab

## Experiment 6: Memory Optimization in CUDA

This experiment investigates the impact of global-memory access patterns, shared-memory tiling and bank-conflict padding on CUDA kernel performance using an NVIDIA GeForce RTX 5060 Ti GPU.

Two complementary workloads are evaluated:

1. **Part A – Matrix Transpose (4096 × 4096):** Comparison of naive uncoalesced global-memory access against an optimized coalesced shared-memory tiled transpose.
2. **Part B – Naive Matrix Multiplication (1024 × 1024):** Performance evaluation of a CUDA matrix multiplication kernel in which each thread computes one output element.

The experiment evaluates execution time, effective memory bandwidth, speedup and numerical correctness across three complete benchmark runs.

---

## Table of Contents

1. Aim and Experimental Setup
2. Concepts and Kernel Implementation
3. Performance Formulas
4. Repository Structure
5. Execution Procedure
6. Experimental Results
7. Performance Visualizations
8. Result Analysis and Discussion
9. Conclusion
10. Technologies Used

---

## 1. Aim and Experimental Setup

### Aim

To study the effect of global-memory access patterns on CUDA performance by comparing uncoalesced and coalesced matrix transpose implementations and benchmarking a naive CUDA matrix multiplication kernel.

### Experimental Objectives

- Understand global-memory coalescing.
- Implement naive matrix transpose.
- Implement shared-memory tiled matrix transpose.
- Understand shared-memory bank conflicts.
- Apply padding to avoid bank conflicts.
- Implement naive CUDA matrix multiplication.
- Measure execution time and effective bandwidth.
- Compare GPU performance across multiple runs.
- Verify numerical correctness.

### Experimental Configuration

| Parameter | Details |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| CUDA Architecture | sm_120 |
| Programming Language | CUDA C++ |
| Build Environment | Windows CUDA Developer Command Prompt |
| Matrix Transpose Size | 4096 × 4096 |
| Matrix Multiplication Size | 1024 × 1024 |
| Data Type | Float32 |
| Thread Block | 32 × 32 |
| Grid Dimensions | 128 × 128 |
| Benchmark Runs | 3 complete runs |
| Compiler | NVCC |
| Compilation Optimization | -O2 |

---

## 2. Concepts and Kernel Implementation

### 2.1 Uncoalesced Matrix Transpose

In a naive matrix transpose, adjacent CUDA threads read contiguous elements from the input matrix.

However, when writing the transposed matrix, adjacent threads access locations separated by a large row stride.

This produces strided global-memory writes and reduces memory coalescing efficiency.

For an input matrix A:

\[
B[j][i]=A[i][j]
\]

The uncoalesced implementation performs contiguous reads but non-contiguous writes.

### 2.2 Coalesced Matrix Transpose

The optimized implementation uses shared memory to reorganize matrix elements before writing them to global memory.

The process involves:

1. Loading a 32 × 32 tile from global memory.
2. Storing the tile in shared memory.
3. Synchronizing threads using `__syncthreads()`.
4. Reading the tile in transposed order.
5. Writing the output using swapped block coordinates.

This ensures that adjacent threads access contiguous global-memory locations during output writes.

### 2.3 Shared-Memory Bank-Conflict Padding

Shared memory is divided into multiple banks that allow parallel access.

Bank conflicts occur when multiple threads access different addresses in the same bank simultaneously.

The experiment uses a padded shared-memory tile:

```cuda
__shared__ float tile[32][33];
```

Instead of using a 32 × 32 array, an additional column is introduced.

The extra column changes the memory stride and prevents the 32-way bank conflicts associated with column-wise transposed access in the original layout.

### 2.4 Naive Matrix Multiplication

The second part implements a basic CUDA matrix multiplication kernel.

Each CUDA thread computes one output element:

\[
C[i][j]=\sum_{k=0}^{N-1}A[i][k]B[k][j]
\]

The implementation uses global memory to access input matrices.

Since shared-memory tiling is not used, input data is repeatedly loaded from global memory.

This serves as a baseline for future optimized matrix multiplication implementations.

---

## 3. Performance Formulas

### 3.1 Average Execution Time

\[
T_{avg}=\frac{T_1+T_2+T_3}{3}
\]

### 3.2 Transpose Speedup

\[
Speedup=\frac{T_{uncoalesced}}{T_{coalesced}}
\]

### 3.3 Effective Memory Bandwidth

For one read and one write of an N × N float matrix:

\[
Bandwidth=\frac{2\times N\times N\times4}{T}
\]

### 3.4 Matrix Multiplication Performance

The total floating-point operations are:

\[
FLOPS=2N^3
\]

Performance in GFLOPS:

\[
GFLOPS=\frac{2N^3}{T\times10^9}
\]

---

## 4. Repository Structure

```text
Experiment_6/
│
├── README.md
│
├── images/
│   ├── 01_compile_and_run1.png
│   ├── 02_complete_run2.png
│   ├── 03_complete_run3.png
│   ├── 04_initial_transpose_validation.png
│   ├── performance_comparison_dashboard.png
│   ├── transpose_execution_and_bandwidth.png
│   ├── transpose_speedup_analysis.png
│   └── naive_matmul_performance.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── Makefile
│   └── exp6.cu
│
└── .gitignore
```

### Source File Description

| File | Description |
|---|---|
| `src/exp6.cu` | Contains uncoalesced transpose, coalesced transpose and naive matrix multiplication CUDA kernels. |
| `src/Makefile` | Automates compilation using NVCC. |
| `scripts/generate_charts.py` | Generates performance comparison and analysis charts. |
| `images/` | Contains execution screenshots and performance graphs. |

---

## 5. Execution Procedure

### Step 1: Open CUDA Developer Command Prompt

Open the CUDA-enabled Visual Studio Developer Command Prompt.

### Step 2: Navigate to the Working Directory

```bash
cd C:\CUDA_Labs
```

### Step 3: Compile the CUDA Program

```bash
nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe
```

### Step 4: Execute the Program

```bash
exp6.exe
```

### Step 5: Repeat the Experiment

Execute the program three times and record:

- Uncoalesced transpose execution time.
- Coalesced transpose execution time.
- Effective memory bandwidth.
- Transpose speedup.
- Matrix multiplication execution time.
- Matrix multiplication GFLOPS.
- Correctness status.

### Step 6: Generate Performance Charts

```bash
python scripts/generate_charts.py
```

---

## 6. Experimental Results

### 6.1 Part A – Matrix Transpose (4096 × 4096)

The experiment compares the naive uncoalesced transpose against the optimized shared-memory tiled transpose.

| Execution | Uncoalesced Time (ms) | Uncoalesced BW (GB/s) | Coalesced Time (ms) | Coalesced BW (GB/s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Run 1 | 0.791 | 169.65 | 0.455 | 294.91 | 1.74× |
| Run 2 | 0.822 | 163.28 | 0.447 | 300.29 | 1.84× |
| Run 3 | 0.814 | 164.85 | 0.429 | 312.94 | 1.90× |
| **Average** | **0.809** | **165.93** | **0.444** | **302.71** | **1.83×** |

All three runs passed the transpose correctness checks.

### 6.2 Supplementary Initial Transpose Validation

An additional initial validation was performed before the three complete benchmark runs.

| Metric | Uncoalesced | Coalesced |
|---|---:|---:|
| Execution Time | 0.823 ms | 0.423 ms |
| Bandwidth | 163.00 GB/s | 317.00 GB/s |
| Speedup | — | 1.94× |
| Correctness | PASS | PASS |

This supplementary run is excluded from the three-run averages.

### 6.3 Part B – Naive Matrix Multiplication (1024 × 1024)

| Execution | Execution Time (ms) | Performance (GFLOPS) | Correctness |
|---|---:|---:|---|
| Run 1 | 1.546 | 1388.80 | PASS |
| Run 2 | 1.527 | 1406.63 | PASS |
| Run 3 | 1.516 | 1416.18 | PASS |
| **Average** | **1.530** | **1403.87** | **PASS** |

All matrix multiplication runs passed numerical verification.

---

## 7. Execution Screenshots and Performance Visualizations

### 7.1 Complete Run 1 – Compilation and Execution

This screenshot includes CUDA compilation and the complete execution results for both matrix transpose and matrix multiplication.

![Complete Run 1](images/01_compile_and_run1.png)

### 7.2 Complete Run 2

This screenshot shows the second complete benchmark run, including transpose performance and matrix multiplication results.

![Complete Run 2](images/02_complete_run2.png)

### 7.3 Complete Run 3

This screenshot shows the third complete benchmark run and its performance measurements.

![Complete Run 3](images/03_complete_run3.png)

### 7.4 Initial Transpose Validation

Supplementary validation demonstrating the correctness of both transpose implementations.

![Initial Transpose Validation](images/04_initial_transpose_validation.png)

### 7.5 Performance Comparison Dashboard

The dashboard presents an overall comparison of transpose and matrix multiplication performance.

![Performance Comparison Dashboard](images/performance_comparison_dashboard.png)

### 7.6 Transpose Execution and Bandwidth Comparison

The graph compares execution time and effective memory bandwidth between uncoalesced and coalesced implementations.

![Transpose Execution and Bandwidth](images/transpose_execution_and_bandwidth.png)

### 7.7 Transpose Speedup Analysis

The graph illustrates the performance improvement achieved across the three benchmark runs.

![Transpose Speedup Analysis](images/transpose_speedup_analysis.png)

### 7.8 Naive Matrix Multiplication Performance

The graph presents matrix multiplication execution time and achieved GFLOPS across the three runs.

![Naive Matrix Multiplication Performance](images/naive_matmul_performance.png)

---

## 8. Result Analysis and Discussion

### 8.1 Coalesced Global-Memory Access

The coalesced transpose outperformed the uncoalesced implementation in all three benchmark runs.

Average execution time decreased from 0.809 ms to 0.444 ms.

This produced an average speedup of 1.83×.

The optimized implementation improves performance by ensuring that adjacent threads access contiguous global-memory locations during writes.

### 8.2 Effective Memory Bandwidth

The average effective bandwidth increased from:

- Uncoalesced: 165.93 GB/s.
- Coalesced: 302.71 GB/s.

This represents an improvement of approximately 82.4%.

Shared-memory tiling and bank-conflict padding contribute to better memory-access efficiency.

### 8.3 Shared-Memory Bank Conflicts

The padded tile `[32][33]` changes the shared-memory stride.

This avoids the 32-way bank conflicts associated with accessing columns of an unpadded 32 × 32 tile.

### 8.4 Naive Matrix Multiplication Bottleneck

The naive matrix multiplication achieved an average performance of 1403.87 GFLOPS.

However, each thread repeatedly accesses input data from global memory.

Using shared-memory tiling to reuse matrix elements could further improve performance.

### 8.5 Run-to-Run Variations

Small performance variations occurred across the three benchmark runs.

These variations may result from:

- GPU clock frequency changes.
- GPU boost behaviour.
- Operating system scheduling.
- Runtime execution conditions.

Despite these variations, the coalesced transpose consistently outperformed the uncoalesced implementation.

---

## 9. Conclusion

This experiment demonstrates the importance of optimizing global-memory access patterns in CUDA applications.

The major conclusions are:

1. Coalesced memory access significantly improves matrix transpose performance.
2. Shared-memory tiling reduces inefficient global-memory transactions.
3. Padding the shared-memory tile to 32 × 33 avoids bank conflicts during transposed access.
4. The optimized transpose achieved an average speedup of 1.83×.
5. Effective memory bandwidth improved from 165.93 GB/s to 302.71 GB/s.
6. Naive matrix multiplication achieved an average performance of 1403.87 GFLOPS.
7. All three complete benchmark runs passed correctness verification.

The experiment highlights how memory coalescing, shared-memory organization and bank-conflict avoidance are essential techniques for developing efficient GPU programs.

---

## 10. Technologies Used

- CUDA C++
- NVIDIA CUDA Toolkit
- NVIDIA GeForce RTX 5060 Ti
- NVCC Compiler
- Shared Memory
- Global Memory
- CUDA Thread Blocks and Grids
- Python
- Matplotlib
- Windows Developer Command Prompt
- Git
- GitHub

---

**Course:** Parallel and GPU Computing Lab

**Experiment Number:** 6

**Experiment Title:** Memory Optimization in CUDA

**Part A:** Matrix Transpose (4096 × 4096)

**Part B:** Naive Matrix Multiplication (1024 × 1024)

**Average Transpose Speedup:** 1.83×

**Average Coalesced Bandwidth:** 302.71 GB/s

**Average Matrix Multiplication Performance:** 1403.87 GFLOPS

**Correctness:** All three complete runs PASSED
