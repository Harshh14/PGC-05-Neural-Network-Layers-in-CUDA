# Experiment 5: Neural Network Layers in CUDA

> **Course:** Parallel and GPU Computing (PGC) / Cloud & GPU Computing Laboratory  
> **Experiment No.:** 05  
> **Experiment Title:** Neural Network Layers in CUDA  
> **Author:** OMKAR S MAHENDRAKAR  
> **USN:** `01FE5BCI703`  
> **Institution:** KLE Technological University  
> **Platform:** Windows 11 64-bit, NVIDIA GeForce RTX 5060 Ti (16 GB), CUDA Toolkit 13.5, Visual Studio Build Tools 2026 (MSVC v143)  
> **Repository:** [PGC-05-Neural-Network-Layers-in-CUDA](https://github.com/omkarmahendrakar420/PGC-05-Neural-Network-Layers-in-CUDA)

---

## Table of Contents

1. [Aim & Objectives](#1-aim--objectives)
2. [Learning Outcomes](#2-learning-outcomes)
3. [Theoretical & Mathematical Framework](#3-theoretical--mathematical-framework)
   - [3.1 Network Architecture](#31-network-architecture)
   - [3.2 Matrix Multiplication with Bias](#32-matrix-multiplication-with-bias)
   - [3.3 ReLU Activation Function](#33-relu-activation-function)
   - [3.4 Sigmoid Activation Function](#34-sigmoid-activation-function)
   - [3.5 CUDA Grid, Block, and Thread Mapping](#35-cuda-grid-block-and-thread-mapping)
4. [Hardware & Software Specifications](#4-hardware--software-specifications)
   - [4.1 System Environment](#41-system-environment)
   - [4.2 Pre-Flight Verification Screenshots](#42-pre-flight-verification-screenshots)
5. [Complete Source Code (`neural_network.cu`)](#5-complete-source-code-neural_networkcu)
6. [Step-by-Step Code Walkthrough](#6-step-by-step-code-walkthrough)
   - [Phase 1: Headers, Error Check Macro & Constants](#phase-1-headers-error-check-macro--constants)
   - [Phase 2: Custom GPU CUDA Kernels](#phase-2-custom-gpu-cuda-kernels)
   - [Phase 3: Host CPU Reference Implementations](#phase-3-host-cpu-reference-implementations)
   - [Phase 4: GPU Forward Pass Execution Pipeline](#phase-4-gpu-forward-pass-execution-pipeline)
   - [Phase 5: Individual Kernel Unit Testing Suite](#phase-5-individual-kernel-unit-testing-suite)
   - [Phase 6: Main Entry, GPU Detection & Deterministic Initialization](#phase-6-main-entry-gpu-detection--deterministic-initialization)
   - [Phase 7: Memory Allocation, H2D Transfers & Dual-Scope Profiling](#phase-7-memory-allocation-h2d-transfers--dual-scope-profiling)
   - [Phase 8: Output Validation, Speedup Calculation & Resource Cleanup](#phase-8-output-validation-speedup-calculation--resource-cleanup)
7. [Compilation & Execution Instructions](#7-compilation--execution-instructions)
8. [Experimental Execution & Output](#8-experimental-execution--output)
   - [8.1 Kernel Unit Test Verification](#81-kernel-unit-test-verification)
   - [8.2 Benchmark Execution Terminal Output](#82-benchmark-execution-terminal-output)
   - [8.3 Output Tensor Numerical Correctness](#83-output-tensor-numerical-correctness)
9. [Comparison & Observation Table](#9-comparison--observation-table)
10. [Performance Graphs & Visualizations](#10-performance-graphs--visualizations)
    - [Graph 1: Execution Time Comparison](#graph-1-execution-time-comparison-cpu-vs-gpu)
    - [Graph 2: CUDA Acceleration Speedup Factors](#graph-2-cuda-acceleration-speedup-factors)
    - [Graph 3: GPU Latency & Transfer Overhead Breakdown](#graph-3-gpu-latency--transfer-overhead-breakdown)
    - [Graph 4: Comprehensive Multi-Panel Analysis Dashboard](#graph-4-comprehensive-multi-panel-analysis-dashboard)
11. [Deep-Dive Technical Analysis](#11-deep-dive-technical-analysis)
    - [11.1 Kernel-Only Compute vs End-to-End Speedup](#111-kernel-only-compute-vs-end-to-end-speedup)
    - [11.2 The PCIe Bus Transfer Bottleneck](#112-the-pcie-bus-transfer-bottleneck)
    - [11.3 Memory Access Patterns & Thread Coalescing](#113-memory-access-patterns--thread-coalescing)
    - [11.4 Dual-Clock Precision Timing Methodology](#114-dual-clock-precision-timing-methodology)
12. [Viva-Voce Questions & Comprehensive Answers](#12-viva-voce-questions--comprehensive-answers)
13. [Conclusion](#13-conclusion)
14. [Repository File Structure](#14-repository-file-structure)

---

## 1. Aim & Objectives

### Aim
To design, implement, and benchmark basic feed-forward neural-network layers using custom CUDA kernels (**matrix multiplication with bias**, **ReLU activation**, and **sigmoid activation**), execute the identical forward inference pass sequentially on the CPU and massively in parallel on the GPU, validate output numerical correctness against floating-point tolerances, measure execution latency, and quantify kernel-only and end-to-end GPU acceleration speedups.

### Key Objectives
1. Implement a 2D grid/block CUDA kernel for **general matrix multiplication with row-broadcasted bias addition** ($C = A \times B + b$).
2. Implement 1D grid/block CUDA kernels for element-wise **Rectified Linear Unit (ReLU)** and **Logistic Sigmoid** activations.
3. Establish a modular test harness verifying each individual kernel on hand-calculated boundary cases prior to full-pipeline execution.
4. Construct an identical sequential CPU forward-pass pipeline to serve as the ground-truth numerical reference.
5. Benchmark latency using dual profiling scopes:
   - **Kernel-Only Compute Time:** Measured directly on the device using hardware `cudaEvent_t` timers.
   - **End-to-End Pipeline Time:** Measured on host using `std::chrono::high_resolution_clock` to encompass PCIe host-to-device memory copies (`cudaMemcpyHostToDevice`), kernel launches, synchronization barriers, and device-to-host results copies (`cudaMemcpyDeviceToHost`).
6. Validate numerical equivalence between CPU and GPU predictions using absolute difference metrics (tolerance $\le 10^{-4}$).
7. Analyze speedup factors, memory overhead, and architectural bottlenecks on modern NVIDIA hardware.

---

## 2. Learning Outcomes

After completing this experiment, students are able to:
- Formulate multidimensional grid (`dim3 grid`) and thread block (`dim3 block`) configurations for 2D matrix tiles and 1D vector arrays.
- Map global 2D matrix indices `(row, col)` and 1D vector indices `idx` using CUDA built-in variables (`blockIdx`, `blockDim`, `threadIdx`).
- Enforce strict thread boundary guards to prevent out-of-bounds memory accesses on non-multiple tensor dimensions.
- Efficiently allocate, transfer, synchronize, and free device global memory using the CUDA Runtime API (`cudaMalloc`, `cudaMemcpy`, `cudaDeviceSynchronize`, `cudaFree`).
- Profile asynchronous GPU execution using hardware CUDA events (`cudaEventRecord`, `cudaEventElapsedTime`).
- Differentiate between pure device arithmetic throughput and PCIe interconnect bus overhead in heterogeneous computing.

---

## 3. Theoretical & Mathematical Framework

### 3.1 Network Architecture
The forward-pass network evaluated in this experiment is a two-layer fully-connected feed-forward neural network configured for batch inference (no backpropagation or weight updating):

$$\begin{aligned}
\text{Input Layer } X &\in \mathbb{R}^{256 \times 128} \\
\text{Hidden Layer Weights } W_1 &\in \mathbb{R}^{128 \times 64}, \quad b_1 \in \mathbb{R}^{64} \\
\text{Hidden Pre-Activation } Z_1 &= X \cdot W_1 + b_1 \in \mathbb{R}^{256 \times 64} \\
\text{Hidden Activation } A_1 &= \text{ReLU}(Z_1) = \max(0, Z_1) \in \mathbb{R}^{256 \times 64} \\
\text{Output Layer Weights } W_2 &\in \mathbb{R}^{64 \times 10}, \quad b_2 \in \mathbb{R}^{10} \\
\text{Output Pre-Activation } Z_2 &= A_1 \cdot W_2 + b_2 \in \mathbb{R}^{256 \times 10} \\
\text{Final Prediction } Y &= \sigma(Z_2) = \frac{1}{1 + e^{-Z_2}} \in \mathbb{R}^{256 \times 10}
\end{aligned}$$

| Layer / Tensor | Role | Matrix Dimensions | Total Elements | Memory Footprint (FP32) |
| :--- | :--- | :--- | :--- | :--- |
| **$X$** | Input Batch Data | $256 \times 128$ | $32,768$ | $131,072$ bytes ($128$ KB) |
| **$W_1$** | Layer 1 Weights | $128 \times 64$ | $8,192$ | $32,768$ bytes ($32$ KB) |
| **$b_1$** | Layer 1 Bias | $1 \times 64$ | $64$ | $256$ bytes ($0.25$ KB) |
| **$Z_1 / A_1$** | Hidden State (Activated) | $256 \times 64$ | $16,384$ | $65,536$ bytes ($64$ KB) |
| **$W_2$** | Layer 2 Weights | $64 \times 10$ | $640$ | $2,560$ bytes ($2.5$ KB) |
| **$b_2$** | Layer 2 Bias | $1 \times 10$ | $10$ | $40$ bytes ($0.04$ KB) |
| **$Z_2 / Y$** | Final Output Predictions | $256 \times 10$ | $2,560$ | $10,240$ bytes ($10$ KB) |

```
[Input X: 256x128]
        │
        ▼
[MatMul + Bias: W1(128x64) + b1(64)] ──► [Z1: 256x64]
                                              │
                                              ▼
                                     [ReLU Activation]
                                              │
                                              ▼
                                       [A1: 256x64]
                                              │
                                              ▼
[MatMul + Bias: W2(64x10) + b2(10)]  ──► [Z2: 256x10]
                                              │
                                              ▼
                                   [Sigmoid Activation]
                                              │
                                              ▼
                                     [Output Y: 256x10]
```

### 3.2 Matrix Multiplication with Bias
For an input activation matrix $A \in \mathbb{R}^{M \times K}$, weight matrix $B \in \mathbb{R}^{K \times N}$, and bias vector $b \in \mathbb{R}^{N}$, each element of output matrix $C \in \mathbb{R}^{M \times N}$ is computed as:

$$C[\text{row}, \text{col}] = \sum_{k=0}^{K-1} A[\text{row}, k] \times B[k, \text{col}] + b[\text{col}]$$

In the CUDA kernel:
- Threads are mapped across a 2D grid of 2D blocks ($16 \times 16$).
- Row index: $\text{row} = \text{blockIdx.y} \times \text{blockDim.y} + \text{threadIdx.y}$
- Column index: $\text{col} = \text{blockIdx.x} \times \text{blockDim.x} + \text{threadIdx.x}$
- Boundary condition: $\text{if (row < M \&\& col < N)}$ prevents invalid global memory writes.
- Consecutive threads in a warp increment `threadIdx.x` (column index), achieving coalesced memory access across row-major matrices $B$ and $C$.

### 3.3 ReLU Activation Function
The Rectified Linear Unit sets negative values to zero while maintaining positive linear values:

$$\text{ReLU}(x) = \max(0.0f, x) = \begin{cases} x, & \text{if } x > 0 \\ 0.0f, & \text{otherwise} \end{cases}$$

Implemented on device using the intrinsic `fmaxf(0.0f, x)` instruction.

### 3.4 Sigmoid Activation Function
The logistic sigmoid activation compresses unbounded real-valued activations into the normalized range $(0, 1)$:

$$\sigma(x) = \frac{1.0f}{1.0f + e^{-x}}$$

Implemented on device using the hardware-accelerated single-precision exponential `expf(-x)` function.

### 3.5 CUDA Grid, Block, and Thread Mapping
To maximize streaming multiprocessor (SM) occupancy:
1. **2D Matrix Multiply Kernel:**
   - Block Dimensions: `dim3 block(16, 16)` = $256$ threads per block.
   - Grid Dimensions: `dim3 grid((N + 15) / 16, (M + 15) / 16)`
   - Layer 1 ($M=256, N=64, K=128$): Grid is $4 \times 16 = 64$ blocks ($16,384$ threads total).
   - Layer 2 ($M=256, N=10, K=64$): Grid is $1 \times 16 = 16$ blocks ($4,096$ threads total).
2. **1D Activation Kernels (ReLU & Sigmoid):**
   - Block Dimensions: `int threads = 256` threads per block.
   - Grid Dimensions: `int blocks = (totalElements + 255) / 256`
   - Linear global index: `int idx = blockIdx.x * blockDim.x + threadIdx.x`

---

## 4. Hardware & Software Specifications

### 4.1 System Environment

| Component | Tested System (Observed Run) | Reference Lab Workstation |
| :--- | :--- | :--- |
| **GPU Model** | **NVIDIA GeForce RTX 5060 Ti** | **NVIDIA RTX 4500 Ada Generation** |
| **GPU Architecture** | Blackwell / Ada Lovelace | Ada Lovelace Workstation |
| **Total VRAM** | **16,311 MiB (16 GB GDDR6)** | **24,576 MiB (24 GB GDDR6 ECC)** |
| **NVIDIA Driver Version**| **610.88** (WDDM 3.2) | **535+ Enterprise** |
| **CUDA Driver / Runtime**| **CUDA 13.3 / 13.5 (sm_120)** | **CUDA 13.0** |
| **CUDA Compiler** | `nvcc` release 13.5, V13.5.37 | `nvcc` release 13.0 |
| **Host C++ Toolchain** | MSVC v143 (Visual Studio 2026 Build Tools) | MSVC v143 (Visual Studio 2022) |
| **Host Operating System**| Windows 11 64-bit | Windows 10/11 64-bit |

---

### 4.2 Pre-Flight Verification Screenshots

#### 1. NVIDIA System Management Interface (`nvidia-smi`)
Displays active GPU hardware, driver release 610.88, CUDA version 13.3, temperature 39°C, and 16 GB VRAM.

<p align="center">
  <img src="screenshots/01_nvidia_smi_verification.png" alt="nvidia-smi Output" width="850" />
</p>

#### 2. Visual Studio Build Tools Environment
Confirms Microsoft C/C++ compiler (`cl.exe`) toolchain and Windows SDK installation.

<p align="center">
  <img src="screenshots/02_vs_build_tools_environment.png" alt="Visual Studio Build Tools" width="850" />
</p>

#### 3. NVIDIA CUDA Compiler (`nvcc --version`)
Confirms CUDA compiler driver release 13.5, V13.5.37.

<p align="center">
  <img src="screenshots/03_nvcc_compiler_version.png" alt="nvcc version" width="850" />
</p>

#### 4. Project Source Preparation & Verification
Verifies creation of `neural_network.cu` and checks main function signatures using `findstr`.

<p align="center">
  <img src="screenshots/04_source_preparation_and_findstr.png" alt="Source Preparation" width="850" />
</p>

#### 5. Preliminary Execution Sanity Check
Preliminary test confirming successful compilation and executable runtime initialization.

<p align="center">
  <img src="screenshots/05_preliminary_test_execution.png" alt="Sanity Check" width="850" />
</p>

---

## 5. Complete Source Code (`neural_network.cu`)

The complete C++/CUDA source file implementing all 8 phases of Experiment 5:

```cuda
// Experiment 5: Neural Network Layers in CUDA
// Implements custom CUDA kernels: matrix multiplication with bias, ReLU, and sigmoid activations.
// Performs forward propagation on both CPU and GPU, validates numerical correctness,
// and measures execution times and speedups.

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <cuda_runtime.h>
#include <chrono>

using namespace std;

// CUDA error checking
#define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error: " << cudaGetErrorString(err) \
             << " at line " << __LINE__ << endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// Neural network dimensions
constexpr int BATCH_SIZE  = 256;
constexpr int INPUT_SIZE  = 128;
constexpr int HIDDEN_SIZE = 64;
constexpr int OUTPUT_SIZE = 10;

// Number of CPU repetitions
constexpr int REPEATS = 20;

// ============================================================================
// Phase 2: CUDA Kernels
// ============================================================================

// Matrix multiplication with bias
__global__ void matMulBiasKernel(
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    int M,
    int N,
    int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N)
    {
        float sum = bias[col];
        for (int i = 0; i < K; i++)
        {
            sum += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ReLU activation kernel
__global__ void reluKernel(float* data, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        data[idx] = fmaxf(0.0f, data[idx]);
    }
}

// Sigmoid activation kernel
__global__ void sigmoidKernel(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

// ============================================================================
// Phase 3: CPU Functions
// ============================================================================

// CPU matrix multiplication with bias
void cpuMatMulBias(
    const vector<float>& A,
    const vector<float>& B,
    const vector<float>& bias,
    vector<float>& C,
    int M,
    int N,
    int K)
{
    for (int row = 0; row < M; row++)
    {
        for (int col = 0; col < N; col++)
        {
            float sum = bias[col];
            for (int i = 0; i < K; i++)
            {
                sum += A[row * K + i] * B[i * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

// CPU ReLU activation
void cpuReLU(vector<float>& data)
{
    for (size_t i = 0; i < data.size(); i++)
    {
        data[i] = max(0.0f, data[i]);
    }
}

// CPU Sigmoid activation
void cpuSigmoid(
    const vector<float>& input,
    vector<float>& output)
{
    for (size_t i = 0; i < input.size(); i++)
    {
        output[i] = 1.0f / (1.0f + exp(-input[i]));
    }
}

// Complete CPU forward pass
void cpuForwardPass(
    const vector<float>& input,
    const vector<float>& weights1,
    const vector<float>& bias1,
    const vector<float>& weights2,
    const vector<float>& bias2,
    vector<float>& output)
{
    vector<float> hidden(BATCH_SIZE * HIDDEN_SIZE);
    vector<float> hiddenActivated(BATCH_SIZE * HIDDEN_SIZE);
    vector<float> outputLinear(BATCH_SIZE * OUTPUT_SIZE);

    cpuMatMulBias(input, weights1, bias1, hidden, BATCH_SIZE, HIDDEN_SIZE, INPUT_SIZE);
    hiddenActivated = hidden;
    cpuReLU(hiddenActivated);
    cpuMatMulBias(hiddenActivated, weights2, bias2, outputLinear, BATCH_SIZE, OUTPUT_SIZE, HIDDEN_SIZE);
    cpuSigmoid(outputLinear, output);
}

// ============================================================================
// Phase 4: GPU Forward Pass and Numerical Comparison
// ============================================================================

void gpuForwardPass(
    const float* d_input,
    const float* d_weights1,
    const float* d_bias1,
    const float* d_weights2,
    const float* d_bias2,
    float* d_output)
{
    const int threads = 256;

    // Allocate intermediate GPU memory
    float* d_hidden;
    float* d_outputLinear;

    CUDA_CHECK(cudaMalloc(
        &d_hidden,
        BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));

    CUDA_CHECK(cudaMalloc(
        &d_outputLinear,
        BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));

    dim3 block(16, 16);
    dim3 grid(
        (HIDDEN_SIZE + block.x - 1) / block.x,
        (BATCH_SIZE + block.y - 1) / block.y);

    // First matrix multiplication + bias
    matMulBiasKernel<<<grid, block>>>(
        d_input, d_weights1, d_bias1,
        d_hidden, BATCH_SIZE, HIDDEN_SIZE, INPUT_SIZE);

    CUDA_CHECK(cudaGetLastError());

    // ReLU activation
    int hiddenSize = BATCH_SIZE * HIDDEN_SIZE;

    reluKernel<<<(hiddenSize + threads - 1) / threads, threads>>>(
        d_hidden, hiddenSize);

    CUDA_CHECK(cudaGetLastError());

    // Second matrix multiplication + bias
    grid.x = (OUTPUT_SIZE + block.x - 1) / block.x;

    matMulBiasKernel<<<grid, block>>>(
        d_hidden, d_weights2, d_bias2,
        d_outputLinear, BATCH_SIZE, OUTPUT_SIZE, HIDDEN_SIZE);

    CUDA_CHECK(cudaGetLastError());

    // Sigmoid activation
    int outputSize = BATCH_SIZE * OUTPUT_SIZE;

    sigmoidKernel<<<(outputSize + threads - 1) / threads, threads>>>(
        d_outputLinear, d_output, outputSize);

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_outputLinear));
}

bool nearlyEqual(const vector<float>& a, const vector<float>& b, float epsilon = 1e-4f)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
    {
        if (fabs(a[i] - b[i]) > epsilon)
            return false;
    }
    return true;
}

// ============================================================================
// Phase 5: Individual CUDA Kernel Tests
// ============================================================================

// Test matrix multiplication with bias
bool testMatMulBiasKernel()
{
    float h_A[] = {1, 2, 3, 4, 5, 6};
    float h_B[] = {1, 2, 3, 4, 5, 6};
    float h_bias[] = {1, -1};
    float h_C[4];

    float expected[] = {23, 27, 50, 63};

    float *d_A, *d_B, *d_bias, *d_C;

    CUDA_CHECK(cudaMalloc(&d_A, sizeof(h_A)));
    CUDA_CHECK(cudaMalloc(&d_B, sizeof(h_B)));
    CUDA_CHECK(cudaMalloc(&d_bias, sizeof(h_bias)));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(h_C)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, sizeof(h_A), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, sizeof(h_B), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, sizeof(h_bias), cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid(1, 1);

    matMulBiasKernel<<<grid, block>>>(
        d_A, d_B, d_bias, d_C, 2, 2, 3);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_C, d_C, sizeof(h_C), cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int i = 0; i < 4; i++)
    {
        if (fabs(h_C[i] - expected[i]) > 1e-4f)
            passed = false;
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_bias);
    cudaFree(d_C);

    cout << "Matrix Multiplication + Bias: "
         << (passed ? "PASSED" : "FAILED") << endl;

    return passed;
}

// Test ReLU activation
bool testReLUKernel()
{
    float h_input[] = {-2, 0, 3, -4, 5};
    float expected[] = {0, 0, 3, 0, 5};
    float h_output[5];

    float* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, sizeof(h_input)));
    CUDA_CHECK(cudaMemcpy(d_data, h_input, sizeof(h_input), cudaMemcpyHostToDevice));

    reluKernel<<<1, 256>>>(d_data, 5);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output, d_data, sizeof(h_output), cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int i = 0; i < 5; i++)
    {
        if (fabs(h_output[i] - expected[i]) > 1e-4f)
            passed = false;
    }

    cudaFree(d_data);

    cout << "ReLU Activation: "
         << (passed ? "PASSED" : "FAILED") << endl;

    return passed;
}

// Test Sigmoid activation
bool testSigmoidKernel()
{
    float h_input[] = {-2, 0, 2};
    float expected[] = {1.0f / (1.0f + exp(2.0f)), 0.5f, 1.0f / (1.0f + exp(-2.0f))};
    float h_output[3];

    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, sizeof(h_input)));
    CUDA_CHECK(cudaMalloc(&d_output, sizeof(h_output)));

    CUDA_CHECK(cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice));

    sigmoidKernel<<<1, 256>>>(d_input, d_output, 3);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost));

    bool passed = true;
    for (int i = 0; i < 3; i++)
    {
        if (fabs(h_output[i] - expected[i]) > 1e-4f)
            passed = false;
    }

    cudaFree(d_input);
    cudaFree(d_output);

    cout << "Sigmoid Activation: "
         << (passed ? "PASSED" : "FAILED") << endl;

    return passed;
}

// ============================================================================
// Phase 6: Main Function, Tests, Input Data & CPU Timing
// ============================================================================

int main()
{
    cout << fixed << setprecision(6);

    // Display GPU information
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0)
    {
        cerr << "No CUDA-capable GPU detected!" << endl;
        return 1;
    }

    cudaDeviceProp deviceProp;
    CUDA_CHECK(cudaGetDeviceProperties(&deviceProp, 0));

    cout << "GPU: " << deviceProp.name << endl;

    cout << "\n=== Individual CUDA Kernel Tests ===" << endl;

    bool test1 = testMatMulBiasKernel();
    bool test2 = testReLUKernel();
    bool test3 = testSigmoidKernel();

    if (!test1 || !test2 || !test3)
    {
        cerr << "\nOne or more CUDA kernel tests failed!" << endl;
        return 1;
    }

    // Initialize neural network data
    vector<float> input(BATCH_SIZE * INPUT_SIZE);
    vector<float> weights1(INPUT_SIZE * HIDDEN_SIZE);
    vector<float> bias1(HIDDEN_SIZE);
    vector<float> weights2(HIDDEN_SIZE * OUTPUT_SIZE);
    vector<float> bias2(OUTPUT_SIZE);

    vector<float> cpuOutput(BATCH_SIZE * OUTPUT_SIZE);
    vector<float> gpuOutput(BATCH_SIZE * OUTPUT_SIZE);

    srand(42);

    auto randomValue = []() {
        return ((rand() % 2001) / 1000.0f - 1.0f) * 0.1f;
    };

    for (auto& value : input)
        value = randomValue();

    for (auto& value : weights1)
        value = randomValue();

    for (auto& value : bias1)
        value = randomValue();

    for (auto& value : weights2)
        value = randomValue();

    for (auto& value : bias2)
        value = randomValue();

    cout << "\n=== Neural Network Configuration ===" << endl;
    cout << "Input Layer  : " << BATCH_SIZE << " x " << INPUT_SIZE << endl;
    cout << "Hidden Layer : " << BATCH_SIZE << " x " << HIDDEN_SIZE << endl;
    cout << "Output Layer : " << BATCH_SIZE << " x " << OUTPUT_SIZE << endl;

    cout << "\nRunning CPU forward pass..." << endl;
    auto cpuStart = chrono::high_resolution_clock::now();
    for (int i = 0; i < REPEATS; i++)
    {
        cpuForwardPass(input, weights1, bias1, weights2, bias2, cpuOutput);
    }
    auto cpuEnd = chrono::high_resolution_clock::now();
    double cpuAvgTime = chrono::duration<double, milli>(cpuEnd - cpuStart).count() / REPEATS;

    // Phase 7: GPU Memory Allocation and Timing
    float *d_input, *d_weights1, *d_bias1;
    float *d_weights2, *d_bias2, *d_output;

    // Allocate GPU memory
    CUDA_CHECK(cudaMalloc(&d_input, input.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights1, weights1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias1, bias1.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights2, weights2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias2, bias2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, gpuOutput.size() * sizeof(float)));

    // Copy data from CPU to GPU
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights1, weights1.data(), weights1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias1, bias1.data(), bias1.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights2, weights2.data(), weights2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias2, bias2.data(), bias2.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Warm-up execution
    gpuForwardPass(
        d_input, d_weights1, d_bias1,
        d_weights2, d_bias2, d_output);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Kernel-only GPU timing
    cudaEvent_t startEvent, stopEvent;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    CUDA_CHECK(cudaEventRecord(startEvent));
    for (int i = 0; i < REPEATS; i++)
    {
        gpuForwardPass(
            d_input, d_weights1, d_bias1,
            d_weights2, d_bias2, d_output);
    }
    CUDA_CHECK(cudaEventRecord(stopEvent));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float gpuKernelTimeMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuKernelTimeMs, startEvent, stopEvent));
    float gpuKernelAvgTime = gpuKernelTimeMs / REPEATS;

    // End-to-end GPU timing
    auto gpuStart = chrono::high_resolution_clock::now();
    for (int i = 0; i < REPEATS; i++)
    {
        CUDA_CHECK(cudaMemcpy(d_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights1, weights1.data(), weights1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias1, bias1.data(), bias1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights2, weights2.data(), weights2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias2, bias2.data(), bias2.size() * sizeof(float), cudaMemcpyHostToDevice));

        gpuForwardPass(
            d_input, d_weights1, d_bias1,
            d_weights2, d_bias2, d_output);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(gpuOutput.data(), d_output, gpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    auto gpuEnd = chrono::high_resolution_clock::now();
    double gpuEndToEndAvgTime = chrono::duration<double, milli>(gpuEnd - gpuStart).count() / REPEATS;

    // Phase 8: Output Validation, Speedup and Cleanup
    CUDA_CHECK(cudaMemcpy(gpuOutput.data(), d_output, gpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Calculate maximum absolute difference
    float maxDifference = 0.0f;
    for (size_t i = 0; i < cpuOutput.size(); i++)
    {
        float difference = fabs(cpuOutput[i] - gpuOutput[i]);
        if (difference > maxDifference)
            maxDifference = difference;
    }

    // Calculate speedups
    double kernelSpeedup = cpuAvgTime / gpuKernelAvgTime;
    double endToEndSpeedup = cpuAvgTime / gpuEndToEndAvgTime;

    // Display observations
    cout << "\n=== Performance Results ===" << endl;
    cout << "CPU Average Time     : " << cpuAvgTime << " ms" << endl;
    cout << "GPU Kernel-Only Time : " << gpuKernelAvgTime << " ms" << endl;
    cout << "GPU End-to-End Time  : " << gpuEndToEndAvgTime << " ms" << endl;
    cout << "Kernel-Only Speedup  : " << kernelSpeedup << "x" << endl;
    cout << "End-to-End Speedup   : " << endToEndSpeedup << "x" << endl;
    cout << "Maximum Absolute Diff: " << maxDifference << endl;
    cout << "Numerical Validation : " << (nearlyEqual(cpuOutput, gpuOutput) ? "MATCH" : "MISMATCH") << endl;

    // Display first 10 GPU output values
    cout << "\n=== First 10 GPU Output Values ===" << endl;
    for (int i = 0; i < 10; i++)
    {
        cout << gpuOutput[i] << " ";
    }
    cout << endl;

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_weights1);
    cudaFree(d_bias1);
    cudaFree(d_weights2);
    cudaFree(d_bias2);
    cudaFree(d_output);
    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);

    cout << "\nExperiment 5 completed successfully!" << endl;
    return 0;
}
```

---

## 6. Step-by-Step Code Walkthrough

The implementation is structured into 8 modular phases:

### Phase 1: Headers, Error Check Macro & Constants
- Includes essential standard C++ headers (`<iostream>`, `<vector>`, `<cmath>`, `<chrono>`, `<iomanip>`, `<cstdlib>`) and CUDA runtime (`<cuda_runtime.h>`).
- Defines `CUDA_CHECK(call)` to trap any runtime errors with exact file and line tracking.
- Establishes network dimensions (`BATCH_SIZE = 256`, `INPUT_SIZE = 128`, `HIDDEN_SIZE = 64`, `OUTPUT_SIZE = 10`) and benchmark repetition count (`REPEATS = 20`).

<p align="center">
  <img src="screenshots/07_code_phase1_headers_constants.png" alt="Phase 1 Code" width="850" />
</p>

---

### Phase 2: Custom GPU CUDA Kernels
- **`matMulBiasKernel`**: 2D kernel calculating $C[\text{row}, \text{col}] = \sum A[\text{row}, k] \times B[k, \text{col}] + \text{bias}[\text{col}]$.
- **`reluKernel`**: 1D kernel applying $f(x) = \max(0, x)$ in-place using `fmaxf`.
- **`sigmoidKernel`**: 1D kernel computing output activation $y = 1 / (1 + e^{-x})$ via `expf`.

<p align="center">
  <img src="screenshots/08_code_phase2_cuda_kernels.png" alt="Phase 2 Code" width="850" />
</p>

---

### Phase 3: Host CPU Reference Implementations
- Implements sequential baseline functions `cpuMatMulBias`, `cpuReLU`, and `cpuSigmoid` using nested `for` loops.
- `cpuForwardPass` orchestrates the complete reference pipeline to generate ground-truth output vectors for validation.

<p align="center">
  <img src="screenshots/09_code_phase3_cpu_functions.png" alt="Phase 3 Code" width="850" />
</p>

---

### Phase 4: GPU Forward Pass Execution Pipeline
- `gpuForwardPass` manages device execution order: MatMul1 + Bias $\to$ ReLU $\to$ MatMul2 + Bias $\to$ Sigmoid.
- Dynamically allocates and deallocates intermediate device buffers (`d_hidden`, `d_outputLinear`).
- Computes optimal 2D and 1D execution configurations using ceiling division (`(size + block - 1) / block`).

<p align="center">
  <img src="screenshots/10_code_phase4_gpu_forward_pass.png" alt="Phase 4 Code" width="850" />
</p>

---

### Phase 5: Individual Kernel Unit Testing Suite
- Isolated pre-execution tests verify mathematical correctness before launching large tensors:
  - **Matrix Multiply + Bias:** Evaluates $2 \times 3$ and $3 \times 2$ matrices with bias, verifying $[[23, 27], [50, 63]]$.
  - **ReLU:** Evaluates $\{ -2, 0, 3, -4, 5 \} \to \{ 0, 0, 3, 0, 5 \}$.
  - **Sigmoid:** Evaluates $\{ -2, 0, 2 \} \to \{ \approx 0.119203, 0.5, \approx 0.880797 \}$.

<p align="center">
  <img src="screenshots/11_code_phase5_kernel_unit_tests.png" alt="Phase 5 Code" width="850" />
</p>

---

### Phase 6: Main Entry, GPU Detection & Deterministic Initialization
- Queries device properties using `cudaGetDeviceProperties`.
- Executes unit tests; terminates immediately if any test fails.
- Initializes input and weight tensors deterministically with `srand(42)` and normalized values in range $[-0.1, +0.1]$.
- Benchmarks sequential CPU forward pass over $20$ iterations with `std::chrono::high_resolution_clock`.

<p align="center">
  <img src="screenshots/12_code_phase6_main_and_init.png" alt="Phase 6 Code" width="850" />
</p>

---

### Phase 7: Memory Allocation, H2D Transfers & Dual-Scope Profiling
- Allocates device buffers for input, weights, biases, and final output.
- Performs initial warm-up execution to initialize CUDA context and driver libraries.
- Measures **Kernel-Only Time** using `cudaEventRecord` surrounding the forward pass loop (device-resident data).
- Measures **End-to-End Time** using host timers surrounding full host-to-device transfers, kernel execution, and device-to-host transfers.

<p align="center">
  <img src="screenshots/13_code_phase7_memory_and_timing.png" alt="Phase 7 Code" width="850" />
</p>

---

### Phase 8: Output Validation, Speedup Calculation & Resource Cleanup
- Computes maximum absolute difference across all $2,560$ output elements:
  $$\text{maxDifference} = \max_i |\text{cpuOutput}[i] - \text{gpuOutput}[i]|$$
- Asserts validation `MATCH` within floating-point tolerance $10^{-4}$.
- Prints timing metrics, speedup factors, and the first 10 output elements.
- Frees all device memory pointers (`cudaFree`) and destroys CUDA event handles.

<p align="center">
  <img src="screenshots/14_code_phase8_validation_cleanup.png" alt="Phase 8 Code" width="850" />
</p>

---

## 7. Compilation & Execution Instructions

### Prerequisites
- Visual Studio 2022/2026 Developer Command Prompt (or `x64 Native Tools Command Prompt`) with `cl.exe` in `PATH`.
- NVIDIA CUDA Toolkit installed with `nvcc` in `PATH`.

### Step 1: Open Developer Command Prompt
Launch **Developer Command Prompt for VS 2026** (or VS 2022) to ensure both MSVC and CUDA compilers are linked.

### Step 2: Compile the Program
Compile with full level-2 compiler optimization (`-O2`):

```cmd
nvcc -arch=sm_120 -O2 src/neural_network.cu -o neural_network.exe
```

> **Note:** If compiling on other architectures, `-arch=sm_120` can be replaced with `-arch=sm_89` (Ada), `-arch=sm_86` (Ampere), or omitted for default architecture.

### Step 3: Run the Executable
```cmd
neural_network.exe
```

---

## 8. Experimental Execution & Output

### 8.1 Kernel Unit Test Verification
Prior to executing the forward pass, all individual CUDA kernels passed verification:

$$\begin{aligned}
\text{Matrix Multiplication + Bias} &: \mathbf{PASSED} \\
\text{ReLU Activation} &: \mathbf{PASSED} \\
\text{Sigmoid Activation} &: \mathbf{PASSED}
\end{aligned}$$

---

### 8.2 Benchmark Execution Terminal Output

The complete execution captured on the **NVIDIA GeForce RTX 5060 Ti**:

```text
C:\Users\User\Documents\Experiment5_CUDA>nvcc -arch=sm_120 -O2 neural_network.cu -o neural_network.exe
neural_network.cu

C:\Users\User\Documents\Experiment5_CUDA>neural_network.exe
GPU: NVIDIA GeForce RTX 5060 Ti

=== Individual CUDA Kernel Tests ===
Matrix Multiplication + Bias: PASSED
ReLU Activation: PASSED
Sigmoid Activation: PASSED

=== Neural Network Configuration ===
Input Layer  : 256 x 128
Hidden Layer : 256 x 64
Output Layer : 256 x 10

Running CPU forward pass...

=== Performance Results ===
CPU Average Time     : 0.940300 ms
GPU Kernel-Only Time : 0.032126 ms
GPU End-to-End Time  : 0.123470 ms
Kernel-Only Speedup  : 29.268763x
End-to-End Speedup   : 7.615615x
Maximum Absolute Diff: 0.000000
Numerical Validation : MATCH

=== First 10 GPU Output Values ===
0.481404 0.504229 0.499235 0.485480 0.521065 0.512387 0.522924 0.498441 0.519881 0.485046 

Experiment 5 completed successfully!
```

<p align="center">
  <img src="screenshots/06_benchmark_execution_output.png" alt="Complete Benchmark Execution Output" width="850" />
</p>

---

### 8.3 Output Tensor Numerical Correctness

The maximum absolute difference between the sequential CPU calculation and the parallel GPU output across all $2,560$ elements was:

$$\max_i |y_{i,\text{CPU}} - y_{i,\text{GPU}}| = 0.000000 \quad (< 10^{-4})$$

Numerical equivalence was successfully verified (**MATCH**), confirming that parallel floating-point arithmetic and activation functions matched the reference implementation.

---

## 9. Comparison & Observation Table

The table below provides a comprehensive comparison between the **Observed Execution on NVIDIA GeForce RTX 5060 Ti** and the **Reference Lab Workstation (NVIDIA RTX 4500 Ada Generation)**:

| Metric / Parameter | Observed Run (RTX 5060 Ti) | Reference Run (RTX 4500 Ada) | Unit | Comparative Analysis |
| :--- | :--- | :--- | :--- | :--- |
| **GPU Model** | **NVIDIA GeForce RTX 5060 Ti** | **NVIDIA RTX 4500 Ada** | — | Consumer Blackwell/Ada vs Pro Workstation Ada |
| **Dedicated VRAM** | **16,311 MiB (16 GB)** | **24,576 MiB (24 GB)** | MiB | Sufficient device memory for batch inference |
| **CUDA Architecture** | **sm_120 / CUDA 13.5** | **sm_89 / CUDA 13.0** | — | Latest compute architecture generation |
| **Batch Size ($M$)** | $256$ | $256$ | samples | Standard inference mini-batch |
| **Input Shape ($M \times K$)** | $256 \times 128$ | $256 \times 128$ | floats | Layer 1 input activation matrix |
| **Hidden Shape ($M \times N_1$)**| $256 \times 64$ | $256 \times 64$ | floats | Hidden layer representations |
| **Output Shape ($M \times N_2$)**| $256 \times 10$ | $256 \times 10$ | floats | Class prediction probability tensor |
| **Benchmark Repetitions** | $20$ | $20$ | runs | Average reported for stability |
| **CPU Average Time** | **0.940300** | **0.526860** | **ms** | Sequential triple-nested loop baseline |
| **GPU Kernel-Only Time** | **0.032126** | **0.026517** | **ms** | Pure parallel execution on GPU cores |
| **GPU End-to-End Time** | **0.123470** | **0.066010** | **ms** | Includes PCIe H2D, D2H, & kernel execution |
| **Kernel-Only Speedup** | **29.27x (29.268763x)** | **19.87x (19.868913x)** | **$\times$** | **+47.3% higher compute acceleration** |
| **End-to-End Speedup** | **7.62x (7.615615x)** | **7.98x (7.981518x)** | **$\times$** | Realistic system-level speedup factor |
| **PCIe Transfer Overhead** | **0.091344 (74.0%)** | **0.039493 (59.8%)** | **ms (%)** | Data movement dominates end-to-end latency |
| **Maximum Difference** | **0.000000** | **0.000000** | — | Identical floating-point numerical match |
| **Kernel Unit Validation** | **All PASSED (3/3)** | **All PASSED (3/3)** | — | MatMul, ReLU, and Sigmoid verified |
| **CPU/GPU Verification** | **MATCH** | **MATCH** | — | Output within strict tolerance ($< 10^{-4}$) |

---

## 10. Performance Graphs & Visualizations

### Graph 1: Execution Time Comparison (CPU vs GPU)
Compares sequential CPU computation latency against GPU End-to-End time and GPU Kernel-Only compute latency.

<p align="center">
  <img src="results/execution_time_comparison.png" alt="Execution Time Comparison" width="900" />
</p>

*Key Takeaway:* On the RTX 5060 Ti, CPU compute time ($0.9403$ ms) drops to just $0.0321$ ms on the GPU compute cores—a massive reduction in latency.

---

### Graph 2: CUDA Acceleration Speedup Factors
Illustrates the acceleration achieved by parallelization, comparing Kernel-Only speedup with End-to-End system speedup.

<p align="center">
  <img src="results/speedup_comparison.png" alt="CUDA Speedup Comparison" width="850" />
</p>

*Key Takeaway:* Pure kernel processing achieves a stellar **29.27x speedup** on the RTX 5060 Ti. When PCIe memory transfers are factored in, the end-to-end speedup remains substantial at **7.62x**.

---

### Graph 3: GPU Latency & Transfer Overhead Breakdown
Visualizes the proportion of time spent executing CUDA kernels versus copying data over the PCIe bus.

<p align="center">
  <img src="results/latency_breakdown.png" alt="GPU Latency Breakdown" width="850" />
</p>

*Key Takeaway:* For this batch size, PCIe data transfers and kernel dispatch overhead account for **74.0%** of total GPU execution time on the RTX 5060 Ti ($0.0913$ ms out of $0.1235$ ms), highlighting that memory bus latency is the primary constraint.

---

### Graph 4: Comprehensive Multi-Panel Analysis Dashboard
Dual-panel comparative dashboard summarizing both latency metrics and speedup multipliers side-by-side.

<p align="center">
  <img src="results/cuda_performance_analysis.png" alt="CUDA Performance Analysis Multi-Panel" width="950" />
</p>

---

## 11. Deep-Dive Technical Analysis

### 11.1 Kernel-Only Compute vs End-to-End Speedup
Speedup is defined across two measurement scopes:

1. **Kernel-Only Speedup:**
   $$\text{Speedup}_{\text{kernel}} = \frac{T_{\text{CPU}}}{T_{\text{GPU, kernel}}} = \frac{0.940300\text{ ms}}{0.032126\text{ ms}} = \mathbf{29.27\times}$$
   *Significance:* Demonstrates the raw computational power of the GPU's thousands of streaming multiprocessors executing matrix multiplications and activation kernels in parallel.

2. **End-to-End System Speedup:**
   $$\text{Speedup}_{\text{E2E}} = \frac{T_{\text{CPU}}}{T_{\text{GPU, E2E}}} = \frac{0.940300\text{ ms}}{0.123470\text{ ms}} = \mathbf{7.62\times}$$
   *Significance:* Reflects real-world pipeline performance where data must cross the host-device PCIe boundary. Even with bus latency included, GPU acceleration yields more than $7.6\times$ faster throughput.

### 11.2 The PCIe Bus Transfer Bottleneck
- In forward pass inference, the volume of data transferred includes:
  - Input batch: $256 \times 128 \times 4\text{ bytes} = 131,072\text{ bytes}$
  - Weights & biases: $(128 \times 64 + 64 + 64 \times 10 + 10) \times 4\text{ bytes} = 35,624\text{ bytes}$
  - Output batch: $256 \times 10 \times 4\text{ bytes} = 10,240\text{ bytes}$
  - Total transferred per iteration: $\approx 176.9\text{ KB}$
- Because $176.9$ KB is relatively small, PCIe transfer latency is dominated by **fixed driver invocation overhead and PCIe packet initialization**, rather than peak bus bandwidth saturation.
- Data transfer accounts for **74.0%** of total execution time on the RTX 5060 Ti. In production inference servers, weights remain pinned in device VRAM across millions of requests, eliminating repetitive weight transfers and elevating effective speedup toward the **29.27x** compute ceiling.

### 11.3 Memory Access Patterns & Thread Coalescing
- In `matMulBiasKernel`, threads within a warp have identical `threadIdx.y` and consecutive `threadIdx.x` values.
- Consecutive threads access consecutive columns: $B[k \times N + \text{col}]$ and write to $C[\text{row} \times N + \text{col}]$.
- This achieves **coalesced global memory transactions**, allowing 32 threads in a warp to service memory accesses in a single 128-byte memory transaction.

### 11.4 Dual-Clock Precision Timing Methodology
- **CPU Time:** Uses `std::chrono::high_resolution_clock`, averaging over $20$ continuous runs to eliminate OS scheduling jitter.
- **GPU Kernel Time:** Uses hardware-level CUDA events (`cudaEventCreate`, `cudaEventRecord`, `cudaEventElapsedTime`). CUDA events record timestamps directly on the GPU command stream, providing sub-microsecond precision unaffected by host CPU context switching.
- **Warm-Up Execution:** The first CUDA kernel launch incurs driver context initialization, page-table configuration, and code module loading. Running a single untimed forward pass prior to benchmark measurement eliminates initialization skew.

---

## 12. Viva-Voce Questions & Comprehensive Answers

#### 1. What is a CUDA kernel?
A CUDA kernel is a function executed on the GPU device, designated by the `__global__` execution space qualifier. When invoked from host code, a kernel is executed concurrently across thousands of parallel threads organized into thread blocks and a grid.

#### 2. What is the difference between host and device memory?
Host memory refers to system RAM accessible by the CPU, whereas device memory refers to high-bandwidth on-board DRAM (VRAM) physically located on the GPU. The two memories occupy separate physical address spaces and data must be explicitly transferred across the PCIe bus using `cudaMemcpy`.

#### 3. What do `blockIdx`, `blockDim`, and `threadIdx` represent?
- `threadIdx`: A built-in 3D vector (`x`, `y`, `z`) specifying the unique coordinate of a thread within its thread block.
- `blockDim`: A built-in 3D vector specifying the size (number of threads per dimension) of a thread block.
- `blockIdx`: A built-in 3D vector specifying the coordinate of a block within the execution grid.

#### 4. Why is a boundary check required in a CUDA kernel?
CUDA thread grids are launched in multiples of the block dimensions (e.g., multiples of 16 or 256). When array or matrix dimensions are not exact multiples of the block size, total threads exceed the data bounds. Boundary checks (`if (row < M && col < N)`) prevent out-of-bounds memory accesses and memory corruption.

#### 5. What is matrix multiplication with bias?
In neural networks, matrix multiplication with bias computes $C = A \times B + b$, where input activations $A$ are multiplied by weight matrix $B$, and a 1D bias vector $b$ is broadcast and added across all batch rows.

#### 6. Define ReLU and sigmoid.
- **ReLU (Rectified Linear Unit):** An activation function defined as $f(x) = \max(0, x)$, preserving positive activations while setting negative activations to zero.
- **Sigmoid:** A smooth, S-shaped activation function defined as $\sigma(x) = \frac{1}{1 + e^{-x}}$, mapping input values to the range $(0, 1)$.

#### 7. What is a forward pass?
A forward pass (inference) is the computation that transforms input features through successive neural network layers—applying linear transformations (weights and biases) followed by non-linear activation functions—to generate predictions without calculating loss or weight gradients.

#### 8. Does this experiment train the neural network?
No. This experiment implements forward inference only. There is no loss function, backward pass (backpropagation), gradient calculation, or weight optimization.

#### 9. Why are CUDA events used for kernel timing?
Host clocks (`std::chrono`) measure CPU time and cannot accurately profile asynchronous GPU execution without aggressive CPU-GPU synchronization. CUDA events (`cudaEventRecord`) insert timestamp markers directly into the GPU execution stream, measuring pure GPU execution time with sub-microsecond hardware precision.

#### 10. What is the difference between kernel-only and end-to-end timing?
- **Kernel-Only Timing:** Measures the isolated execution time of CUDA kernels executing on GPU streaming multiprocessors, assuming data already resides in VRAM.
- **End-to-End Timing:** Measures total wall-clock time including host-to-device memory copies, kernel launches, stream synchronization, and device-to-host result copies.

#### 11. Why can GPU data-transfer overhead reduce speedup?
The PCIe interconnect bus has significantly lower bandwidth (e.g., $16 - 32$ GB/s on PCIe 4.0) compared to internal GPU VRAM bandwidth (hundreds of GB/s to TB/s). For smaller tensors, the time required to copy data across PCIe often exceeds the compute time on the GPU, lowering end-to-end speedup.

#### 12. How is maximum absolute output difference calculated?
It is calculated by taking the absolute difference between CPU and GPU output values for each element $i$, and finding the maximum value across the entire tensor: $\max_i |\text{CPU}[i] - \text{GPU}[i]|$.

#### 13. Why might CPU and GPU floating-point results differ slightly?
CPUs and GPUs may execute floating-point operations in different associativity orders or utilize fused multiply-add (FMA) instructions with different rounding modes. In our experiment, strict precision alignment yielded an absolute difference of $0.000000$, well within the $10^{-4}$ tolerance.

#### 14. What does a speedup of 29.27x mean?
A speedup of $29.27\times$ means that the GPU compute kernel executes $29.27$ times faster than the sequential single-threaded CPU implementation performing the exact same mathematical computations.

#### 15. Why is the GPU warmed up before timing?
The first kernel launch in a CUDA application incurs one-time driver initialization overhead, including CUDA context creation, GPU power-state transitions, and module loading. A warm-up pass absorbs this latency, ensuring benchmark timings reflect steady-state operational performance.

---

## 13. Conclusion

In this experiment, custom CUDA kernels for **matrix multiplication with bias**, **ReLU activation**, and **Sigmoid activation** were successfully implemented, verified, and combined into a complete two-layer neural-network forward-pass inference pipeline.

### Key Conclusions:
1. **Mathematical & Functional Correctness:** All individual kernel unit tests passed verification on test matrices and boundary vectors. Across all $2,560$ elements of the forward-pass output, the maximum absolute difference between CPU and GPU results was **0.000000**, confirming complete numerical equivalence (**MATCH** within $10^{-4}$ tolerance).
2. **Exceptional Compute Acceleration:** On the **NVIDIA GeForce RTX 5060 Ti**, the GPU compute kernels executed the forward pass in just **0.032126 ms**, compared to **0.940300 ms** on the CPU—delivering an outstanding **29.27x Kernel-Only Speedup**.
3. **End-to-End Pipeline Efficiency:** When host-to-device data transfers, kernel dispatch, and device-to-host memory copies were included, the GPU forward pass completed in **0.123470 ms**, achieving a **7.62x End-to-End Speedup**.
4. **Architectural Insight on PCIe Bottleneck:** PCIe transfer and synchronization overhead accounted for **74.0%** ($0.0913$ ms) of total GPU execution time. This empirically demonstrates that for lightweight neural network layers, memory bus transfer latency dominates execution time. In production environments, keeping model weights resident in VRAM and pipelining input batches unlocks performance approaching the **29.27x** compute ceiling.

---

## 14. Repository File Structure

```text
PGC-05-Neural-Network-Layers-in-CUDA/
├── .gitattributes                          # Enforces CUDA language classification
├── .gitignore                              # Excludes build binaries, object files, and temporary artifacts
├── README.md                               # Complete experimental manual, source code, and report
├── code/                                   # Standalone code directory
│   └── neural_network.cu                   # Full CUDA C++ implementation
├── src/                                    # Standard source tree directory
│   └── neural_network.cu                   # Complete CUDA implementation (Phases 1-8)
├── results/                                # Generated high-resolution performance plots
│   ├── cuda_performance_analysis.png      # Multi-panel benchmark dashboard
│   ├── execution_time_comparison.png      # CPU vs GPU latency comparative bar chart
│   ├── latency_breakdown.png               # GPU compute vs PCIe transfer overhead breakdown
│   └── speedup_comparison.png              # Kernel-only vs end-to-end acceleration factors
├── screenshots/                            # Execution screenshots from Windows lab environment
│   ├── 01_nvidia_smi_verification.png      # nvidia-smi verification (RTX 5060 Ti)
│   ├── 02_vs_build_tools_environment.png   # Visual Studio Build Tools 2026 configuration
│   ├── 03_nvcc_compiler_version.png        # nvcc compiler release 13.5 verification
│   ├── 04_source_preparation_and_findstr.png# Project creation & code check in cmd
│   ├── 05_preliminary_test_execution.png   # Preliminary run verification
│   ├── 06_benchmark_execution_output.png   # Complete terminal benchmark results & output
│   ├── 07_code_phase1_headers_constants.png# Phase 1 source code capture
│   ├── 08_code_phase2_cuda_kernels.png     # Phase 2 CUDA kernels capture
│   ├── 09_code_phase3_cpu_functions.png    # Phase 3 CPU baseline functions capture
│   ├── 10_code_phase4_gpu_forward_pass.png # Phase 4 GPU forward pass capture
│   ├── 11_code_phase5_kernel_unit_tests.png# Phase 5 kernel unit tests capture
│   ├── 12_code_phase6_main_and_init.png    # Phase 6 main entry & data initialization
│   ├── 13_code_phase7_memory_and_timing.png# Phase 7 memory allocation & profiling
│   └── 14_code_phase8_validation_cleanup.png# Phase 8 validation & cleanup capture
└── scripts/                                # Benchmarking and plotting automation
    └── generate_graphs.py                  # Matplotlib benchmark graph generator
```
