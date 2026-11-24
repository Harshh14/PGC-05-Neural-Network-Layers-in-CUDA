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
