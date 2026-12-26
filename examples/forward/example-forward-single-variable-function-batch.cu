// C++ includes
#include <cstdlib>
#include <iostream>
#include <vector>

// CUDA and autodiff includes
#include <cuda_runtime.h>
#include <autodiff/forward/dual.hpp>
using namespace autodiff;

// Purpose: there is no CPU counterpart for this example. The other GPU examples launch a
// single thread to mirror their CPU versions; this one shows the typical real-world use,
// where each GPU thread differentiates the same function at a different input point.
// Pitfall: each thread needs its own dual variable. Sharing or reusing one dual across
// threads would mix up the seeding that derivatives() performs on it.

// The single-variable function for which derivatives are needed.
// The host/device functor can be called by autodiff inside the kernel.
struct Function
{
    __host__ __device__ dual operator()(dual x) const
    {
        return 1 + x + x*x + 1/x + log(x);
    }
};

// Each thread evaluates u = f(x) and du/dx for one entry of the input array.
__global__ void evaluate(const double* xs, double* us, double* dudxs, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x; // the global index of this thread
    if(i >= n)                                           // the last block may contain more threads than entries
        return;

    dual x = xs[i];                                      // the input variable, private to this thread and allocated on its stack
    Function f;

    auto values = derivatives(f, wrt(x), at(x));         // evaluate [u, du/dx] together in a single pass

    us[i] = values[0];                                   // store the evaluated output u
    dudxs[i] = values[1];                                // store the evaluated derivative du/dx
}

// Report CUDA runtime errors and stop rather than using invalid results.
void checkCuda(cudaError_t error, const char* operation)
{
    if(error != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(error) << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

int main()
{
    int device;
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");

    cudaDeviceProp properties;
    checkCuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    std::cerr << "GPU device: " << properties.name << std::endl;

    const int n = 8;                                     // the number of points at which f is evaluated
    const size_t bytes = n * sizeof(double);

    std::vector<double> xs(n);                           // the input points x = 1, 2, ..., n on the host
    for(int i = 0; i < n; ++i)
        xs[i] = i + 1.0;

    // Allocate device input and output arrays, then copy the input points to the device.
    double* deviceXs;
    double* deviceUs;
    double* deviceDudxs;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceXs), bytes), "cudaMalloc xs");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceUs), bytes), "cudaMalloc us");
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceDudxs), bytes), "cudaMalloc dudxs");
    checkCuda(cudaMemcpy(deviceXs, xs.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy xs");

    // Launch enough blocks to give every input point its own thread.
    const int threadsPerBlock = 128;
    const int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;

    evaluate<<<blocks, threadsPerBlock>>>(deviceXs, deviceUs, deviceDudxs, n);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    // Copy the completed results from device memory to the host.
    std::vector<double> us(n);
    std::vector<double> dudxs(n);
    checkCuda(cudaMemcpy(us.data(), deviceUs, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy us");
    checkCuda(cudaMemcpy(dudxs.data(), deviceDudxs, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy dudxs");

    checkCuda(cudaFree(deviceXs), "cudaFree xs");
    checkCuda(cudaFree(deviceUs), "cudaFree us");
    checkCuda(cudaFree(deviceDudxs), "cudaFree dudxs");

    for(int i = 0; i < n; ++i)                           // print the evaluated output u and derivative du/dx at each point
        std::cout << "x = " << xs[i] << "  u = " << us[i] << "  du/dx = " << dudxs[i] << std::endl;
}

/*-------------------------------------------------------------------------------------------------
=== Output ===
---------------------------------------------------------------------------------------------------
x = 1  u = 4  du/dx = 3
x = 2  u = 8.19315  du/dx = 5.25
x = 3  u = 14.4319  du/dx = 7.22222
x = 4  u = 22.6363  du/dx = 9.1875
x = 5  u = 32.8094  du/dx = 11.16
x = 6  u = 44.9584  du/dx = 13.1389
x = 7  u = 59.0888  du/dx = 15.1224
x = 8  u = 75.2044  du/dx = 17.1094
-------------------------------------------------------------------------------------------------*/
