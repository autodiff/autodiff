// C++ includes
#include <cstdlib>
#include <iostream>

// CUDA and autodiff includes
#include <cuda_runtime.h>
#include <autodiff/forward/dual.hpp>

using namespace autodiff;

// The single-variable function for which derivatives are needed.
// The host/device functor can be called by autodiff inside the kernel.
struct Function
{
    __host__ __device__ dual operator()(dual x) const
    {
        return 1 + x + x*x + 1/x + log(x);
    }
};

struct Result
{
    double u;
    double dudx;
};

__global__ void evaluate(Result* result)
{
    dual x = 2.0;                                 // the input variable, allocated on the device stack
    Function f;
    dual u = f(x);                                // the output variable u
    double dudx = derivative(f, wrt(x), at(x));   // evaluate the derivative du/dx
    result->u = val(u);
    result->dudx = dudx;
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

    // Allocate device output, then launch one thread to evaluate the function.
    Result* deviceResult;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceResult), sizeof(Result)), "cudaMalloc");

    evaluate<<<1, 1>>>(deviceResult);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    // Copy the completed results from device memory to the host.
    Result result;
    checkCuda(cudaMemcpy(&result, deviceResult, sizeof(Result), cudaMemcpyDeviceToHost), "cudaMemcpy");
    checkCuda(cudaFree(deviceResult), "cudaFree");

    std::cout << "u = " << result.u << std::endl;        // print the evaluated output u
    std::cout << "du/dx = " << result.dudx << std::endl; // print the evaluated derivative du/dx
}

/*-------------------------------------------------------------------------------------------------
=== Output ===
---------------------------------------------------------------------------------------------------
u = 8.19315
du/dx = 5.25
-------------------------------------------------------------------------------------------------*/
