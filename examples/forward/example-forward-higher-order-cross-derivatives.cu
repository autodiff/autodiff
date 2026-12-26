// C++ includes
#include <cstdlib>
#include <iostream>

// CUDA and autodiff includes
#include <cuda_runtime.h>
#include <autodiff/forward/dual.hpp>
using namespace autodiff;

// The multi-variable function for which higher-order derivatives are needed (up to 4th order).
// The host/device functor can be called by autodiff inside the kernel.
struct Function
{
    __host__ __device__ dual4th operator()(dual4th x, dual4th y, dual4th z) const
    {
        return 1 + x + y + z + x*y + y*z + x*z + x*y*z + exp(x/y + y/z);
    }
};

struct Result
{
    double u0;
    double ux;
    double uxy;
    double uxyx;
    double uxyxz;
};

__global__ void evaluate(Result* result)
{
    // Higher-order dual scalars are allocated on the device stack.
    dual4th x = 1.0;
    dual4th y = 2.0;
    dual4th z = 3.0;
    Function f;

    auto values = derivatives(f, wrt(x, y, x, z), at(x, y, z));
    result->u0 = values[0];
    result->ux = values[1];
    result->uxy = values[2];
    result->uxyx = values[3];
    result->uxyxz = values[4];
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

    // Allocate device output, then launch one thread to evaluate the derivatives.
    Result* deviceResult;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceResult), sizeof(Result)), "cudaMalloc");

    evaluate<<<1, 1>>>(deviceResult);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    // Copy the completed results from device memory to the host.
    Result result;
    checkCuda(cudaMemcpy(&result, deviceResult, sizeof(Result), cudaMemcpyDeviceToHost), "cudaMemcpy");
    checkCuda(cudaFree(deviceResult), "cudaFree");

    std::cout << "u0 = " << result.u0 << std::endl;       // print the evaluated value of u = f(x, y, z)
    std::cout << "ux = " << result.ux << std::endl;       // print the evaluated derivative du/dx
    std::cout << "uxy = " << result.uxy << std::endl;     // print the evaluated derivative d²u/dxdy
    std::cout << "uxyx = " << result.uxyx << std::endl;   // print the evaluated derivative d³u/dx²dy
    std::cout << "uxyxz = " << result.uxyxz << std::endl; // print the evaluated derivative d⁴u/dx²dydz
}

// Higher-order cross derivatives require higher-order dual types; real types
// are designed for higher-order directional derivatives.

/*-------------------------------------------------------------------------------------------------
=== Output ===
---------------------------------------------------------------------------------------------------
u0 = 27.2113
ux = 13.6056
uxy = 3.33099
uxyx = -0.735916
uxyxz = 0.074335
-------------------------------------------------------------------------------------------------*/
