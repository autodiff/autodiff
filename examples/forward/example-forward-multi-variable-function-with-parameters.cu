// C++ includes
#include <cstdlib>
#include <iostream>

// CUDA and autodiff includes
#include <cuda_runtime.h>
#include <autodiff/forward/dual.hpp>
using namespace autodiff;

// A type defining parameters for a function of interest
struct Params
{
    dual a;
    dual b;
    dual c;
};

// The function that depends on parameters for which derivatives are needed.
// The host/device functor can be called by autodiff inside the kernel.
struct Function
{
    __host__ __device__ dual operator()(dual x, const Params& params) const
    {
        return params.a * sin(x) + params.b * cos(x) + params.c * sin(x)*cos(x);
    }
};

struct Result
{
    double u;
    double dudx;
    double duda;
    double dudb;
    double dudc;
};

__global__ void evaluate(Result* result)
{
    // The parameters and input dual scalar are allocated on the device stack.
    Params params;   // initialize the parameter variables
    params.a = 1.0;  // the parameter a of type dual, not double!
    params.b = 2.0;  // the parameter b of type dual, not double!
    params.c = 3.0;  // the parameter c of type dual, not double!

    dual x = 0.5;  // the input variable x
    Function f;
    dual u = f(x, params);  // the output variable u

    double dudx = derivative(f, wrt(x), at(x, params));        // evaluate the derivative du/dx
    double duda = derivative(f, wrt(params.a), at(x, params)); // evaluate the derivative du/da
    double dudb = derivative(f, wrt(params.b), at(x, params)); // evaluate the derivative du/db
    double dudc = derivative(f, wrt(params.c), at(x, params)); // evaluate the derivative du/dc

    result->u = val(u);
    result->dudx = dudx;
    result->duda = duda;
    result->dudb = dudb;
    result->dudc = dudc;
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
    std::cout << "du/da = " << result.duda << std::endl; // print the evaluated derivative du/da
    std::cout << "du/db = " << result.dudb << std::endl; // print the evaluated derivative du/db
    std::cout << "du/dc = " << result.dudc << std::endl; // print the evaluated derivative du/dc
}

// Higher-order cross derivatives, such as du/dx/da, require higher-order dual types.

/*-------------------------------------------------------------------------------------------------
=== Output ===
---------------------------------------------------------------------------------------------------
u = 3.4968
du/dx = 1.53964
du/da = 0.479426
du/db = 0.877583
du/dc = 0.420735
-------------------------------------------------------------------------------------------------*/
