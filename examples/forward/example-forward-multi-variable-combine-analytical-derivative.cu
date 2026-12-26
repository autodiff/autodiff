// C++ includes
#include <cstdlib>
#include <iostream>

// CUDA and autodiff includes
#include <cuda_runtime.h>
#include <autodiff/forward/dual.hpp>
using namespace autodiff;

// Purpose: GPU adaptation of example-forward-multi-variable-combine-analytical-derivative.cpp.
// Existing GPU codes often already contain plain double functions with hand-written
// derivatives. This example shows how to wrap them so that autodiff can combine their
// analytical derivatives with automatically computed ones inside a kernel.
// Pitfall: every wrapped function and its derivatives must also be __host__ __device__;
// a plain host function cannot be called from device code, even through a dual wrapper.

// Define functions A, Ax, Ay using double; analytical derivatives are available.
__host__ __device__ double  A(double x, double y) { return x*y; }
__host__ __device__ double Ax(double x, double y) { return y; }
__host__ __device__ double Ay(double x, double y) { return x; }

// Define functions B, Bx, By using double; analytical derivatives are available.
__host__ __device__ double  B(double x, double y) { return x + y; }
__host__ __device__ double Bx(double x, double y) { return 1.0; }
__host__ __device__ double By(double x, double y) { return 1.0; }

// Wrap A into Adual function so that it can be used within autodiff-enabled codes.
__host__ __device__ dual Adual(dual const& x, dual const& y)
{
    dual res = A(x.val, y.val);

    if(x.grad != 0.0)
        res.grad += x.grad * Ax(x.val, y.val);

    if(y.grad != 0.0)
        res.grad += y.grad * Ay(x.val, y.val);

    return res;
}

// Wrap B into Bdual function so that it can be used within autodiff-enabled codes.
__host__ __device__ dual Bdual(dual const& x, dual const& y)
{
    dual res = B(x.val, y.val);

    if(x.grad != 0.0)
        res.grad += x.grad * Bx(x.val, y.val);

    if(y.grad != 0.0)
        res.grad += y.grad * By(x.val, y.val);

    return res;
}

// Define autodiff-enabled C function that relies on Adual and Bdual.
// The host/device functor can be called by autodiff inside the kernel.
struct Function
{
    __host__ __device__ dual operator()(dual const& x, dual const& y) const
    {
        const auto A = Adual(x, y);
        const auto B = Bdual(x, y);
        return A*A + B;
    }
};

struct Result
{
    double C0;
    double Cx;
    double Cy;
};

__global__ void evaluate(Result* result)
{
    dual x = 1.0; // the input variables, allocated on the device stack
    dual y = 2.0;
    Function C;

    dual C0 = C(x, y);

    // Compute derivatives of C with respect to x and y using autodiff!
    result->C0 = val(C0);
    result->Cx = derivative(C, wrt(x), at(x, y));
    result->Cy = derivative(C, wrt(y), at(x, y));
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

    // Compute expected analytical derivatives of C with respect to x and y on the host
    double x0 = 1.0;
    double y0 = 2.0;
    double expectedCx = 2.0*A(x0, y0)*Ax(x0, y0) + Bx(x0, y0);
    double expectedCy = 2.0*A(x0, y0)*Ay(x0, y0) + By(x0, y0);

    std::cout << "C0 = " << result.C0 << "\n";

    std::cout << "Cx(computed) = " << result.Cx << "\n";
    std::cout << "Cx(expected) = " << expectedCx << "\n";

    std::cout << "Cy(computed) = " << result.Cy << "\n";
    std::cout << "Cy(expected) = " << expectedCy << "\n";
}

/*-------------------------------------------------------------------------------------------------
=== Output ===
---------------------------------------------------------------------------------------------------
C0 = 7
Cx(computed) = 5
Cx(expected) = 5
Cy(computed) = 9
Cy(expected) = 9
-------------------------------------------------------------------------------------------------*/
