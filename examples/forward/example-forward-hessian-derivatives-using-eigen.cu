// C++ includes
#include <cstdlib>
#include <iostream>

// CUDA, Eigen, and autodiff includes
#include <cuda_runtime.h>
#include <autodiff/forward/dual.hpp>
// Unlike the scalar-only CUDA examples, this one stores dual numbers inside Eigen
// matrices. dual/eigen.hpp registers dual as an Eigen scalar (NumTraits and
// ScalarBinaryOpTraits) and pulls in <Eigen/Core> for Vector3d and Matrix3d.
#include <autodiff/forward/dual/eigen.hpp>
using namespace autodiff;

// Fixed-size Eigen types live on the device stack, so no heap allocation occurs in the kernel.
// Pitfall: the CPU example's dynamic types (VectorXdual2nd, VectorXdual, MatrixXd) allocate
// and resize their storage on the heap at runtime. Eigen does not support that in device
// code, so these types must not be used inside a kernel or a __device__ function.
using Vector3dual2nd = Eigen::Matrix<dual2nd, 3, 1>;

// The scalar function for which the gradient is needed.
// The host/device functor can be called by autodiff inside the kernel.
struct Function
{
    __host__ __device__ dual2nd operator()(const Vector3dual2nd& x) const
    {
        return x.cwiseProduct(x).sum(); // sum([x(i) * x(i) for i = 1:3])
    }
};

struct Result
{
    double u;
    Eigen::Vector3d g;
    Eigen::Matrix3d H;
};

__global__ void evaluate(Result* result)
{
    Vector3dual2nd x; // the input vector x with 3 variables, allocated on the device stack
    x << 1, 2, 3; // x = [1, 2, 3]
    Function f;

    // autodiff::hessian is host-only: it calls g.resize(n) and H.resize(n, n), which
    // requires the dynamic Eigen types described above. Instead, compute the symmetric
    // Hessian directly. Each call seeds x(i) and x(j) and returns [u, du/dxi, d²u/dxidxj].
    for(int i = 0; i < 3; ++i)
    {
        for(int j = i; j < 3; ++j)
        {
            auto values = derivatives(f, wrt(x(i), x(j)), at(x));
            result->u = values[0];                         // the output scalar u = f(x)
            result->g(i) = values[1];                      // the gradient entry du/dxi
            result->H(i, j) = result->H(j, i) = values[2]; // the Hessian entry d²u/dxidxj
        }
    }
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

    // Allocate device output, then launch one thread to evaluate the Hessian.
    Result* deviceResult;
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&deviceResult), sizeof(Result)), "cudaMalloc");

    evaluate<<<1, 1>>>(deviceResult);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    // Copy the completed results from device memory to the host.
    Result result;
    checkCuda(cudaMemcpy(&result, deviceResult, sizeof(Result), cudaMemcpyDeviceToHost), "cudaMemcpy");
    checkCuda(cudaFree(deviceResult), "cudaFree");

    std::cout << "u = "   << result.u << std::endl; // print the evaluated output u
    std::cout << "g = \n" << result.g << std::endl; // print the evaluated gradient vector g = du/dx
    std::cout << "H = \n" << result.H << std::endl; // print the evaluated Hessian matrix H = d²u/dx²
}

/*-------------------------------------------------------------------------------------------------
=== Output ===
---------------------------------------------------------------------------------------------------
u = 14
g =
2
4
6
H =
2 0 0
0 2 0
0 0 2
-------------------------------------------------------------------------------------------------*/
