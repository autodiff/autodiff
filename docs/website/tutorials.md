# Tutorials

We present here some examples demonstrating the use of {{autodiff}} for
computing different types of derivatives. We welcome any contribution towards
improving and expanding this list of examples. We would also love to hear your
suggestions on how to better demonstrate the capabilities of {{autodiff}}.

## Forward mode

### Derivatives of a single-variable function

{{ inputcpp('examples/forward/example-forward-single-variable-function.cpp') }}

### Derivatives of a single-variable function using a custom scalar (complex)

{{ inputcpp('examples/forward/example-forward-single-variable-function-custom-scalar.cpp') }}

### Derivatives of a multi-variable function

{{ inputcpp('examples/forward/example-forward-multi-variable-function.cpp') }}

### Derivatives of a multi-variable function with parameters

{{ inputcpp('examples/forward/example-forward-multi-variable-function-with-parameters.cpp') }}

### Derivatives of a multi-variable function that also relies on analytical derivatives

{{ inputcpp('examples/forward/example-forward-multi-variable-combine-analytical-derivative.cpp') }}

### Gradient vector of a scalar function

{{ inputcpp('examples/forward/example-forward-gradient-derivatives-using-eigen.cpp') }}

### Gradient vector of a scalar function with parameters

{{ inputcpp('examples/forward/example-forward-gradient-derivatives-using-eigen-with-parameters.cpp') }}

### Jacobian matrix of a vector function

{{ inputcpp('examples/forward/example-forward-jacobian-derivatives-using-eigen.cpp') }}

### Jacobian matrix of a vector function with parameters

{{ inputcpp('examples/forward/example-forward-jacobian-derivatives-using-eigen-with-parameters.cpp') }}

### Jacobian matrix of a vector function using memory maps

{{ inputcpp('examples/forward/example-forward-jacobian-derivatives-using-eigen-map.cpp') }}

### Higher-order cross derivatives of a scalar function

{{ inputcpp('examples/forward/example-forward-higher-order-cross-derivatives.cpp') }}

### Higher-order directional derivatives of a scalar function

{{ inputcpp('examples/forward/example-forward-higher-order-directional-derivatives.cpp') }}

### Higher-order directional derivatives of a vector function

{{ inputcpp('examples/forward/example-forward-higher-order-directional-derivatives-using-eigen.cpp') }}

### Taylor series of a scalar function along a direction

{{ inputcpp('examples/forward/example-forward-directional-taylor-series.cpp') }}

### Taylor series of a vector function along a direction

{{ inputcpp('examples/forward/example-forward-directional-taylor-series-using-eigen.cpp') }}

## Forward mode on the GPU (CUDA)

The forward-mode number types of {{autodiff}} (`dual`, `dual2nd`, ..., `real`, `real4th`, ...) are
plain fixed-size types, so they can be used as local variables inside CUDA kernels. The examples
below are GPU versions of the forward-mode examples above. Each one has the same file name with a
`.cu` extension and prints the same output (the GPU name is printed to stderr). One extra example
shows batch evaluation with many GPU threads.

All examples follow the same pattern:

1. The function is written as a functor with a `__host__ __device__` call operator.
2. A `__global__` kernel creates the input variables on the device stack and calls
   `derivative` or `derivatives`, exactly as on the CPU.
3. The host allocates device memory with `cudaMalloc`, launches the kernel, checks
   `cudaGetLastError()` and `cudaDeviceSynchronize()`, copies the results back with `cudaMemcpy`,
   and frees the memory with `cudaFree`.

!!! attention "Pitfalls when using {{autodiff}} in CUDA kernels"

    - **Everything called from a kernel must be `__host__ __device__`**, including helper
      functions and hand-written analytical derivatives. A host-only function cannot be called
      from device code, even through a `dual` wrapper.
    - **Use fixed-size types only.** Dynamic Eigen types such as `VectorXdual`, `VectorXreal`
      and `MatrixXd` allocate memory on the heap at runtime, which Eigen does not support in
      device code. Use fixed-size types such as `Eigen::Matrix<dual2nd, 3, 1>` and
      `Eigen::Matrix3d` instead.
    - **`gradient`, `jacobian`, `hessian` and `taylorseries` are host-only.** In a kernel, call
      `derivatives(f, wrt(...), at(...))` directly (see the Hessian example below).
    - **Reverse mode (`var`) cannot be used in kernels**, since it builds an expression graph
      on the heap.
    - **Custom scalar types must be device-capable**, e.g. `thrust::complex` instead of
      `std::complex`.
    - **Prefer explicit `cudaMalloc`/`cudaMemcpy` to Unified Memory** (`__managed__`). Unified
      Memory may fail with `cudaErrorNotSupported` on virtualized GPUs (vGPU), WSL2 and some
      cloud VMs.
    - **Eigen is required.** {{autodiff}} marks its functions for device use with Eigen's
      `EIGEN_DEVICE_FUNC`, so CUDA code needs Eigen to be found even when it uses no Eigen
      types.

When CMake finds both a CUDA compiler and Eigen, every `.cu` file in `examples/forward/` is built
as a target named after the file with a `-cuda` suffix, e.g.:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target example-forward-single-variable-function-cuda
./build/examples/forward/example-forward-single-variable-function-cuda
```

Replace `86` with the compute capability of your GPU. Without a CUDA compiler or Eigen, these
targets are skipped and CPU builds are unaffected.

### Derivatives of a single-variable function on the GPU

The minimal pattern: a `dual` variable on the device stack and `derivative(f, wrt(x), at(x))`
inside a kernel.

{{ inputcode('examples/forward/example-forward-single-variable-function.cu', 'cuda') }}

### Derivatives of a single-variable function at many points on the GPU

This example has no CPU counterpart. It copies an array of input points to the device and
launches one thread per point. Each thread has its own `dual` variable and computes `u` and
`du/dx` in a single pass with `derivatives(f, wrt(x), at(x))`.

{{ inputcode('examples/forward/example-forward-single-variable-function-batch.cu', 'cuda') }}

### Derivatives of a single-variable function using a custom scalar (complex) on the GPU

`std::complex` cannot be used in device code, so this example uses `thrust::complex<double>`
and specializes `autodiff::detail::ArithmeticTraits` for it.

{{ inputcode('examples/forward/example-forward-single-variable-function-custom-scalar.cu', 'cuda') }}

### Derivatives of a multi-variable function with parameters on the GPU

Derivatives with respect to the input `x` and to parameters stored as `dual` members of a
`Params` struct created inside the kernel.

{{ inputcode('examples/forward/example-forward-multi-variable-function-with-parameters.cu', 'cuda') }}

### Derivatives of a multi-variable function that also relies on analytical derivatives on the GPU

Wraps existing `double` functions with hand-written derivatives into `dual` functions. All of
these functions must be marked `__host__ __device__`.

{{ inputcode('examples/forward/example-forward-multi-variable-combine-analytical-derivative.cu', 'cuda') }}

### Higher-order cross derivatives of a scalar function on the GPU

Mixed derivatives up to 4th order with `dual4th` variables on the device stack.

{{ inputcode('examples/forward/example-forward-higher-order-cross-derivatives.cu', 'cuda') }}

### Hessian matrix of a scalar function on the GPU

Uses the fixed-size `Eigen::Matrix<dual2nd, 3, 1>` instead of `VectorXdual2nd`. Since
`autodiff::hessian` is host-only, the kernel fills the symmetric Hessian directly with
`derivatives(f, wrt(x(i), x(j)), at(x))` for `j >= i`.

{{ inputcode('examples/forward/example-forward-hessian-derivatives-using-eigen.cu', 'cuda') }}

## Reverse mode

### Single-variable function

{{ inputcpp('examples/reverse/example-reverse-single-variable-function.cpp') }}

### Multi-variable function

{{ inputcpp('examples/reverse/example-reverse-multi-variable-function.cpp') }}

### Multi-variable function with conditional

{{ inputcpp('examples/reverse/example-reverse-conditional.cpp') }}

### Multi-variable function with parameters

{{ inputcpp('examples/reverse/example-reverse-multi-variable-function-with-parameters.cpp') }}

### Gradient of a scalar function

{{ inputcpp('examples/reverse/example-reverse-gradient-derivatives-using-eigen.cpp') }}

### Hessian of a scalar function

{{ inputcpp('examples/reverse/example-reverse-hessian-derivatives-using-eigen.cpp') }}

### Higher-order derivatives of a single-variable function

{{ inputcpp('examples/reverse/example-reverse-higher-order-derivatives-single-variable-function.cpp') }}

### Higher-order derivatives of a multi-variable function

{{ inputcpp('examples/reverse/example-reverse-higher-order-derivatives-multi-variable-function.cpp') }}

## Integration with CMake-based projects

Integrating {{autodiff}} in a CMake-based project is very simple as shown next.

Let's assume our CMake-based project consists of two files: `main.cpp` and
`CMakeLists.txt`, whose contents are shown below:

----

**main.cpp**
{{ inputcpp('examples/cmake-project/main.cpp') }}

**CMakeLists.txt**

{{ inputcode('examples/cmake-project/CMakeLists.txt', 'cmake') }}

----

In the `CMakeLists.txt` file, note the use of the command:

```cmake
find_package(autodiff)
```

to find the header files of the {{autodiff}} library, and the command:

```cmake
target_link_libraries(app autodiff::autodiff)
```
to link the executable target `app` against the {{autodiff}} library
(`autodiff::autodiff`) using CMake's modern target-based design.

To build the application, do:

```bash
mkdir build && cd build
cmake .. -DCMAKE_PREFIX_PATH=/path/to/autodiff/install/dir
make
```

!!! attention

    If {{autodiff}} has been installed system-wide, then the CMake argument
    `CMAKE_PREFIX_PATH` should not be needed. Otherwise, you will need to specify
    where {{autodiff}} is installed in your machine. For example:

    ```bash
    cmake .. -DCMAKE_PREFIX_PATH=$HOME/local
    ```

    assuming directory `$HOME/local` is where {{autodiff}} was installed to, which
    should then contain the following directory:

    ```
    $HOME/local/include/autodiff/
    ```

    where the {{autodiff}} header files are located.

To execute the application, do:

```bash
./app
```
