#include "kernel.h"

#include <cuda_runtime_api.h>
#include <cufftdx.hpp>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(expr)                                                \
  do {                                                                  \
    cudaError_t err = (expr);                                           \
    if (err != cudaSuccess) {                                           \
      fprintf(stderr, "CUDA Error Code  : %d\n     Error String: %s\n", \
              err, cudaGetErrorString(err));                            \
      exit(err);                                                        \
    }                                                                   \
  } while (0)

namespace {

template <unsigned int Arch>
using fft_t = decltype(cufftdx::Size<128>() + cufftdx::Precision<float>() +
                        cufftdx::Type<cufftdx::fft_type::c2c>() +
                        cufftdx::Direction<cufftdx::fft_direction::forward>() +
                        cufftdx::Block() + cufftdx::SM<Arch>());

template <class FFT>
__launch_bounds__(FFT::max_threads_per_block) __global__
void fft_kernel(typename FFT::value_type* data, typename FFT::workspace_type workspace) {
  CUFFTDX_SKIP_IF_NOT_APPLICABLE_SM(FFT);

  using complex_type = typename FFT::value_type;
  complex_type thread_data[FFT::storage_size];

  const unsigned int stride = FFT::stride;
  unsigned int index = threadIdx.x;
  for (unsigned int i = 0; i < FFT::elements_per_thread; i++) {
    thread_data[i] = data[index];
    index += stride;
  }

  extern __shared__ __align__(alignof(float4)) complex_type shared_memory[];
  FFT().execute(thread_data, shared_memory, workspace);

  index = threadIdx.x;
  for (unsigned int i = 0; i < FFT::elements_per_thread; i++) {
    data[index] = thread_data[i];
    index += stride;
  }
}

template <unsigned int Arch>
void run() {
  using FFT = fft_t<Arch>;
  using complex_type = typename FFT::value_type;

  const size_t size = cufftdx::size_of<FFT>::value;
  complex_type* data;
  CUDA_CHECK(cudaMallocManaged(&data, size * sizeof(complex_type)));
  for (size_t i = 0; i < size; i++) {
    data[i] = complex_type{float(i), 0.f};
  }

  cudaError_t error_code = cudaSuccess;
  auto workspace = cufftdx::make_workspace<FFT>(error_code);
  CUDA_CHECK(error_code);

  CUDA_CHECK(cudaFuncSetAttribute(fft_kernel<FFT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  FFT::shared_memory_size));
  fft_kernel<FFT><<<1, FFT::block_dim, FFT::shared_memory_size>>>(data, workspace);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  printf("cuFFTDx computed a 128-point forward FFT on SM%u, first 4 output bins:\n", Arch);
  for (size_t i = 0; i < 4; i++) {
    printf("  X[%zu] = (%f, %f)\n", i, data[i].x, data[i].y);
  }

  CUDA_CHECK(cudaFree(data));
}

unsigned int device_sm_arch() {
  int device;
  CUDA_CHECK(cudaGetDevice(&device));
  int major = 0;
  int minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  return static_cast<unsigned int>(major) * 100 + static_cast<unsigned int>(minor) * 10;
}

}  // namespace

void launch() {
  switch (device_sm_arch()) {
    case 750:
      return run<750>();
    case 800:
      return run<800>();
    case 860:
      return run<860>();
    case 870:
      return run<870>();
    case 890:
      return run<890>();
    case 900:
      return run<900>();
    case 1000:
      return run<1000>();
    case 1030:
      return run<1030>();
    case 1100:
      return run<1100>();
    case 1200:
      return run<1200>();
    case 1210:
      return run<1210>();
    default:
      fprintf(stderr, "No cuFFTDx instantiation available for SM%u; add one to kernel.cu.\n",
              device_sm_arch());
      exit(1);
  }
}
