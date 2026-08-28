#include "kernel.h"

#include <cufftdx.hpp>

using FFT = decltype(cufftdx::Size<128>() + cufftdx::Precision<float>() +
                      cufftdx::Type<cufftdx::fft_type::c2c>() +
                      cufftdx::Direction<cufftdx::fft_direction::forward>() +
                      cufftdx::Block() + cufftdx::SM<700>());

__global__ void kernel(FFT::value_type* data, typename FFT::workspace_type workspace) {
  typename FFT::value_type thread_data[FFT::storage_size];
  extern __shared__ __align__(alignof(float4)) FFT::value_type shared_memory[];
  FFT().execute(thread_data, shared_memory, workspace);
}

void launch() {}
