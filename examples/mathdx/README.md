# mathdx Example

This example demonstrates using [MathDX](https://developer.nvidia.com/mathdx) (specifically cuFFTDx) with
`cuda_library`. Unlike the CUDA Toolkit itself, MathDX is fetched from its own standalone archive via the
`cuda.mathdx` module extension tag (or the `mathdx_archive` repository rule under `WORKSPACE`) instead of
`cuda.component`/`cuda.redist_json`. See the root [README](../../README.md#mathdx-cufftdx-cublasdx-cusolverdx-curanddx-nvcompdx)
for how that's wired up in `MODULE.bazel`/`WORKSPACE.bazel` here in `examples/`.

`kernel.cu` runs a single 128-point, single-precision, complex-to-complex forward FFT on the GPU using
`@mathdx//:cufftdx`, using [`CUFFTDX_SKIP_IF_NOT_APPLICABLE_SM`](https://docs.nvidia.com/cuda/cufftdx) to
instantiate the FFT for a handful of common architectures and picking the one that matches the GPU actually
present at run time. `examples/.bazelrc` sets `--features=arch_native` so, absent an explicit `--cuda_archs`,
nvcc targets whatever GPU is on the build machine (`-arch=native`) instead of nvcc's own default virtual
architecture; this means the example works out of the box without needing to hardcode a single architecture.
Building for other/multiple architectures (e.g. `--cuda_archs=sm_80,sm_90`) works the same way, so long as a
matching `case` exists in `kernel.cu`'s `launch()`.

## Building and running

From the `examples` directory:

```bash
bazel run //mathdx:main
```

Expected output (the exact values depend on the GPU/SM the example is compiled and run on; this is
from an SM86 GPU):

```
cuFFTDx computed a 128-point forward FFT on SM860, first 4 output bins:
  X[0] = (8128.000000, 0.000000)
  X[1] = (-63.999928, 2607.071045)
  X[2] = (-63.999985, 1302.750000)
  X[3] = (-64.000008, 867.626831)
```
