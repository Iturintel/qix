#include <cuda_runtime.h>

__global__ void tnd_cuda_arch_probe_kernel(int* value) {
#if defined(__CUDA_ARCH__)
    *value = __CUDA_ARCH__;
#else
    *value = 0;
#endif
}

extern "C" void tnd_launch_cuda_arch_probe(int* value) {
    tnd_cuda_arch_probe_kernel<<<1, 1>>>(value);
}
