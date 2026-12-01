#include <iostream>
#include <infiniband/verbs.h>
#include <cuda_runtime.h>
#include <vector>

void check_cuda_error(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error: " << msg << " - " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
}

int main() {
    std::cout << "[Boilerplate] Initializing GPUDirect RDMA Test..." << std::endl;

    // 1. Get RDMA Devices
    int num_devices = 0;
    struct ibv_device **dev_list = ibv_get_device_list(&num_devices);
    if (!dev_list || num_devices == 0) {
        std::cerr << "Error: No RDMA devices found. (Expected in K8S without device plugin)" << std::endl;
        // In a real environment, we'd exit here. For the boilerplate compilation test, we just warn.
        // We will proceed to demonstrate the logic, though it will crash if dev_list is null, so we mock or exit.
        std::cout << "[Boilerplate] Exiting early due to lack of hardware." << std::endl;
        return 0;
    }

    struct ibv_device *ib_dev = dev_list[0];
    std::cout << "[Boilerplate] Found RDMA device: " << ibv_get_device_name(ib_dev) << std::endl;

    // 2. Open Device Context
    struct ibv_context *context = ibv_open_device(ib_dev);
    if (!context) {
        std::cerr << "Error: Unable to open device context." << std::endl;
        ibv_free_device_list(dev_list);
        exit(EXIT_FAILURE);
    }

    // 3. Allocate Protection Domain
    struct ibv_pd *pd = ibv_alloc_pd(context);
    if (!pd) {
        std::cerr << "Error: Unable to allocate protection domain." << std::endl;
        ibv_close_device(context);
        exit(EXIT_FAILURE);
    }

    // 4. Allocate GPU Memory
    size_t size = 1024 * 1024 * 10; // 10 MB for testing
    void *gpu_ptr = nullptr;
    check_cuda_error(cudaMalloc(&gpu_ptr, size), "cudaMalloc");

    std::cout << "[Boilerplate] Allocated 10MB of GPU memory at " << gpu_ptr << std::endl;

    // 5. Register Memory Region (The GPUDirect RDMA magic step)
    // nvidia-peermem must be loaded for this to accept a GPU pointer.
    struct ibv_mr *mr = ibv_reg_mr(pd, gpu_ptr, size,
                                   IBV_ACCESS_LOCAL_WRITE |
                                   IBV_ACCESS_REMOTE_READ |
                                   IBV_ACCESS_REMOTE_WRITE);

    if (!mr) {
        std::cerr << "Error: Failed to register GPU memory region. Is nvidia-peermem loaded?" << std::endl;
        // Cleanup
        cudaFree(gpu_ptr);
        ibv_dealloc_pd(pd);
        ibv_close_device(context);
        ibv_free_device_list(dev_list);
        exit(EXIT_FAILURE);
    }

    std::cout << "[Boilerplate] Successfully registered GPU memory with RDMA! RKey: " << mr->rkey << std::endl;

    // 6. Cleanup
    ibv_dereg_mr(mr);
    cudaFree(gpu_ptr);
    ibv_dealloc_pd(pd);
    ibv_close_device(context);
    ibv_free_device_list(dev_list);

    std::cout << "[Boilerplate] Test complete. Cleaned up resources." << std::endl;
    return 0;
}
