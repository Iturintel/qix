#include <iostream>
#include <ucp/api/ucp.h>
#include <cuda_runtime.h>

void check_cuda_error(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error: " << msg << " - " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
}

int main() {
    std::cout << "[UCX Boilerplate] Initializing UCP Context for GPUDirect RDMA..." << std::endl;

    // 1. Initialize UCP Context
    ucp_params_t ucp_params;
    ucp_params.field_mask = UCP_PARAM_FIELD_FEATURES;
    ucp_params.features   = UCP_FEATURE_RMA; // Remote Memory Access

    ucp_config_t *config;
    ucp_config_read(NULL, NULL, &config);

    ucp_context_h ucp_context;
    ucs_status_t status = ucp_init(&ucp_params, config, &ucp_context);
    ucp_config_release(config);

    if (status != UCS_OK) {
        std::cerr << "Error: Failed to initialize UCP context." << std::endl;
        return 1;
    }

    // 2. Allocate GPU Memory
    size_t size = 1024 * 1024 * 10; // 10 MB
    void *gpu_ptr = nullptr;
    check_cuda_error(cudaMalloc(&gpu_ptr, size), "cudaMalloc");
    std::cout << "[UCX Boilerplate] Allocated 10MB of GPU memory at " << gpu_ptr << std::endl;

    // 3. Register GPU Memory with UCX
    ucp_mem_map_params_t mem_params;
    mem_params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | 
                            UCP_MEM_MAP_PARAM_FIELD_LENGTH;
    mem_params.address    = gpu_ptr;
    mem_params.length     = size;

    ucp_mem_h mem_handle;
    status = ucp_mem_map(ucp_context, &mem_params, &mem_handle);

    if (status != UCS_OK) {
        std::cerr << "Error: Failed to map GPU memory with UCX. Is nvidia-peermem loaded?" << std::endl;
        cudaFree(gpu_ptr);
        ucp_cleanup(ucp_context);
        return 1;
    }

    std::cout << "[UCX Boilerplate] Successfully mapped GPU memory with UCX!" << std::endl;

    // 4. Pack Memory Handle (to send RKey to remote peer out-of-band)
    void *rkey_buffer;
    size_t rkey_buffer_size;
    status = ucp_rkey_pack(ucp_context, mem_handle, &rkey_buffer, &rkey_buffer_size);
    
    if (status == UCS_OK) {
        std::cout << "[UCX Boilerplate] Packed RKey buffer size: " << rkey_buffer_size << " bytes." << std::endl;
        ucp_rkey_buffer_release(rkey_buffer);
    }

    // 5. Cleanup
    ucp_mem_unmap(ucp_context, mem_handle);
    cudaFree(gpu_ptr);
    ucp_cleanup(ucp_context);

    std::cout << "[UCX Boilerplate] Test complete. Cleaned up resources." << std::endl;
    return 0;
}
