cmake_minimum_required(VERSION 3.22.1)

if(NOT TND_REPO_ROOT)
    get_filename_component(TND_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
endif()

include(${TND_REPO_ROOT}/cmake/TndPackagingContracts.cmake)
tnd_capture_requested_cuda_architectures(TND_CUDA_ARCHS_REQUESTED)

# Pass -DCMAKE_CUDA_ARCHITECTURES=80 before project() so even CMake's CUDA
# compiler probe uses the package contract selected for the proof.
project(TndCudaArchContract LANGUAGES CUDA)

find_package(CUDAToolkit REQUIRED)
tnd_resolve_cuda_architectures(
    "${TND_CUDA_ARCHS_REQUESTED}"
    "${CUDAToolkit_VERSION}"
    TND_CUDA_ARCHS_RESOLVED
)
tnd_persist_resolved_cuda_architectures("${TND_CUDA_ARCHS_RESOLVED}")
tnd_cuda_architectures_to_torch(
    "${TND_CUDA_ARCHS_RESOLVED}"
    TND_TORCH_CUDA_ARCH_LIST
)

add_library(tnd_cuda_arch_probe MODULE probe.cu)
set_target_properties(tnd_cuda_arch_probe PROPERTIES
    CUDA_ARCHITECTURES "${TND_CUDA_ARCHS_RESOLVED}"
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    PREFIX ""
)

file(GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/resolved-cuda-architectures.txt"
    CONTENT "${TND_CUDA_ARCHS_RESOLVED}\n${TND_TORCH_CUDA_ARCH_LIST}\n"
)
message(STATUS
    "CUDA architecture proof target: ${TND_CUDA_ARCHS_RESOLVED} "
    "(Torch: ${TND_TORCH_CUDA_ARCH_LIST})")
