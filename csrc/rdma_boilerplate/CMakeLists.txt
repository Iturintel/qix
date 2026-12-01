cmake_minimum_required(VERSION 3.17)
project(rdma_boilerplate CXX)

set(CMAKE_CXX_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
find_library(IBVERBS_LIBRARY ibverbs)

find_path(UCP_INCLUDE_DIR ucp/api/ucp.h)
find_library(UCP_LIBRARY ucp)

add_executable(rdma_boilerplate rdma_boilerplate.cpp)
target_link_libraries(rdma_boilerplate CUDA::cudart)
if(IBVERBS_LIBRARY)
    target_link_libraries(rdma_boilerplate ${IBVERBS_LIBRARY})
endif()

add_executable(ucx_boilerplate ucx_boilerplate.cpp)
target_link_libraries(ucx_boilerplate CUDA::cudart)
if(UCP_LIBRARY)
    target_link_libraries(ucx_boilerplate ${UCP_LIBRARY})
endif()
