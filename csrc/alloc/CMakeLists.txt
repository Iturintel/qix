# =========================================================================
# libtnd_alloc.so — CUDA VMM-backed device allocator + C ABI
# =========================================================================
# Linked at runtime by libtnd_preload.so (via dlopen). Not consumed by any
# C++ target inside this tree; the engine code lives in csrc/core/ and uses
# its own allocators. Linux + CUDA only.
#
# See specs/DESIGN_TRT_PRELOAD_ALLOCATOR.md §13.
# =========================================================================

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(STATUS "tnd_alloc: skipped (Linux-only target; current platform = ${CMAKE_SYSTEM_NAME})")
    return()
endif()

if(NOT TND_HAS_CUDA)
    message(STATUS "tnd_alloc: skipped (TND_HAS_CUDA=OFF — VMM Driver API unavailable)")
    return()
endif()

# Locate libcuda for link. Prefer stubs in CI; real driver on host.
find_library(TND_ALLOC_LIBCUDA
    NAMES cuda libcuda.so.1
    HINTS ${CUDAToolkit_LIBRARY_DIR}/stubs
          ${CUDAToolkit_LIBRARY_DIR}
          /usr/local/cuda/lib64/stubs
          /usr/lib/x86_64-linux-gnu
          /usr/lib64)
if(NOT TND_ALLOC_LIBCUDA)
    message(STATUS "tnd_alloc: libcuda not found — target skipped")
    return()
endif()

add_library(tnd_alloc SHARED
    cuda_vmm_pool.cpp
    tnd_alloc_c_api.cpp)
set_target_properties(tnd_alloc PROPERTIES
    OUTPUT_NAME "tnd_alloc"
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON)
target_include_directories(tnd_alloc PUBLIC
    ${CMAKE_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(tnd_alloc PRIVATE ${TND_ALLOC_LIBCUDA} pthread ${CMAKE_DL_LIBS})

# Export the C ABI symbols only; everything else stays hidden so a future
# rename of internal helpers does not break the preload contract.
#
# IMPORTANT: do NOT add -fvisibility=hidden here. The extern "C" entry points
# in tnd_alloc_c_api.cpp carry no visibility attribute, so -fvisibility=hidden
# marks them STV_HIDDEN and the toolchain drops them from .dynsym entirely.
# A linker --version-script CANNOT promote an already-hidden symbol back to
# exported — its `global:` clause then matches nothing, libtnd_alloc.so exports
# zero tnd_alloc_* symbols, and the preload shim's dlsym fails and silently
# falls back to native libcuda (the pool never engages). The version script
# below is therefore the single export-control mechanism: `global: tnd_alloc_*`
# exports the ABI; `local: *` hides every internal helper.
set(_TND_ALLOC_VERSION_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/tnd_alloc.ldver")
file(WRITE "${_TND_ALLOC_VERSION_SCRIPT}"
"TND_ALLOC_1.0 {
  global:
    tnd_alloc_*;
    tnd_vmm_*;
  local:
    *;
};
")
target_link_options(tnd_alloc PRIVATE
    "LINKER:--version-script=${_TND_ALLOC_VERSION_SCRIPT}")

# -------------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------------
if(TND_BUILD_TESTS AND TARGET GTest::gtest_main)
    # The tests exercise both the public C ABI (test_tnd_alloc_c_api.cpp) AND
    # the C++ internals of CudaVmmPool (test_cuda_vmm_pool.cpp). The shipping
    # libtnd_alloc.so hides every non-`tnd_alloc_*` symbol via the version
    # script above, which means the C++ internals are not linkable from the
    # outside — exactly the property we want at ship time. Tests therefore
    # compile the .cpp sources directly into the test binary instead of
    # linking against libtnd_alloc.so. The resulting binary has its own
    # Registry instance, identical behaviour, and full visibility into
    # internal helpers.
    add_executable(tnd_alloc_tests
        cuda_vmm_pool.cpp
        tnd_alloc_c_api.cpp
        ${CMAKE_SOURCE_DIR}/tests/alloc/test_cuda_vmm_pool.cpp
        ${CMAKE_SOURCE_DIR}/tests/alloc/test_tnd_alloc_c_api.cpp)
    target_include_directories(tnd_alloc_tests PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(tnd_alloc_tests PRIVATE
        GTest::gtest_main
        ${TND_ALLOC_LIBCUDA}
        pthread
        ${CMAKE_DL_LIBS})
    include(GoogleTest)
    gtest_discover_tests(tnd_alloc_tests DISCOVERY_MODE PRE_TEST)
endif()

include(GNUInstallDirs)
install(TARGETS tnd_alloc DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES tnd_alloc_c_api.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tnd)
