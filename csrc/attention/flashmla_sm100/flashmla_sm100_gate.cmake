# The build decision for FlashMLA's SM100 sparse prefill, as a function so a
# test can run it under real cmake (tests/test_v4_flashmla_prefill.py) instead
# of reading the text of an if().
#
#   tnd_flashmla_sm100_buildable(<requested> <toolkit_version>
#                                <cuda_architectures> <output_variable>)
#
# ON only when all three hold:
#   * the option was asked for (TND_FLASHMLA_SM100, default ON; the root
#     CMakeLists passes OFF for a torch-free build);
#   * the toolkit is >= 12.9. The TU is compiled as compute_100f, and the
#     family-conditional target needs nvcc 12.9. nvcc 12.8 (the cu128 DEB job)
#     cannot emit it, so that build compiles nothing here;
#   * Blackwell is in the arch scope. Any of 100/100a/100f (B200) or
#     103/103a/103f (B300) counts: one sm_100f cubin runs on both.
#
# Same arithmetic as tnd_fp8_sm100_buildable in cmake/TndPackagingContracts.cmake,
# without the CUTLASS tag test: this TU always compiles against the CUTLASS
# commit FlashMLA itself pins (TND_FLASHMLA_CUTLASS_URL in the root CMakeLists).
#
# list(FIND) rather than IN_LIST: IN_LIST needs policy CMP0057, and a `cmake -P`
# script sets no policy.
function(tnd_flashmla_sm100_buildable requested_flag toolkit_version
                                      cuda_architectures output_variable)
    if(NOT requested_flag)
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    if("${toolkit_version}" STREQUAL ""
       OR "${toolkit_version}" VERSION_LESS "12.9")
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    set(_tnd_arch_list "${cuda_architectures}")
    set(_tnd_blackwell OFF)
    foreach(_tnd_bw 100 100a 100f 103 103a 103f)
        list(FIND _tnd_arch_list "${_tnd_bw}" _tnd_found)
        if(NOT _tnd_found EQUAL -1)
            set(_tnd_blackwell ON)
        endif()
    endforeach()
    if(NOT _tnd_blackwell)
        set(${output_variable} OFF PARENT_SCOPE)
        return()
    endif()

    set(${output_variable} ON PARENT_SCOPE)
endfunction()
