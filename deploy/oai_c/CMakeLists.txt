cmake_minimum_required(VERSION 3.16)
project(nr_ssb_ce_oai C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(_NR_SSB_CE_DEFAULT_AVX2 ON)
else()
    set(_NR_SSB_CE_DEFAULT_AVX2 OFF)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_NR_SSB_CE_TOP_LEVEL ON)
else()
    set(_NR_SSB_CE_TOP_LEVEL OFF)
endif()

option(NR_SSB_CE_ENABLE_AVX2 "Enable AVX2 + FMA SIMD kernels on x86_64" ${_NR_SSB_CE_DEFAULT_AVX2})
option(NR_SSB_CE_BUILD_TESTS "Build standalone C equivalence tests" ${_NR_SSB_CE_TOP_LEVEL})

set(NR_SSB_CE_SOURCES
    src/nr_ssb_ce_common.c
    src/nr_ssb_sp_frontend.c
    src/nr_ssb_sp_sepmixer_v2.c
    src/nr_ssb_mlp_mixer.c
    src/nr_ssb_ce_oai_api.c
)

add_library(nr_ssb_ce_oai STATIC ${NR_SSB_CE_SOURCES})

target_include_directories(nr_ssb_ce_oai
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nr_ssb_ce_oai PRIVATE -Wall -Wextra -Werror -Wpedantic)
    if(NR_SSB_CE_ENABLE_AVX2)
        target_compile_options(nr_ssb_ce_oai PUBLIC -mavx2 -mfma)
    endif()
endif()

target_link_libraries(nr_ssb_ce_oai PUBLIC m)

if(NR_SSB_CE_BUILD_TESTS)
    enable_testing()
    add_executable(test_c_equivalence tests/test_c_equivalence.c)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_c_equivalence PRIVATE -Wall -Wextra -Werror -Wpedantic)
    endif()
    target_link_libraries(test_c_equivalence PRIVATE nr_ssb_ce_oai m)
    add_test(
        NAME test_c_equivalence
        COMMAND test_c_equivalence
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
