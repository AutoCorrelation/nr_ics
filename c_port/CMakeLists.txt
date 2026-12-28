cmake_minimum_required(VERSION 3.16)
project(nr_ssb_mixer C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(NR_SSB_MIXER_BUILD_TESTS "Build standalone verification & benchmark test" ON)
option(NR_SSB_MIXER_OAI_INTEGRATION "Enable OpenAirInterface5G PHY_VARS_NR_UE wrapper" OFF)

add_library(nr_ssb_mixer STATIC
    src/nr_ssb_mixer.c
    src/oai_nr_pbch_mixer_hook.c
)

target_include_directories(nr_ssb_mixer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(nr_ssb_mixer PRIVATE
    -O3 -Wall -Wextra -Werror
)

target_link_libraries(nr_ssb_mixer PUBLIC m)

add_library(nr_ssb_delay_ce STATIC
    src/nr_ssb_delay_ce.c
    src/oai_nr_pbch_delay_ce_hook.c
)

target_include_directories(nr_ssb_delay_ce PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(nr_ssb_delay_ce PRIVATE
    -O3 -Wall -Wextra -Werror
)

target_link_libraries(nr_ssb_delay_ce PUBLIC m)

if(NR_SSB_MIXER_OAI_INTEGRATION)
    target_compile_definitions(nr_ssb_mixer PUBLIC OAI_INTEGRATION)
    target_compile_definitions(nr_ssb_delay_ce PUBLIC OAI_INTEGRATION)
endif()

if(NR_SSB_MIXER_BUILD_TESTS)
    add_executable(test_nr_ssb_mixer tests/test_nr_ssb_mixer.c)
    target_link_libraries(test_nr_ssb_mixer PRIVATE nr_ssb_mixer m)

    add_executable(test_nr_ssb_delay_ce tests/test_nr_ssb_delay_ce.c)
    target_link_libraries(test_nr_ssb_delay_ce PRIVATE nr_ssb_delay_ce m)
endif()
