cmake_minimum_required(VERSION 3.10)
project(WideComp_Artifact C)

set(CMAKE_C_STANDARD 11)

# --------------------------------------------------------------------
# Compiler flags.  The AVX2/AES-NI paths are only needed by the two
# packed drivers (widecomp_montgomery, widecomp_simd); the three
# scalar benches also compile fine without -mavx2.  We enable them by
# default for the whole build so a single `cmake .. && make` produces
# every executable; a portable build without AVX2 can drop -mavx2
# from the flag list below.
# --------------------------------------------------------------------
if(MSVC)
    add_compile_options(/O2 /arch:AVX2 /W4)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-O3 -mavx2 -march=native -Wall -Wextra)
endif()

include_directories(include bench)

# --------------------------------------------------------------------
# Benchmark executables.  Each source is a self-contained translation
# unit whose only project-local dependency is include/widecomp_published.h
# (with widecomp_montgomery.c and widecomp_simd.c additionally pulling
# their sibling SIMD helper header from bench/).  There is no static
# library and no cross-file linkage.
# --------------------------------------------------------------------

# Layer A / B / C unified same-harness measurement (Tables perf-oneshot,
# perf-throughput, samecore in Section 5 of the paper).
add_executable(bench_afh_compress_vs_sponge bench/bench_afh_compress_vs_sponge.c)

# 64->16 external-reference / ablation harness (Anemoi-Jive scalar
# reimplementation and Appendix A external-bench table).
add_executable(bench_compress_64_16 bench/bench_compress_64_16.c)

# Equal-security same-core Layer C variant (identical R=3 core, mode
# overhead isolated).
add_executable(bench_equal_security_modes bench/bench_equal_security_modes.c)

# Montgomery-form AVX2 driver (WideComp Mont AVX2 = 0.561 microseconds
# row in Table plonky3).
add_executable(widecomp_montgomery bench/widecomp_montgomery.c)

# Solinas-form AVX2 SIMD driver (older reference; used only for
# cross-validation against widecomp_montgomery).
add_executable(widecomp_simd bench/widecomp_simd.c)

if(NOT MSVC)
    foreach(_tgt bench_afh_compress_vs_sponge bench_compress_64_16
                 bench_equal_security_modes widecomp_montgomery widecomp_simd)
        target_link_libraries(${_tgt} m)
    endforeach()
endif()
