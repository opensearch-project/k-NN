/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef OPENSEARCH_KNN_SIMD_SQ_SEARCH_MULTIBIT_KERNELS_H
#define OPENSEARCH_KNN_SIMD_SQ_SEARCH_MULTIBIT_KERNELS_H

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "platform_defs.h"

// MinGW GCC cannot keep 32/64-byte AVX values on the 16-byte aligned Win64 stack, so Windows uses the scalar kernels,
// like the SQ indexing kernels in sq/faiss_sq_flat.h.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(_WIN32)
#include <immintrin.h>
#define KNN_SQ_SEARCH_X86 1
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#define KNN_SQ_SEARCH_ARM 1
#endif

namespace knn_jni::simd::similarity_function {

    // Code dot products of the 4-bit query against 1-bit (SINGLE_BIT_QUERY_NIBBLE), 2-bit (DIBIT_QUERY_NIBBLE) and
    // 4-bit (PACKED_NIBBLE) Lucene document codes, for HNSW search over LuceneSqFormat records. These are deliberately
    // separate from the cluster ANN kernels of the ISA files: they are written for scattered records (one query against
    // four records per call, no streaming prefetch) and, being selected at runtime from the CPU's features through
    // function-level target attributes, they use the best instructions the host has whichever simd library was loaded
    // (so AVX-512 VNNI / VPOPCNTDQ on Ice Lake and Zen 4, which load the plain avx512 library, and AVX2 on AVX2-only
    // hosts).
    //
    //   1-bit: the query is 4 bit planes of `n` code bytes (transposeHalfByte); the document is `n` bytes.
    //          dot = sum_p 2^p * popcount(q_p & d), Lucene's int4BitDotProduct.
    //   2-bit: the query is 4 bit planes of `n` = stripe bytes (transposeHalfByte); the document is bit plane 0 then bit
    //          plane 1, `n` bytes each. dot = sum_p 2^p * (popcount(q_p & d_0) + 2 * popcount(q_p & d_1)), Lucene's
    //          int4DibitDotProduct.
    //   4-bit: the query is one 4-bit code per discretized dimension, 2 * `n` bytes; the document is `n` packed bytes.
    //          dot = sum_i q[i] * (d[i] >> 4) + q[i + n] * (d[i] & 0x0F), Lucene's int4DotProductSinglePacked.
    //
    // Every implementation computes the exact integer, so all of them return the same value. The sums are bounded by
    // 15 * dimension (1-bit), 45 * dimension (2-bit) and 450 * (dimension / 2) (4-bit), far inside uint32 for any
    // supported dimension. Tails are either masked loads (AVX-512, which never fault on masked-off bytes) or scalar
    // loops: no implementation reads past the `n` (1-bit: 4n query, n document; 2-bit: 4n query, 2n document; 4-bit:
    // 2n query, n document) bytes it is given.

    enum class SqSearchImpl : int32_t {
        Auto = 0,
        Scalar,
        X86Avx2,          // 1- and 2-bit vpshufb popcount, 4-bit vpmaddubsw + vpmaddwd (256-bit)
        X86Avx512Bw,      // the same on 512-bit with masked tails
        X86Avx512Popcnt,  // 1- and 2-bit: vpopcntq (AVX512-VPOPCNTDQ)
        X86Avx512Vnni,    // 4-bit only: vpdpbusd (AVX512-VNNI)
        Neon,             // 2-bit vcnt, 4-bit umull + uadalp; 1-bit stays in arm_neon_simd_similarity_function.cpp
        NeonDotProd,      // 4-bit only: udot
    };

    static inline const char* sqSearchImplName(const SqSearchImpl impl) {
        switch (impl) {
            case SqSearchImpl::Auto: return "auto";
            case SqSearchImpl::Scalar: return "scalar";
            case SqSearchImpl::X86Avx2: return "x86-avx2";
            case SqSearchImpl::X86Avx512Bw: return "x86-avx512bw";
            case SqSearchImpl::X86Avx512Popcnt: return "x86-avx512-vpopcntdq";
            case SqSearchImpl::X86Avx512Vnni: return "x86-avx512-vnni";
            case SqSearchImpl::Neon: return "neon";
            case SqSearchImpl::NeonDotProd: return "neon-dotprod";
        }
        return "unknown";
    }

    using SqSearchDpFn = uint32_t (*)(const uint8_t* q, const uint8_t* d, int32_t n);
    using SqSearchDp4Fn = void (*)(const uint8_t* q, const uint8_t* d0, const uint8_t* d1, const uint8_t* d2,
                                   const uint8_t* d3, int32_t n, uint32_t* out);
    using SqSearchDp8Fn = void (*)(const uint8_t* q, const uint8_t* const* d, int32_t n, uint32_t* out);

    struct SqSearchKernel {
        SqSearchImpl impl = SqSearchImpl::Scalar;
        SqSearchDpFn dp = nullptr;
        SqSearchDp4Fn dp4 = nullptr;
        // Eight records per call; only set where it measured faster than four (NEON dotprod 4-bit, VPOPCNTDQ 1-bit).
        SqSearchDp8Fn dp8 = nullptr;
        // Document code width (1, 2 or 4) the kernel was resolved for; with `impl` it selects the bulk loop in
        // scoreLuceneSqMultiBit. 0 when the kernel was not produced by resolveSqSearchKernel.
        int32_t bits = 0;
    };

    // ---- Scalar (every platform) ----

    static inline uint64_t sqSearchOneBitTail(const uint8_t* q, const uint8_t* d, const int32_t n, const int32_t from) {
        const uint8_t* q1 = q + n;
        const uint8_t* q2 = q + 2 * static_cast<int64_t>(n);
        const uint8_t* q3 = q + 3 * static_cast<int64_t>(n);
        uint64_t acc = 0;
        int32_t i = from;
        for (; i + 8 <= n; i += 8) {
            uint64_t dw, w0, w1, w2, w3;
            std::memcpy(&dw, d + i, sizeof(uint64_t));
            std::memcpy(&w0, q + i, sizeof(uint64_t));
            std::memcpy(&w1, q1 + i, sizeof(uint64_t));
            std::memcpy(&w2, q2 + i, sizeof(uint64_t));
            std::memcpy(&w3, q3 + i, sizeof(uint64_t));
            acc += static_cast<uint64_t>(__builtin_popcountll(w0 & dw)) + (static_cast<uint64_t>(__builtin_popcountll(w1 & dw)) << 1)
                 + (static_cast<uint64_t>(__builtin_popcountll(w2 & dw)) << 2) + (static_cast<uint64_t>(__builtin_popcountll(w3 & dw)) << 3);
        }
        for (; i < n; ++i) {
            acc += static_cast<uint64_t>(__builtin_popcount(q[i] & d[i])) + (static_cast<uint64_t>(__builtin_popcount(q1[i] & d[i])) << 1)
                 + (static_cast<uint64_t>(__builtin_popcount(q2[i] & d[i])) << 2) + (static_cast<uint64_t>(__builtin_popcount(q3[i] & d[i])) << 3);
        }
        return acc;
    }

    static inline uint32_t sqSearchOneBitScalar(const uint8_t* q, const uint8_t* d, const int32_t n) {
        return static_cast<uint32_t>(sqSearchOneBitTail(q, d, n, 0));
    }

    static inline void sqSearchOneBit4Scalar(const uint8_t* q, const uint8_t* d0, const uint8_t* d1, const uint8_t* d2,
                                             const uint8_t* d3, const int32_t n, uint32_t* out) {
        out[0] = sqSearchOneBitScalar(q, d0, n);
        out[1] = sqSearchOneBitScalar(q, d1, n);
        out[2] = sqSearchOneBitScalar(q, d2, n);
        out[3] = sqSearchOneBitScalar(q, d3, n);
    }

    static inline uint32_t sqSearchDibitScalar(const uint8_t* q, const uint8_t* d, const int32_t n) {
        uint64_t acc0 = 0, acc1 = 0;
        for (int32_t p = 0; p < 4; ++p) {
            const uint8_t* plane = q + static_cast<int64_t>(p) * n;
            uint64_t c0 = 0, c1 = 0;
            for (int32_t i = 0; i < n; ++i) {
                c0 += static_cast<uint64_t>(__builtin_popcount(plane[i] & d[i]));
                c1 += static_cast<uint64_t>(__builtin_popcount(plane[i] & d[n + i]));
            }
            acc0 += c0 << p;
            acc1 += c1 << p;
        }
        return static_cast<uint32_t>(acc0 + (acc1 << 1));
    }

    static inline void sqSearchDibit4Scalar(const uint8_t* q, const uint8_t* d0, const uint8_t* d1, const uint8_t* d2,
                                            const uint8_t* d3, const int32_t n, uint32_t* out) {
        out[0] = sqSearchDibitScalar(q, d0, n);
        out[1] = sqSearchDibitScalar(q, d1, n);
        out[2] = sqSearchDibitScalar(q, d2, n);
        out[3] = sqSearchDibitScalar(q, d3, n);
    }

    static inline uint32_t sqSearchNibbleScalar(const uint8_t* q, const uint8_t* d, const int32_t n) {
        uint32_t sum = 0;
        for (int32_t i = 0; i < n; ++i) {
            sum += static_cast<uint32_t>(q[i]) * static_cast<uint32_t>(d[i] >> 4)
                 + static_cast<uint32_t>(q[n + i]) * static_cast<uint32_t>(d[i] & 0x0F);
        }
        return sum;
    }

    static inline void sqSearchNibble4Scalar(const uint8_t* q, const uint8_t* d0, const uint8_t* d1, const uint8_t* d2,
                                             const uint8_t* d3, const int32_t n, uint32_t* out) {
        out[0] = sqSearchNibbleScalar(q, d0, n);
        out[1] = sqSearchNibbleScalar(q, d1, n);
        out[2] = sqSearchNibbleScalar(q, d2, n);
        out[3] = sqSearchNibbleScalar(q, d3, n);
    }

    // The 1- and 4-record entry points (the SqSearchKernel function pointers) of a kernel template KERNEL<N>, carrying the
    // kernel's target attribute so the template inlines into them.
#define KNN_SQ_SEARCH_ENTRY_POINTS(TARGET, KERNEL)                                                                      \
    TARGET static uint32_t KERNEL##One(const uint8_t* q, const uint8_t* d, const int32_t n) {                          \
        uint32_t out;                                                                                                  \
        const uint8_t* one[1] = {d};                                                                                   \
        KERNEL<1>(q, one, n, &out);                                                                                     \
        return out;                                                                                                    \
    }                                                                                                                  \
    TARGET static void KERNEL##Four(const uint8_t* q, const uint8_t* d0, const uint8_t* d1, const uint8_t* d2,          \
                                    const uint8_t* d3, const int32_t n, uint32_t* out) {                               \
        const uint8_t* d[4] = {d0, d1, d2, d3};                                                                        \
        KERNEL<4>(q, d, n, out);                                                                                        \
    }
#define KNN_SQ_SEARCH_NO_TARGET

    // Corrections and score of `count` records whose code dot products are in `dots` (shared by every bulk loop).
    template <typename Format, typename Epilogue>
    static inline void sqSearchFinishRecords(const Format& format, const Epilogue& epilogue, const uint8_t* const* vectors,
                                             const int32_t* internalVectorIds, const uint32_t* dots, float* scores,
                                             const int32_t count) {
        for (int32_t k = 0; k < count; ++k) {
            float ax, lx, additional, x1;
            format.readDataCorrections(vectors[k], internalVectorIds[k], ax, lx, additional, x1);
            scores[k] = epilogue.finish(ax, lx, additional, x1, static_cast<float>(dots[k]));
        }
    }

    // Prefetches `count` whole records (codes and corrections), line-major: the first cache line of every record, then
    // the second, and so on, so each record's first lines arrive first and the memory system works on many records at
    // once. Records need not start on a line boundary, so the line holding each record's last byte is prefetched too.
#if defined(KNN_SQ_SEARCH_X86)
    // One software prefetch: Locality 3 = prefetcht0 (into L1), else prefetcht1 (into L2). _mm_prefetch, not
    // __builtin_prefetch: GCC 13 at -O2/-O3 deletes the prefetch-only loops below when built on the generic builtin, but
    // not on _mm_prefetch, which GCC implements with __builtin_ia32_prefetch.
    template <int Locality>
    static inline void sqSearchPrefetch(const uint8_t* address) {
        _mm_prefetch(reinterpret_cast<const char*>(address), Locality == 3 ? _MM_HINT_T0 : _MM_HINT_T1);
    }

    template <int Locality>
    static inline void sqSearchPrefetchLines(const uint8_t* const* vectors, const int32_t count,
                                             const int32_t recordBytes) {
        for (int32_t offset = 0; offset < recordBytes; offset += 64) {
            for (int32_t k = 0; k < count; ++k) {
                sqSearchPrefetch<Locality>(vectors[k] + offset);
            }
        }
        for (int32_t k = 0; k < count; ++k) {
            sqSearchPrefetch<Locality>(vectors[k] + recordBytes - 1);
        }
    }
#endif

    // Records of one bulk-loop chunk prefetched into L1 at most; larger chunks go to L2, where they fit without evicting
    // each other (measured: 768-d 4-bit chunks of ~8 KB score fastest from L1, 1536-d chunks of ~16 KB from L2).
    constexpr int32_t kSqSearchPrefetchL1Bytes = 12 * 1024;

    // Records per chunk of the bulk loop.
    constexpr int32_t kSqSearchBulkChunk = 64;

#if defined(KNN_SQ_SEARCH_X86)
    // Prefetches `count` records into L1 if they fit in kSqSearchPrefetchL1Bytes, else L2.
    template <typename Format>
    static inline void sqSearchPrefetchChunk(const Format& format, const uint8_t* const* records, const int32_t count) {
        const int32_t recordBytes = format.recordBytes();
        if (static_cast<int64_t>(count) * recordBytes <= kSqSearchPrefetchL1Bytes) {
            sqSearchPrefetchLines<3>(records, count, recordBytes);
        } else {
            sqSearchPrefetchLines<2>(records, count, recordBytes);
        }
    }
#endif

    // Called once per chunk before scoring it, when Format::prefetchRecords. Prefetches the first chunk, then the next
    // chunk while this one is scored. Next-chunk addresses come from Format::prefetchAddress (nullptr skipped), which
    // keeps the pointers in `vectors` valid. x86 only.
    template <typename Format>
    static inline void sqSearchPrefetchRecords(const Format& format, uint8_t* const* vectors,
                                               const int32_t* internalVectorIds, const int32_t base, const int32_t count,
                                               const int32_t numVectors) {
#if defined(KNN_SQ_SEARCH_X86)
        if (!format.prefetchRecords()) {
            return;
        }
        if (base == 0) {
            sqSearchPrefetchChunk(format, vectors, count);
        }
        const int32_t next = base + count;
        if (next < numVectors) {
            const int32_t nextCount = std::min(kSqSearchBulkChunk, numVectors - next);
            const uint8_t* records[kSqSearchBulkChunk];
            int32_t found = 0;
            for (int32_t k = 0; k < nextCount; ++k) {
                const uint8_t* record = format.prefetchAddress(internalVectorIds[next + k]);
                if (record != nullptr) {
                    records[found++] = record;
                }
            }
            sqSearchPrefetchChunk(format, records, found);
        }
#else
        (void) format;
        (void) vectors;
        (void) internalVectorIds;
        (void) base;
        (void) count;
        (void) numVectors;
#endif
    }

    // KERNEL##Bulk: the bulk scoring loop of scoreLuceneSqMultiBit with KERNEL<N> called directly instead of through the
    // SqSearchKernel function pointers, so the kernel inlines into the loop: the compiler keeps the query and constants
    // in registers across batches and schedules the kernel together with the loop. The loop carries the kernel's target
    // attribute, which that inlining requires. BATCH (8 or 4) is the largest batch, matching the kernel's entry points.
    // Per chunk of up to kSqSearchBulkChunk records, the pointers come from one getVectorPointersInBulk call (which keeps
    // all of them valid together); the next chunk is prefetched while this one is scored (sqSearchPrefetchRecords).
#define KNN_SQ_SEARCH_BULK(TARGET, KERNEL, BATCH)                                                                       \
    template <typename Format, typename Epilogue>                                                                      \
    TARGET static void KERNEL##Bulk(const Format& format, const Epilogue& epilogue, const uint8_t* q, const int32_t n, \
                                    int32_t* internalVectorIds, float* scores, const int32_t numVectors) {             \
        uint8_t* vectors[kSqSearchBulkChunk];                                                                           \
        uint32_t dots[8];                                                                                               \
        for (int32_t base = 0; base < numVectors; base += kSqSearchBulkChunk) {                                         \
            const int32_t count = std::min(kSqSearchBulkChunk, numVectors - base);                                      \
            int32_t* ids = &internalVectorIds[base];                                                                    \
            float* out = &scores[base];                                                                                 \
            format.getVectorPointersInBulk(vectors, ids, count);                                                        \
            sqSearchPrefetchRecords(format, vectors, internalVectorIds, base, count, numVectors);                       \
            int32_t i = 0;                                                                                              \
            if constexpr (BATCH == 8) {                                                                                 \
                for (; i + 8 <= count; i += 8) {                                                                        \
                    KERNEL<8>(q, &vectors[i], n, dots);                                                                 \
                    sqSearchFinishRecords(format, epilogue, &vectors[i], &ids[i], dots, &out[i], 8);                    \
                }                                                                                                       \
            }                                                                                                           \
            for (; i + 4 <= count; i += 4) {                                                                            \
                KERNEL<4>(q, &vectors[i], n, dots);                                                                     \
                sqSearchFinishRecords(format, epilogue, &vectors[i], &ids[i], dots, &out[i], 4);                        \
            }                                                                                                           \
            for (; i < count; ++i) {                                                                                    \
                KERNEL<1>(q, &vectors[i], n, dots);                                                                     \
                sqSearchFinishRecords(format, epilogue, &vectors[i], &ids[i], dots, &out[i], 1);                        \
            }                                                                                                           \
        }                                                                                                               \
    }

#if defined(KNN_SQ_SEARCH_X86)
#define KNN_SQ_SEARCH_AVX2 __attribute__((target("avx2,popcnt")))
#define KNN_SQ_SEARCH_AVX512BW __attribute__((target("avx512f,avx512bw")))
#define KNN_SQ_SEARCH_AVX512POPCNT __attribute__((target("avx512f,avx512bw,avx512vpopcntdq")))
#define KNN_SQ_SEARCH_AVX512VNNI __attribute__((target("avx512f,avx512bw,avx512vnni")))

    // ---- AVX2: 32 bytes per step, scalar tail ----

    // Per-byte popcount of v by the nibble lookup table (vpshufb).
    KNN_SQ_SEARCH_AVX2 static inline __m256i sqSearchPopcnt8Avx2(const __m256i v) {
        const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                             0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
        const __m256i low = _mm256_set1_epi8(0x0F);
        return _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, low)),
                               _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), low)));
    }

    // popcount(q0&d) + 2 popcount(q1&d) + 4 popcount(q2&d) + 8 popcount(q3&d) per byte (<= 120), summed into 4 u64 lanes.
    KNN_SQ_SEARCH_AVX2 static inline __m256i sqSearchWeightedPopcntAvx2(const __m256i q0, const __m256i q1,
                                                                        const __m256i q2, const __m256i q3,
                                                                        const __m256i d) {
        __m256i w = sqSearchPopcnt8Avx2(_mm256_and_si256(q0, d));
        w = _mm256_add_epi8(w, _mm256_slli_epi16(sqSearchPopcnt8Avx2(_mm256_and_si256(q1, d)), 1));
        w = _mm256_add_epi8(w, _mm256_slli_epi16(sqSearchPopcnt8Avx2(_mm256_and_si256(q2, d)), 2));
        w = _mm256_add_epi8(w, _mm256_slli_epi16(sqSearchPopcnt8Avx2(_mm256_and_si256(q3, d)), 3));
        return _mm256_sad_epu8(w, _mm256_setzero_si256());
    }

    KNN_SQ_SEARCH_AVX2 static inline uint64_t sqSearchHsumEpi64Avx2(const __m256i v) {
        const __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        return static_cast<uint64_t>(_mm_cvtsi128_si64(s)) + static_cast<uint64_t>(_mm_extract_epi64(s, 1));
    }

    KNN_SQ_SEARCH_AVX2 static inline uint32_t sqSearchHsumEpi32Avx2(const __m256i v) {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return static_cast<uint32_t>(_mm_cvtsi128_si32(s));
    }

    // Scalar remainder of the 2-bit dot product over bytes [from, n).
    static inline uint64_t sqSearchDibitTail(const uint8_t* q, const uint8_t* d, const int32_t n, const int32_t from) {
        uint64_t acc = 0;
        for (int32_t i = from; i < n; ++i) {
            for (int32_t p = 0; p < 4; ++p) {
                const uint8_t qb = q[static_cast<int64_t>(p) * n + i];
                acc += static_cast<uint64_t>(__builtin_popcount(qb & d[i]) + 2 * __builtin_popcount(qb & d[n + i])) << p;
            }
        }
        return acc;
    }

    // Scalar remainder of the 4-bit dot product over bytes [from, n).
    static inline uint32_t sqSearchNibbleTail(const uint8_t* q, const uint8_t* d, const int32_t n, const int32_t from) {
        uint32_t sum = 0;
        for (int32_t i = from; i < n; ++i) {
            sum += static_cast<uint32_t>(q[i]) * static_cast<uint32_t>(d[i] >> 4)
                 + static_cast<uint32_t>(q[n + i]) * static_cast<uint32_t>(d[i] & 0x0F);
        }
        return sum;
    }

    template <int N>
    KNN_SQ_SEARCH_AVX2 static inline void sqSearchDibitAvx2(const uint8_t* q, const uint8_t* const* d, const int32_t n,
                                                            uint32_t* out) {
        __m256i acc0[N], acc1[N];
        for (int k = 0; k < N; ++k) {
            acc0[k] = _mm256_setzero_si256();
            acc1[k] = _mm256_setzero_si256();
        }
        int32_t i = 0;
        for (; i + 32 <= n; i += 32) {
            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + n + i));
            const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 2 * static_cast<int64_t>(n) + i));
            const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 3 * static_cast<int64_t>(n) + i));
            for (int k = 0; k < N; ++k) {
                const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[k] + i));
                const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[k] + n + i));
                acc0[k] = _mm256_add_epi64(acc0[k], sqSearchWeightedPopcntAvx2(q0, q1, q2, q3, p0));
                acc1[k] = _mm256_add_epi64(acc1[k], sqSearchWeightedPopcntAvx2(q0, q1, q2, q3, p1));
            }
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(sqSearchHsumEpi64Avx2(acc0[k]) + (sqSearchHsumEpi64Avx2(acc1[k]) << 1)
                                           + sqSearchDibitTail(q, d[k], n, i));
        }
    }

    template <int N>
    KNN_SQ_SEARCH_AVX2 static inline void sqSearchOneBitAvx2(const uint8_t* q, const uint8_t* const* d, const int32_t n,
                                                             uint32_t* out) {
        if (n < 32) {  // no 32-byte step: the word loop alone (dim 128 is 16 code bytes)
            for (int k = 0; k < N; ++k) {
                out[k] = static_cast<uint32_t>(sqSearchOneBitTail(q, d[k], n, 0));
            }
            return;
        }
        __m256i acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = _mm256_setzero_si256();
        }
        int32_t i = 0;
        for (; i + 32 <= n; i += 32) {
            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + n + i));
            const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 2 * static_cast<int64_t>(n) + i));
            const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 3 * static_cast<int64_t>(n) + i));
            for (int k = 0; k < N; ++k) {
                const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[k] + i));
                acc[k] = _mm256_add_epi64(acc[k], sqSearchWeightedPopcntAvx2(q0, q1, q2, q3, p));
            }
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(sqSearchHsumEpi64Avx2(acc[k]) + sqSearchOneBitTail(q, d[k], n, i));
        }
    }

    // hi * qHi + lo * qLo per byte pair into int16 (<= 2 * 225 each, <= 900 summed), then pairs of int16 into int32.
    KNN_SQ_SEARCH_AVX2 static inline __m256i sqSearchNibbleBlockAvx2(const __m256i qh, const __m256i ql, const __m256i p) {
        const __m256i low = _mm256_set1_epi8(0x0F);
        const __m256i lo = _mm256_and_si256(p, low);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), low);
        const __m256i pairs = _mm256_add_epi16(_mm256_maddubs_epi16(hi, qh), _mm256_maddubs_epi16(lo, ql));
        return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }

    template <int N>
    KNN_SQ_SEARCH_AVX2 static inline void sqSearchNibbleAvx2(const uint8_t* q, const uint8_t* const* d, const int32_t n,
                                                             uint32_t* out) {
        __m256i acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = _mm256_setzero_si256();
        }
        int32_t i = 0;
        for (; i + 32 <= n; i += 32) {
            const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
            const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + n + i));
            for (int k = 0; k < N; ++k) {
                acc[k] = _mm256_add_epi32(acc[k],
                    sqSearchNibbleBlockAvx2(qh, ql, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(d[k] + i))));
            }
        }
        for (int k = 0; k < N; ++k) {
            out[k] = sqSearchHsumEpi32Avx2(acc[k]) + sqSearchNibbleTail(q, d[k], n, i);
        }
    }

    // ---- AVX-512: 64 bytes per step, masked tail (masked-off bytes read as zero and never fault) ----

    static inline __mmask64 sqSearchTailMask(const int32_t remaining) {
        return remaining >= 64 ? ~0ULL : ((1ULL << remaining) - 1);
    }

    // 64 code bytes at `p`: a plain load for a full chunk, or for the final partial chunk (Tail) a masked load of the
    // bytes `m` selects, which never touches the bytes past them. The 4-bit AVX-512 kernels and the 2-bit VPOPCNTDQ
    // kernel run full chunks with plain loads and only their last chunk masked, so the hot loop computes no mask (as
    // the FP16 kernels since #3341). The 2-bit AVX-512BW kernel keeps the per-chunk mask: split the same way it
    // measured about 3% slower at 100-200 dimensions.
    template <bool Tail>
    KNN_SQ_SEARCH_AVX512BW static inline __m512i sqSearchLoad64(const __mmask64 m, const uint8_t* p) {
        if constexpr (Tail) {
            return _mm512_maskz_loadu_epi8(m, p);
        } else {
            (void) m;
            return _mm512_loadu_si512(p);
        }
    }

    KNN_SQ_SEARCH_AVX512BW static inline __m512i sqSearchPopcnt8Avx512(const __m512i v) {
        const __m512i lut = _mm512_set4_epi32(0x04030302, 0x03020201, 0x03020201, 0x02010100);
        const __m512i low = _mm512_set1_epi8(0x0F);
        return _mm512_add_epi8(_mm512_shuffle_epi8(lut, _mm512_and_si512(v, low)),
                               _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v, 4), low)));
    }

    KNN_SQ_SEARCH_AVX512BW static inline __m512i sqSearchWeightedPopcntAvx512Bw(const __m512i q0, const __m512i q1,
                                                                               const __m512i q2, const __m512i q3,
                                                                               const __m512i d) {
        __m512i w = sqSearchPopcnt8Avx512(_mm512_and_si512(q0, d));
        w = _mm512_add_epi8(w, _mm512_slli_epi16(sqSearchPopcnt8Avx512(_mm512_and_si512(q1, d)), 1));
        w = _mm512_add_epi8(w, _mm512_slli_epi16(sqSearchPopcnt8Avx512(_mm512_and_si512(q2, d)), 2));
        w = _mm512_add_epi8(w, _mm512_slli_epi16(sqSearchPopcnt8Avx512(_mm512_and_si512(q3, d)), 3));
        return _mm512_sad_epu8(w, _mm512_setzero_si512());
    }

    template <int N>
    KNN_SQ_SEARCH_AVX512BW static inline void sqSearchDibitAvx512Bw(const uint8_t* q, const uint8_t* const* d,
                                                                    const int32_t n, uint32_t* out) {
        __m512i acc0[N], acc1[N];
        for (int k = 0; k < N; ++k) {
            acc0[k] = _mm512_setzero_si512();
            acc1[k] = _mm512_setzero_si512();
        }
        for (int32_t i = 0; i < n; i += 64) {
            const __mmask64 m = sqSearchTailMask(n - i);
            const __m512i q0 = _mm512_maskz_loadu_epi8(m, q + i);
            const __m512i q1 = _mm512_maskz_loadu_epi8(m, q + n + i);
            const __m512i q2 = _mm512_maskz_loadu_epi8(m, q + 2 * static_cast<int64_t>(n) + i);
            const __m512i q3 = _mm512_maskz_loadu_epi8(m, q + 3 * static_cast<int64_t>(n) + i);
            for (int k = 0; k < N; ++k) {
                acc0[k] = _mm512_add_epi64(acc0[k],
                    sqSearchWeightedPopcntAvx512Bw(q0, q1, q2, q3, _mm512_maskz_loadu_epi8(m, d[k] + i)));
                acc1[k] = _mm512_add_epi64(acc1[k],
                    sqSearchWeightedPopcntAvx512Bw(q0, q1, q2, q3, _mm512_maskz_loadu_epi8(m, d[k] + n + i)));
            }
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(_mm512_reduce_add_epi64(acc0[k]) + (_mm512_reduce_add_epi64(acc1[k]) << 1));
        }
    }

    // One 64-byte step for N documents; Tail selects the masked loads of the final partial chunk.
    template <int N, bool Tail>
    KNN_SQ_SEARCH_AVX512BW static inline void sqSearchOneBitAvx512BwChunk(const uint8_t* q, const uint8_t* const* d,
                                                                          const int32_t n, const int32_t i,
                                                                          const __mmask64 m, __m512i (&acc)[N]) {
        const __m512i q0 = sqSearchLoad64<Tail>(m, q + i);
        const __m512i q1 = sqSearchLoad64<Tail>(m, q + n + i);
        const __m512i q2 = sqSearchLoad64<Tail>(m, q + 2 * static_cast<int64_t>(n) + i);
        const __m512i q3 = sqSearchLoad64<Tail>(m, q + 3 * static_cast<int64_t>(n) + i);
        for (int k = 0; k < N; ++k) {
            const __m512i p = sqSearchLoad64<Tail>(m, d[k] + i);
            acc[k] = _mm512_add_epi64(acc[k], sqSearchWeightedPopcntAvx512Bw(q0, q1, q2, q3, p));
        }
    }

    template <int N>
    KNN_SQ_SEARCH_AVX512BW static inline void sqSearchOneBitAvx512Bw(const uint8_t* q, const uint8_t* const* d,
                                                                     const int32_t n, uint32_t* out) {
        __m512i acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = _mm512_setzero_si512();
        }
        int32_t i = 0;
        for (; i + 64 <= n; i += 64) {
            sqSearchOneBitAvx512BwChunk<N, false>(q, d, n, i, 0, acc);
        }
        if (i < n) {
            sqSearchOneBitAvx512BwChunk<N, true>(q, d, n, i, sqSearchTailMask(n - i), acc);
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(_mm512_reduce_add_epi64(acc[k]));
        }
    }

    // vpopcntq per 64-bit lane: c(q0&d) + 2 c(q1&d) + 4 c(q2&d) + 8 c(q3&d) in u64 lanes.
    KNN_SQ_SEARCH_AVX512POPCNT static inline __m512i sqSearchWeightedPopcntAvx512(const __m512i q0, const __m512i q1,
                                                                                 const __m512i q2, const __m512i q3,
                                                                                 const __m512i d) {
        __m512i w = _mm512_popcnt_epi64(_mm512_and_si512(q0, d));
        w = _mm512_add_epi64(w, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(q1, d)), 1));
        w = _mm512_add_epi64(w, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(q2, d)), 2));
        return _mm512_add_epi64(w, _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(q3, d)), 3));
    }

    template <int N, bool Tail>
    KNN_SQ_SEARCH_AVX512POPCNT static inline void sqSearchDibitAvx512PopcntChunk(const uint8_t* q, const uint8_t* const* d,
                                                                                 const int32_t n, const int32_t i, const __mmask64 m,
                                                                                 __m512i (&acc0)[N], __m512i (&acc1)[N]) {
        const __m512i q0 = sqSearchLoad64<Tail>(m, q + i);
        const __m512i q1 = sqSearchLoad64<Tail>(m, q + n + i);
        const __m512i q2 = sqSearchLoad64<Tail>(m, q + 2 * static_cast<int64_t>(n) + i);
        const __m512i q3 = sqSearchLoad64<Tail>(m, q + 3 * static_cast<int64_t>(n) + i);
        for (int k = 0; k < N; ++k) {
            acc0[k] = _mm512_add_epi64(acc0[k],
                sqSearchWeightedPopcntAvx512(q0, q1, q2, q3, sqSearchLoad64<Tail>(m, d[k] + i)));
            acc1[k] = _mm512_add_epi64(acc1[k],
                sqSearchWeightedPopcntAvx512(q0, q1, q2, q3, sqSearchLoad64<Tail>(m, d[k] + n + i)));
        }
    }

    template <int N>
    KNN_SQ_SEARCH_AVX512POPCNT static inline void sqSearchDibitAvx512Popcnt(const uint8_t* q, const uint8_t* const* d,
                                                                            const int32_t n, uint32_t* out) {
        __m512i acc0[N], acc1[N];
        for (int k = 0; k < N; ++k) {
            acc0[k] = _mm512_setzero_si512();
            acc1[k] = _mm512_setzero_si512();
        }
        int32_t i = 0;
        for (; i + 64 <= n; i += 64) {
            sqSearchDibitAvx512PopcntChunk<N, false>(q, d, n, i, 0, acc0, acc1);
        }
        if (i < n) {
            sqSearchDibitAvx512PopcntChunk<N, true>(q, d, n, i, sqSearchTailMask(n - i), acc0, acc1);
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(_mm512_reduce_add_epi64(acc0[k]) + (_mm512_reduce_add_epi64(acc1[k]) << 1));
        }
    }

    template <int N, bool Tail>
    KNN_SQ_SEARCH_AVX512POPCNT static inline void sqSearchOneBitAvx512PopcntChunk(const uint8_t* q,
                                                                                  const uint8_t* const* d,
                                                                                  const int32_t n, const int32_t i,
                                                                                  const __mmask64 m, __m512i (&acc)[N]) {
        const __m512i q0 = sqSearchLoad64<Tail>(m, q + i);
        const __m512i q1 = sqSearchLoad64<Tail>(m, q + n + i);
        const __m512i q2 = sqSearchLoad64<Tail>(m, q + 2 * static_cast<int64_t>(n) + i);
        const __m512i q3 = sqSearchLoad64<Tail>(m, q + 3 * static_cast<int64_t>(n) + i);
        for (int k = 0; k < N; ++k) {
            const __m512i p = sqSearchLoad64<Tail>(m, d[k] + i);
            acc[k] = _mm512_add_epi64(acc[k], sqSearchWeightedPopcntAvx512(q0, q1, q2, q3, p));
        }
    }

    template <int N>
    KNN_SQ_SEARCH_AVX512POPCNT static inline void sqSearchOneBitAvx512Popcnt(const uint8_t* q, const uint8_t* const* d,
                                                                             const int32_t n, uint32_t* out) {
        __m512i acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = _mm512_setzero_si512();
        }
        int32_t i = 0;
        for (; i + 64 <= n; i += 64) {
            sqSearchOneBitAvx512PopcntChunk<N, false>(q, d, n, i, 0, acc);
        }
        if (i < n) {
            sqSearchOneBitAvx512PopcntChunk<N, true>(q, d, n, i, sqSearchTailMask(n - i), acc);
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(_mm512_reduce_add_epi64(acc[k]));
        }
    }

    KNN_SQ_SEARCH_AVX512BW static inline __m512i sqSearchNibbleBlockAvx512Bw(const __m512i qh, const __m512i ql,
                                                                            const __m512i p) {
        const __m512i low = _mm512_set1_epi8(0x0F);
        const __m512i lo = _mm512_and_si512(p, low);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), low);
        const __m512i pairs = _mm512_add_epi16(_mm512_maddubs_epi16(hi, qh), _mm512_maddubs_epi16(lo, ql));
        return _mm512_madd_epi16(pairs, _mm512_set1_epi16(1));
    }

    template <int N, bool Tail>
    KNN_SQ_SEARCH_AVX512BW static inline void sqSearchNibbleAvx512BwChunk(const uint8_t* q, const uint8_t* const* d,
                                                                          const int32_t n, const int32_t i,
                                                                          const __mmask64 m, __m512i (&acc)[N]) {
        const __m512i qh = sqSearchLoad64<Tail>(m, q + i);
        const __m512i ql = sqSearchLoad64<Tail>(m, q + n + i);
        for (int k = 0; k < N; ++k) {
            const __m512i p = sqSearchLoad64<Tail>(m, d[k] + i);
            acc[k] = _mm512_add_epi32(acc[k], sqSearchNibbleBlockAvx512Bw(qh, ql, p));
        }
    }

    template <int N>
    KNN_SQ_SEARCH_AVX512BW static inline void sqSearchNibbleAvx512Bw(const uint8_t* q, const uint8_t* const* d,
                                                                     const int32_t n, uint32_t* out) {
        __m512i acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = _mm512_setzero_si512();
        }
        int32_t i = 0;
        for (; i + 64 <= n; i += 64) {
            sqSearchNibbleAvx512BwChunk<N, false>(q, d, n, i, 0, acc);
        }
        if (i < n) {
            sqSearchNibbleAvx512BwChunk<N, true>(q, d, n, i, sqSearchTailMask(n - i), acc);
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(_mm512_reduce_add_epi32(acc[k]));
        }
    }

    // vpdpbusd: u8 (document nibble) x s8 (query code, 0..15) summed in groups of four into int32 lanes.
    template <int N, bool Tail>
    KNN_SQ_SEARCH_AVX512VNNI static inline void sqSearchNibbleAvx512VnniChunk(const uint8_t* q, const uint8_t* const* d,
                                                                              const int32_t n, const int32_t i,
                                                                              const __mmask64 m, __m512i (&acc)[N]) {
        const __m512i low = _mm512_set1_epi8(0x0F);
        const __m512i qh = sqSearchLoad64<Tail>(m, q + i);
        const __m512i ql = sqSearchLoad64<Tail>(m, q + n + i);
        for (int k = 0; k < N; ++k) {
            const __m512i p = sqSearchLoad64<Tail>(m, d[k] + i);
            acc[k] = _mm512_dpbusd_epi32(acc[k], _mm512_and_si512(_mm512_srli_epi16(p, 4), low), qh);
            acc[k] = _mm512_dpbusd_epi32(acc[k], _mm512_and_si512(p, low), ql);
        }
    }

    template <int N>
    KNN_SQ_SEARCH_AVX512VNNI static inline void sqSearchNibbleAvx512Vnni(const uint8_t* q, const uint8_t* const* d,
                                                                         const int32_t n, uint32_t* out) {
        __m512i acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = _mm512_setzero_si512();
        }
        int32_t i = 0;
        for (; i + 64 <= n; i += 64) {
            sqSearchNibbleAvx512VnniChunk<N, false>(q, d, n, i, 0, acc);
        }
        if (i < n) {
            sqSearchNibbleAvx512VnniChunk<N, true>(q, d, n, i, sqSearchTailMask(n - i), acc);
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(_mm512_reduce_add_epi32(acc[k]));
        }
    }

    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX2, sqSearchDibitAvx2)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX2, sqSearchNibbleAvx2)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX512BW, sqSearchDibitAvx512Bw)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX512BW, sqSearchNibbleAvx512Bw)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX512POPCNT, sqSearchDibitAvx512Popcnt)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX512VNNI, sqSearchNibbleAvx512Vnni)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX2, sqSearchOneBitAvx2)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX512BW, sqSearchOneBitAvx512Bw)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_AVX512POPCNT, sqSearchOneBitAvx512Popcnt)
    KNN_SQ_SEARCH_AVX512POPCNT static void sqSearchOneBitAvx512PopcntEight(const uint8_t* q, const uint8_t* const* d,
                                                                           const int32_t n, uint32_t* out) {
        sqSearchOneBitAvx512Popcnt<8>(q, d, n, out);
    }

    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX2, sqSearchDibitAvx2, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX2, sqSearchNibbleAvx2, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX512BW, sqSearchDibitAvx512Bw, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX512BW, sqSearchNibbleAvx512Bw, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX512POPCNT, sqSearchDibitAvx512Popcnt, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX512VNNI, sqSearchNibbleAvx512Vnni, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX2, sqSearchOneBitAvx2, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX512BW, sqSearchOneBitAvx512Bw, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_AVX512POPCNT, sqSearchOneBitAvx512Popcnt, 8)

#undef KNN_SQ_SEARCH_AVX2
#undef KNN_SQ_SEARCH_AVX512BW
#undef KNN_SQ_SEARCH_AVX512POPCNT
#undef KNN_SQ_SEARCH_AVX512VNNI
#endif  // KNN_SQ_SEARCH_X86



#if defined(KNN_SQ_SEARCH_ARM)
    // ---- NEON (baseline on aarch64): 16 bytes per step, scalar tail ----

    static inline uint8x16_t sqSearchWeightedVcnt(const uint8x16_t q0, const uint8x16_t q1, const uint8x16_t q2,
                                                  const uint8x16_t q3, const uint8x16_t d) {
        uint8x16_t w = vcntq_u8(vandq_u8(q0, d));
        w = vaddq_u8(w, vshlq_n_u8(vcntq_u8(vandq_u8(q1, d)), 1));
        w = vaddq_u8(w, vshlq_n_u8(vcntq_u8(vandq_u8(q2, d)), 2));
        return vaddq_u8(w, vshlq_n_u8(vcntq_u8(vandq_u8(q3, d)), 3));  // <= 120 per byte
    }

    static inline uint64_t sqSearchDibitTailArm(const uint8_t* q, const uint8_t* d, const int32_t n, const int32_t from) {
        uint64_t acc = 0;
        for (int32_t i = from; i < n; ++i) {
            for (int32_t p = 0; p < 4; ++p) {
                const uint8_t qb = q[static_cast<int64_t>(p) * n + i];
                acc += static_cast<uint64_t>(__builtin_popcount(qb & d[i]) + 2 * __builtin_popcount(qb & d[n + i])) << p;
            }
        }
        return acc;
    }

    static inline uint32_t sqSearchNibbleTailArm(const uint8_t* q, const uint8_t* d, const int32_t n, const int32_t from) {
        uint32_t sum = 0;
        for (int32_t i = from; i < n; ++i) {
            sum += static_cast<uint32_t>(q[i]) * static_cast<uint32_t>(d[i] >> 4)
                 + static_cast<uint32_t>(q[n + i]) * static_cast<uint32_t>(d[i] & 0x0F);
        }
        return sum;
    }

    template <int N>
    static inline void sqSearchDibitNeon(const uint8_t* q, const uint8_t* const* d, const int32_t n, uint32_t* out) {
        uint32x4_t acc0[N], acc1[N];
        for (int k = 0; k < N; ++k) {
            acc0[k] = vdupq_n_u32(0);
            acc1[k] = vdupq_n_u32(0);
        }
        int32_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const uint8x16_t q0 = vld1q_u8(q + i);
            const uint8x16_t q1 = vld1q_u8(q + n + i);
            const uint8x16_t q2 = vld1q_u8(q + 2 * static_cast<int64_t>(n) + i);
            const uint8x16_t q3 = vld1q_u8(q + 3 * static_cast<int64_t>(n) + i);
            for (int k = 0; k < N; ++k) {
                acc0[k] = vpadalq_u16(acc0[k], vpaddlq_u8(sqSearchWeightedVcnt(q0, q1, q2, q3, vld1q_u8(d[k] + i))));
                acc1[k] = vpadalq_u16(acc1[k], vpaddlq_u8(sqSearchWeightedVcnt(q0, q1, q2, q3, vld1q_u8(d[k] + n + i))));
            }
        }
        for (int k = 0; k < N; ++k) {
            out[k] = static_cast<uint32_t>(static_cast<uint64_t>(vaddvq_u32(acc0[k]))
                                           + (static_cast<uint64_t>(vaddvq_u32(acc1[k])) << 1)
                                           + sqSearchDibitTailArm(q, d[k], n, i));
        }
    }

    // umull of the 8-byte halves into u16 (<= 225), pairwise-accumulated into u32 lanes.
    template <int N>
    static inline void sqSearchNibbleNeon(const uint8_t* q, const uint8_t* const* d, const int32_t n, uint32_t* out) {
        const uint8x16_t low = vdupq_n_u8(0x0F);
        uint32x4_t acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = vdupq_n_u32(0);
        }
        int32_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const uint8x16_t qh = vld1q_u8(q + i);
            const uint8x16_t ql = vld1q_u8(q + n + i);
            for (int k = 0; k < N; ++k) {
                const uint8x16_t p = vld1q_u8(d[k] + i);
                const uint8x16_t hi = vshrq_n_u8(p, 4);
                const uint8x16_t lo = vandq_u8(p, low);
                uint16x8_t s = vmull_u8(vget_low_u8(hi), vget_low_u8(qh));
                s = vmlal_u8(s, vget_low_u8(lo), vget_low_u8(ql));        // <= 450 per lane
                uint16x8_t t = vmull_u8(vget_high_u8(hi), vget_high_u8(qh));
                t = vmlal_u8(t, vget_high_u8(lo), vget_high_u8(ql));
                acc[k] = vpadalq_u16(vpadalq_u16(acc[k], s), t);
            }
        }
        for (int k = 0; k < N; ++k) {
            out[k] = vaddvq_u32(acc[k]) + sqSearchNibbleTailArm(q, d[k], n, i);
        }
    }

#if defined(__linux__)
#if defined(__ARM_FEATURE_DOTPROD)
// The TU already has dotprod. A narrower arch attribute would stop GCC inlining FORCE_INLINE format methods into the
// bulk loop ("target specific option mismatch").
#define KNN_SQ_SEARCH_DOTPROD
#else
#define KNN_SQ_SEARCH_DOTPROD __attribute__((target("arch=armv8.2-a+dotprod")))
#endif

    // udot: four u8 x u8 products summed into each u32 lane.
    template <int N>
    KNN_SQ_SEARCH_DOTPROD static inline void sqSearchNibbleNeonDot(const uint8_t* q, const uint8_t* const* d,
                                                                   const int32_t n, uint32_t* out) {
        const uint8x16_t low = vdupq_n_u8(0x0F);
        uint32x4_t acc[N];
        for (int k = 0; k < N; ++k) {
            acc[k] = vdupq_n_u32(0);
        }
        int32_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const uint8x16_t qh = vld1q_u8(q + i);
            const uint8x16_t ql = vld1q_u8(q + n + i);
            for (int k = 0; k < N; ++k) {
                const uint8x16_t p = vld1q_u8(d[k] + i);
                acc[k] = vdotq_u32(acc[k], vshrq_n_u8(p, 4), qh);
                acc[k] = vdotq_u32(acc[k], vandq_u8(p, low), ql);
            }
        }
        for (int k = 0; k < N; ++k) {
            out[k] = vaddvq_u32(acc[k]) + sqSearchNibbleTailArm(q, d[k], n, i);
        }
    }
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_DOTPROD, sqSearchNibbleNeonDot)
    KNN_SQ_SEARCH_DOTPROD static void sqSearchNibbleNeonDotEight(const uint8_t* q, const uint8_t* const* d, const int32_t n,
                                                                 uint32_t* out) {
        sqSearchNibbleNeonDot<8>(q, d, n, out);
    }
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_DOTPROD, sqSearchNibbleNeonDot, 8)
#undef KNN_SQ_SEARCH_DOTPROD
#endif  // __linux__
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_NO_TARGET, sqSearchDibitNeon)
    KNN_SQ_SEARCH_ENTRY_POINTS(KNN_SQ_SEARCH_NO_TARGET, sqSearchNibbleNeon)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_NO_TARGET, sqSearchDibitNeon, 4)
    KNN_SQ_SEARCH_BULK(KNN_SQ_SEARCH_NO_TARGET, sqSearchNibbleNeon, 4)
#endif  // KNN_SQ_SEARCH_ARM
#undef KNN_SQ_SEARCH_ENTRY_POINTS
#undef KNN_SQ_SEARCH_BULK
#undef KNN_SQ_SEARCH_NO_TARGET

    // ---- Runtime selection ----

    struct SqSearchCpuFeatures {
        bool avx2 = false;
        bool avx512bw = false;
        bool avx512vpopcntdq = false;
        bool avx512vnni = false;
        bool neonDotProd = false;
    };

    static inline const SqSearchCpuFeatures& sqSearchCpuFeatures() {
        static const SqSearchCpuFeatures features = [] {
            SqSearchCpuFeatures f;
#if defined(KNN_SQ_SEARCH_X86)
            __builtin_cpu_init();
            // libgcc also checks via XGETBV that the OS saves the YMM / ZMM / opmask state for these.
            f.avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt");
            f.avx512bw = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
            f.avx512vpopcntdq = f.avx512bw && __builtin_cpu_supports("avx512vpopcntdq");
            f.avx512vnni = f.avx512bw && __builtin_cpu_supports("avx512vnni");
#elif defined(KNN_SQ_SEARCH_ARM) && defined(__linux__)
            f.neonDotProd = (getauxval(AT_HWCAP) & KNN_SQ_HWCAP_ASIMDDP) != 0;
#endif
            return f;
        }();
        return features;
    }

    // Selects the implementation and fills the function pointers for resolveSqSearchKernel, which also records `bits`.
    static inline bool selectSqSearchKernel(const int32_t bits, SqSearchImpl requested, SqSearchKernel& out) {
        if (bits != 1 && bits != 2 && bits != 4) {
            return false;
        }
        const SqSearchCpuFeatures& cpu = sqSearchCpuFeatures();
        (void) cpu;
        if (requested == SqSearchImpl::Auto) {
#if defined(KNN_SQ_SEARCH_X86)
            if (bits != 4) {
                requested = cpu.avx512vpopcntdq ? SqSearchImpl::X86Avx512Popcnt
                          : cpu.avx512bw        ? SqSearchImpl::X86Avx512Bw
                          : cpu.avx2            ? SqSearchImpl::X86Avx2
                                                : SqSearchImpl::Scalar;
            } else {
                requested = cpu.avx512vnni ? SqSearchImpl::X86Avx512Vnni
                          : cpu.avx512bw   ? SqSearchImpl::X86Avx512Bw
                          : cpu.avx2       ? SqSearchImpl::X86Avx2
                                           : SqSearchImpl::Scalar;
            }
#elif defined(KNN_SQ_SEARCH_ARM)
            // 1-bit: the aarch64 scorer keeps its own NEON kernel (arm_neon_simd_similarity_function.cpp).
            requested = bits == 1                         ? SqSearchImpl::Scalar
                      : (bits == 4 && cpu.neonDotProd) ? SqSearchImpl::NeonDotProd
                                                       : SqSearchImpl::Neon;
#else
            requested = SqSearchImpl::Scalar;
#endif
        }
        if (requested == SqSearchImpl::Scalar) {
            out = bits == 1 ? SqSearchKernel{requested, &sqSearchOneBitScalar, &sqSearchOneBit4Scalar}
                : bits == 2 ? SqSearchKernel{requested, &sqSearchDibitScalar, &sqSearchDibit4Scalar}
                            : SqSearchKernel{requested, &sqSearchNibbleScalar, &sqSearchNibble4Scalar};
            return true;
        }
#if defined(KNN_SQ_SEARCH_X86)
        if (requested == SqSearchImpl::X86Avx2 && cpu.avx2) {
            out = bits == 1 ? SqSearchKernel{requested, &sqSearchOneBitAvx2One, &sqSearchOneBitAvx2Four}
                : bits == 2 ? SqSearchKernel{requested, &sqSearchDibitAvx2One, &sqSearchDibitAvx2Four}
                            : SqSearchKernel{requested, &sqSearchNibbleAvx2One, &sqSearchNibbleAvx2Four};
            return true;
        }
        if (requested == SqSearchImpl::X86Avx512Bw && cpu.avx512bw) {
            out = bits == 1 ? SqSearchKernel{requested, &sqSearchOneBitAvx512BwOne, &sqSearchOneBitAvx512BwFour}
                : bits == 2 ? SqSearchKernel{requested, &sqSearchDibitAvx512BwOne, &sqSearchDibitAvx512BwFour}
                            : SqSearchKernel{requested, &sqSearchNibbleAvx512BwOne, &sqSearchNibbleAvx512BwFour};
            return true;
        }
        if (requested == SqSearchImpl::X86Avx512Popcnt && bits != 4 && cpu.avx512vpopcntdq) {
            out = bits == 1 ? SqSearchKernel{requested, &sqSearchOneBitAvx512PopcntOne, &sqSearchOneBitAvx512PopcntFour,
                                             &sqSearchOneBitAvx512PopcntEight}
                            : SqSearchKernel{requested, &sqSearchDibitAvx512PopcntOne, &sqSearchDibitAvx512PopcntFour};
            return true;
        }
        if (requested == SqSearchImpl::X86Avx512Vnni && bits == 4 && cpu.avx512vnni) {
            out = {requested, &sqSearchNibbleAvx512VnniOne, &sqSearchNibbleAvx512VnniFour};
            return true;
        }
#endif
#if defined(KNN_SQ_SEARCH_ARM)
        if (requested == SqSearchImpl::Neon && bits != 1) {
            out = bits == 2 ? SqSearchKernel{requested, &sqSearchDibitNeonOne, &sqSearchDibitNeonFour}
                            : SqSearchKernel{requested, &sqSearchNibbleNeonOne, &sqSearchNibbleNeonFour};
            return true;
        }
#if defined(__linux__)
        if (requested == SqSearchImpl::NeonDotProd && bits == 4 && cpu.neonDotProd) {
            out = {requested, &sqSearchNibbleNeonDotOne, &sqSearchNibbleNeonDotFour, &sqSearchNibbleNeonDotEight};
            return true;
        }
#endif
#endif
        return false;
    }

    // Resolves the kernel for document code width `bits` (1, 2 or 4). `Auto` picks the fastest implementation the CPU
    // supports and always succeeds. Any other request returns false, leaving `out` untouched, when that implementation does
    // not exist for this width / architecture or the CPU lacks the instructions (used by tests to run every kernel).
    static inline bool resolveSqSearchKernel(const int32_t bits, const SqSearchImpl requested, SqSearchKernel& out) {
        SqSearchKernel kernel;
        if (!selectSqSearchKernel(bits, requested, kernel)) {
            return false;
        }
        kernel.bits = bits;
        out = kernel;
        return true;
    }

    // The auto-selected kernel for `bits` (1, 2 or 4), resolved once per process.
    static inline const SqSearchKernel& sqSearchKernel(const int32_t bits) {
        static const SqSearchKernel one = [] {
            SqSearchKernel k; resolveSqSearchKernel(1, SqSearchImpl::Auto, k); return k;
        }();
        static const SqSearchKernel two = [] { SqSearchKernel k; resolveSqSearchKernel(2, SqSearchImpl::Auto, k); return k; }();
        static const SqSearchKernel four = [] { SqSearchKernel k; resolveSqSearchKernel(4, SqSearchImpl::Auto, k); return k; }();
        return bits == 1 ? one : bits == 2 ? two : four;
    }

    // Scores `internalVectorIds[0..numVectors)` of a sq_format.h format with `kernel`: eight records per kernel call when the
    // kernel has an eight-record entry point, then four, then one at a time. `dotBytes` is the code length for 1-bit
    // codes, the stripe length for 2-bit codes and the packed length for 4-bit codes; the format
    // locates the records and their corrections, and `epilogue` turns a dot product and those corrections into a score.
    // SIMD kernels run through their KERNEL##Bulk loop, chosen once per call, with the kernel inlined; the scalar kernel
    // (and a kernel not produced by resolveSqSearchKernel) runs through the function pointers below.
    template <typename Format, typename Epilogue>
    static inline void scoreLuceneSqMultiBit(const Format& format, const Epilogue& epilogue, const SqSearchKernel& kernel,
                                             const uint8_t* queryPtr, const int32_t dotBytes, int32_t* internalVectorIds,
                                             float* scores, const int32_t numVectors) {
#if defined(KNN_SQ_SEARCH_X86)
        if (kernel.bits == 1) {
            switch (kernel.impl) {
                case SqSearchImpl::X86Avx2:
                    return sqSearchOneBitAvx2Bulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
                case SqSearchImpl::X86Avx512Bw:
                    return sqSearchOneBitAvx512BwBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
                case SqSearchImpl::X86Avx512Popcnt:
                    return sqSearchOneBitAvx512PopcntBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
                default:
                    break;
            }
        }
#endif
        const bool dibit = kernel.bits == 2;
        (void) dibit;  // unused where no SIMD kernel is compiled in
        if (kernel.bits == 2 || kernel.bits == 4) {
            switch (kernel.impl) {
#if defined(KNN_SQ_SEARCH_X86)
                case SqSearchImpl::X86Avx2:
                    return dibit ? sqSearchDibitAvx2Bulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors)
                                 : sqSearchNibbleAvx2Bulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
                case SqSearchImpl::X86Avx512Bw:
                    return dibit ? sqSearchDibitAvx512BwBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors)
                                 : sqSearchNibbleAvx512BwBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
                case SqSearchImpl::X86Avx512Popcnt:
                    return sqSearchDibitAvx512PopcntBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
                case SqSearchImpl::X86Avx512Vnni:
                    return sqSearchNibbleAvx512VnniBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
#endif
#if defined(KNN_SQ_SEARCH_ARM)
                case SqSearchImpl::Neon:
                    return dibit ? sqSearchDibitNeonBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors)
                                 : sqSearchNibbleNeonBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
#if defined(__linux__)
                case SqSearchImpl::NeonDotProd:
                    return sqSearchNibbleNeonDotBulk(format, epilogue, queryPtr, dotBytes, internalVectorIds, scores, numVectors);
#endif
#endif
                default:
                    break;
            }
        }
        int32_t i = 0;
        uint8_t* vectors[8];
        uint32_t dots[8];
        if (kernel.dp8 != nullptr) {
            for (; i + 8 <= numVectors; i += 8) {
                format.getVectorPointersInBulk(vectors, &internalVectorIds[i], 8);
                kernel.dp8(queryPtr, vectors, dotBytes, dots);
                for (int32_t k = 0; k < 8; ++k) {
                    float ax, lx, additional, x1;
                    format.readDataCorrections(vectors[k], internalVectorIds[i + k], ax, lx, additional, x1);
                    scores[i + k] = epilogue.finish(ax, lx, additional, x1, static_cast<float>(dots[k]));
                }
            }
        }
        for (; i + 4 <= numVectors; i += 4) {
            format.getVectorPointersInBulk(vectors, &internalVectorIds[i], 4);
            kernel.dp4(queryPtr, vectors[0], vectors[1], vectors[2], vectors[3], dotBytes, dots);
            for (int32_t k = 0; k < 4; ++k) {
                float ax, lx, additional, x1;
                format.readDataCorrections(vectors[k], internalVectorIds[i + k], ax, lx, additional, x1);
                scores[i + k] = epilogue.finish(ax, lx, additional, x1, static_cast<float>(dots[k]));
            }
        }
        for (; i < numVectors; ++i) {
            const uint8_t* vector = format.getVectorPointer(internalVectorIds[i]);
            const uint32_t dot = kernel.dp(queryPtr, vector, dotBytes);
            float ax, lx, additional, x1;
            format.readDataCorrections(vector, internalVectorIds[i], ax, lx, additional, x1);
            scores[i] = epilogue.finish(ax, lx, additional, x1, static_cast<float>(dot));
        }
    }
}

#endif  // OPENSEARCH_KNN_SIMD_SQ_SEARCH_MULTIBIT_KERNELS_H
