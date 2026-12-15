/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The OpenSearch Contributors require contributions made to
 * this file be licensed under the Apache-2.0 license or a
 * compatible open source license.
 *
 * Modifications Copyright OpenSearch Contributors. See
 * GitHub history for details.
 */

// Shared AVX512 similarity-function implementations for the plain AVX512 and
// AVX512-SPR builds. Everything here is identical between the two targets:
// the FP16 kernels, the conversion-based BF16 L2 kernel, and the SQ (ADC) kernels.
// The ONLY piece that differs is AVX512BF16MaxIP (native _mm512_dpbf16_ps on SPR
// vs. FP32-conversion + FMA on plain AVX512), so each target defines that struct
// itself and then includes avx512_common_registration.cpp for the shared
// global instances and selectSimilarityFunction().

#ifndef KNN_AVX512_COMMON_SIMD_SIMILARITY_FUNCTION_CPP
#define KNN_AVX512_COMMON_SIMD_SIMILARITY_FUNCTION_CPP

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <stdint.h>
#include <cmath>

#include "simd_similarity_function_common.cpp"
#include "faiss_score_to_lucene_transform.cpp"
#include "simd/similarity_function/sq_format.h"
#include "simd/similarity_function/sq_search_multibit_kernels.h"
#include "simd/similarity_function/fp16_format.h"
#include "simd/similarity_function/bf16_format.h"

using knn_jni::simd::similarity_function::LuceneSqFormat;
using knn_jni::simd::similarity_function::scoreLuceneSqMultiBit;
using knn_jni::simd::similarity_function::sqSearchKernel;
using knn_jni::simd::similarity_function::LuceneFp16Format;
using knn_jni::simd::similarity_function::is_fp16_format;
using knn_jni::simd::similarity_function::LuceneBf16Format;
using knn_jni::simd::similarity_function::is_bf16_format;

// BF16 -> FP32: zero-extend 16 -> 32 bits then shift left by 16
static inline __m512 cvtbf16_ps(__m256i bf16x16) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16x16), 16));
}

//
// FP16
//

template <BulkScoreTransform BulkScoreTransformFunc, ScoreTransform ScoreTransformFunc>
struct AVX512SPRFP16MaxIP final : BaseSimilarityFunction<BulkScoreTransformFunc, ScoreTransformFunc> {
    // Inner product of one FP16 vector against the FP32 query, tail handled with an inline mask.
    static FORCE_INLINE float dotOne(const float* q, const uint8_t* vec, const int32_t dim) {
        __m512 s = _mm512_setzero_ps();
        int32_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            s = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),
                _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vec + 2 * i))), s);
        }
        if (i < dim) {
            const __mmask16 m = (__mmask16)((1U << (dim - i)) - 1);
            s = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, q + i),
                _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(m, vec + 2 * i)), s);
        }
        return _mm512_reduce_add_ps(s);
    }

    // Scores `n` already-prefetched vectors, 8 at a time to keep register pressure low; the remainder goes to dotOne().
    static FORCE_INLINE void scoreBatch(const float* queryPtr, const int32_t dim,
                                        uint8_t* const* ptrs, float* out, const int32_t n) {
        int32_t p = 0;
        for (; p + 8 <= n; p += 8) {
            __m512 sum[8];
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                sum[v] = _mm512_setzero_ps();
            }
            const uint8_t* vp[8];
            for (int v = 0; v < 8; ++v) {
                vp[v] = ptrs[p + v];
            }
            int32_t i = 0;
            for (; i + 16 <= dim; i += 16) {
                const __m512 q0 = _mm512_loadu_ps(queryPtr + i);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    sum[v] = _mm512_fmadd_ps(q0, _mm512_cvtph_ps(
                        _mm256_loadu_si256((const __m256i*)(vp[v] + 2 * i))), sum[v]);
                }
            }
            if (i < dim) {
                const __mmask16 m = (__mmask16)((1U << (dim - i)) - 1);
                const __m512 q0 = _mm512_maskz_loadu_ps(m, queryPtr + i);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    sum[v] = _mm512_fmadd_ps(q0, _mm512_cvtph_ps(
                        _mm256_maskz_loadu_epi16(m, vp[v] + 2 * i)), sum[v]);
                }
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                out[p + v] = _mm512_reduce_add_ps(sum[v]);
            }
        }
        for (; p < n; ++p) {
            out[p] = dotOne(queryPtr, ptrs[p], dim);
        }
    }

    // Scores `internalVectorIds[0..numVectors)` into `scores`. Format (fp16_format.h) locates each vector's FP16
    // values; Epilogue turns the raw inner products into scores in place. Both are compile-time parameters.
    // Vectors are processed in chunks of up to kMaxChunk: the chunk's pointers are gathered in bulk and its full
    // payload is prefetched into L1 up front, separating memory traffic from the FMA loop.
    template <typename Format, typename Epilogue>
    static FORCE_INLINE void scoreInBulk(const Format& format,
                                         const Epilogue& epilogue,
                                         const float* queryPtr,
                                         const int32_t dim,
                                         int32_t* internalVectorIds,
                                         float* scores,
                                         const int32_t numVectors) {
        static_assert(is_fp16_format<Format>::value, "Format must be one of the fp16_format.h formats");

        const int32_t dataBytes = dim * 2;
        constexpr int32_t kMaxChunk = 64;
        int32_t base = 0;
        while (base < numVectors) {
            const int32_t chunk = std::min(numVectors - base, kMaxChunk);
            uint8_t* ptrs[kMaxChunk];
            format.getVectorPointersInBulk(ptrs, &internalVectorIds[base], chunk);
            for (int32_t off = 0; off < dataBytes; off += 64) {
                for (int32_t v = 0; v < chunk; ++v) {
                    _mm_prefetch((const char*) ptrs[v] + off, _MM_HINT_T0);
                }
            }
            scoreBatch(queryPtr, dim, ptrs, scores + base, chunk);
            base += chunk;
        }

        // Now, convert score values to Max-IP score scheme that Lucene uses.
        epilogue.finishInBulk(scores, numVectors);
    }

    void calculateSimilarityInBulk(SimdVectorSearchContext* srchContext,
                                   int32_t* internalVectorIds,
                                   float* scores,
                                   const int32_t numVectors) {
        const auto* queryPtr = (const float*) srchContext->queryVectorSimdAligned;
        const int32_t dim = srchContext->dimension;

        // Lucene's flat FP16 records; the transform is the one this function was instantiated with.
        const LuceneFp16Format format(srchContext);
        const LuceneFp16Format::Epilogue<BulkScoreTransformFunc> epilogue{};

        scoreInBulk(format, epilogue, queryPtr, dim, internalVectorIds, scores, numVectors);
    }
};

template <BulkScoreTransform BulkScoreTransformFunc, ScoreTransform ScoreTransformFunc>
struct AVX512SPRFP16L2 final : BaseSimilarityFunction<BulkScoreTransformFunc, ScoreTransformFunc> {
    // Squared L2 distance of one FP16 vector to the FP32 query, tail handled with an inline mask.
    static FORCE_INLINE float l2One(const float* q, const uint8_t* vec, const int32_t dim) {
        __m512 s = _mm512_setzero_ps();
        int32_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(q + i),
                _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vec + 2 * i))));
            s = _mm512_fmadd_ps(diff, diff, s);
        }
        if (i < dim) {
            const __mmask16 m = (__mmask16)((1U << (dim - i)) - 1);
            const __m512 diff = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, q + i),
                _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(m, vec + 2 * i)));
            s = _mm512_fmadd_ps(diff, diff, s);
        }
        return _mm512_reduce_add_ps(s);
    }

    // Scores `n` already-prefetched vectors, 8 at a time to keep register pressure low; the remainder goes to l2One().
    static FORCE_INLINE void scoreBatch(const float* queryPtr, const int32_t dim,
                                        uint8_t* const* ptrs, float* out, const int32_t n) {
        int32_t p = 0;
        for (; p + 8 <= n; p += 8) {
            __m512 sum[8];
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                sum[v] = _mm512_setzero_ps();
            }
            const uint8_t* vp[8];
            for (int v = 0; v < 8; ++v) {
                vp[v] = ptrs[p + v];
            }
            int32_t i = 0;
            for (; i + 16 <= dim; i += 16) {
                const __m512 q0 = _mm512_loadu_ps(queryPtr + i);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const __m512 diff = _mm512_sub_ps(q0, _mm512_cvtph_ps(
                        _mm256_loadu_si256((const __m256i*)(vp[v] + 2 * i))));
                    sum[v] = _mm512_fmadd_ps(diff, diff, sum[v]);
                }
            }
            if (i < dim) {
                const __mmask16 m = (__mmask16)((1U << (dim - i)) - 1);
                const __m512 q0 = _mm512_maskz_loadu_ps(m, queryPtr + i);
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const __m512 diff = _mm512_sub_ps(q0, _mm512_cvtph_ps(
                        _mm256_maskz_loadu_epi16(m, vp[v] + 2 * i)));
                    sum[v] = _mm512_fmadd_ps(diff, diff, sum[v]);
                }
            }
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                out[p + v] = _mm512_reduce_add_ps(sum[v]);
            }
        }
        for (; p < n; ++p) {
            out[p] = l2One(queryPtr, ptrs[p], dim);
        }
    }

    // Scores `internalVectorIds[0..numVectors)` into `scores`. Format (fp16_format.h) locates each vector's FP16
    // values; Epilogue turns the raw squared L2 distances into scores in place. Both are compile-time parameters.
    // Same chunked bulk-prefetch scheme as AVX512SPRFP16MaxIP::scoreInBulk.
    template <typename Format, typename Epilogue>
    static FORCE_INLINE void scoreInBulk(const Format& format,
                                         const Epilogue& epilogue,
                                         const float* queryPtr,
                                         const int32_t dim,
                                         int32_t* internalVectorIds,
                                         float* scores,
                                         const int32_t numVectors) {
        static_assert(is_fp16_format<Format>::value, "Format must be one of the fp16_format.h formats");

        const int32_t dataBytes = dim * 2;
        constexpr int32_t kMaxChunk = 64;
        int32_t base = 0;
        while (base < numVectors) {
            const int32_t chunk = std::min(numVectors - base, kMaxChunk);
            uint8_t* ptrs[kMaxChunk];
            format.getVectorPointersInBulk(ptrs, &internalVectorIds[base], chunk);
            for (int32_t off = 0; off < dataBytes; off += 64) {
                for (int32_t v = 0; v < chunk; ++v) {
                    _mm_prefetch((const char*) ptrs[v] + off, _MM_HINT_T0);
                }
            }
            scoreBatch(queryPtr, dim, ptrs, scores + base, chunk);
            base += chunk;
        }

        // Now, convert score values to L2 score scheme that Lucene uses.
        epilogue.finishInBulk(scores, numVectors);
    }

    void calculateSimilarityInBulk(SimdVectorSearchContext* srchContext,
                                   int32_t* internalVectorIds,
                                   float* scores,
                                   const int32_t numVectors) {
        const auto* queryPtr = (const float*) srchContext->queryVectorSimdAligned;
        const int32_t dim = srchContext->dimension;

        // Lucene's flat FP16 records; the transform is the one this function was instantiated with.
        const LuceneFp16Format format(srchContext);
        const LuceneFp16Format::Epilogue<BulkScoreTransformFunc> epilogue{};

        scoreInBulk(format, epilogue, queryPtr, dim, internalVectorIds, scores, numVectors);
    }
};

#ifdef __AVX512FP16__

// Drain FP16 accumulator into FP32 accumulator, then zero the FP16 accumulator.
// Splits the 32 FP16 lanes into two halves of 16, widens each to FP32, and adds
// to the FP32 accumulator.
static inline void drain_ph_to_ps(__m512& acc_ps, __m512h& acc_ph) {
    __m512i raw = _mm512_castph_si512(acc_ph);
    acc_ps = _mm512_add_ps(acc_ps,
                _mm512_cvtph_ps(_mm512_castsi512_si256(raw)));
    acc_ps = _mm512_add_ps(acc_ps,
                _mm512_cvtph_ps(_mm512_extracti64x4_epi64(raw, 1)));
    acc_ph = _mm512_castsi512_ph(_mm512_setzero_si512());
}

// Convert 32 floats to a packed 512-bit float16 register (2x16 FP32 -> 1x32 FP16).
static inline __m512h cvt2x16_fp32_to_ph(const float* p) {
    __m256i lo = _mm512_cvtps_ph(_mm512_loadu_ps(p),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i hi = _mm512_cvtps_ph(_mm512_loadu_ps(p + 16),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_castsi512_ph(
        _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
}

//
// Native AVX512-FP16 Inner Product, cosine path only.
//
// PRECONDITION: query and data vectors are L2-normalized. This is the cosine
// invariant. Running partial sums stay in [-1, +1] throughout, where FP16 ULP
// is ~5e-4. Cumulative rounding error over dim=768 is ~sqrt(N)*ulp ~= 2e-3
// expected, ~6e-3 worst-case — well below cosine ranking noise. Therefore we
// accumulate entirely in FP16 and drain to FP32 only once per vector at the
// end, before horizontal reduce.
//
// DO NOT route any unnormalized similarity through this kernel. Without the
// L2-normalization guarantee, partial sums can grow into binades with much
// larger ULP and per-FMA rounding error explodes.
//

template <BulkScoreTransform BulkScoreTransformFunc, ScoreTransform ScoreTransformFunc>
struct AVX512NativeFP16IP final : BaseSimilarityFunction<BulkScoreTransformFunc, ScoreTransformFunc> {
    // Scores `internalVectorIds[0..numVectors)` into `scores` against `queryFP16`, the query already converted to
    // FP16 (see calculateSimilarityInBulk). Format (fp16_format.h) locates each vector's FP16 values and offers
    // prefetch addresses; Epilogue turns the raw inner products into scores in place. Both are compile-time parameters.
    template <typename Format, typename Epilogue>
    static FORCE_INLINE void scoreInBulk(const Format& format,
                                         const Epilogue& epilogue,
                                         const _Float16* queryFP16,
                                         const int32_t dim,
                                         int32_t* internalVectorIds,
                                         float* scores,
                                         const int32_t numVectors) {
        static_assert(is_fp16_format<Format>::value, "Format must be one of the fp16_format.h formats");

        int32_t processedCount = 0;

        constexpr int32_t vecBlock    = 8;
        constexpr int32_t elemPerLoad = 32;

        const int32_t simdDim = (dim / elemPerLoad) * elemPerLoad;
        const int32_t tailDim = dim - simdDim;

        // L2-targeted prefetch distance: 8 chunks ahead.
        // At 64 bytes per chunk per vector and ~40 cycles/iter, this is
        // ~320 cycles of lookahead — enough to hide DRAM round-trip.
        // The old 1-chunk-ahead prefetcht0 was far too short for DRAM and
        // consumed L1D fill buffers (12 entries), causing 39% fb_full stalls.
        // prefetcht1 routes through the superqueue (48 entries) instead.
        constexpr int32_t kPrefetchAheadElems = 8 * elemPerLoad;

        __m512h sum[vecBlock];

        for (; processedCount <= numVectors - vecBlock; processedCount += vecBlock) {
            uint8_t* vectors[vecBlock];
            format.getVectorPointersInBulk(vectors, &internalVectorIds[processedCount], vecBlock);

            // Warm first 3 cache lines of each vector into L1/L2.
            #pragma unroll
            for (int32_t v = 0; v < vecBlock; ++v) {
                __builtin_prefetch(vectors[v], 0, 3);
                __builtin_prefetch(vectors[v] + 64, 0, 2);
                __builtin_prefetch(vectors[v] + 128, 0, 2);
            }

            // Pipeline: prefetch NEXT batch's first cache lines to overlap
            // TLB page walks (~140 cycles each) and DRAM fetches with current
            // batch computation (~2000+ cycles at dim=768). The format computes
            // the addresses without touching any scratch state (nullptr when it
            // cannot), so the pointers in `vectors` stay valid.
            const int32_t nextStart = processedCount + vecBlock;
            if (nextStart <= numVectors - vecBlock) {
                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    const auto* p = format.prefetchAddress(internalVectorIds[nextStart + v]);
                    if (p) {
                        __builtin_prefetch(p, 0, 2);
                        __builtin_prefetch(p + 64, 0, 2);
                        __builtin_prefetch(p + 128, 0, 2);
                    }
                }
            }

            #pragma unroll
            for (int32_t v = 0; v < vecBlock; ++v) {
                sum[v] = _mm512_setzero_ph();
            }

            // Hot loop with L2-targeted prefetch 8 chunks ahead.
            // The conditional guard mispredicts only once (at the transition
            // ~8 iters from the end) — ~15 cycles total, negligible vs the
            // ~39% fb_full elimination from switching prefetcht0 → prefetcht1.
            int32_t i = 0;
            for (; i < simdDim; i += elemPerLoad) {
                __m512h q0 = _mm512_loadu_ph(queryFP16 + i);

                __m512h vRegs[vecBlock];
                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    vRegs[v] = _mm512_loadu_ph(vectors[v] + 2 * i);
                }

                if ((i + kPrefetchAheadElems) < dim) {
                    const int32_t prefOffset = (i + kPrefetchAheadElems) * 2;
                    #pragma unroll
                    for (int32_t v = 0; v < vecBlock; ++v) {
                        __builtin_prefetch(vectors[v] + prefOffset, 0, 2);
                    }
                }

                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    sum[v] = _mm512_fmadd_ph(q0, vRegs[v], sum[v]);
                }
            }

            if (tailDim > 0) {
                const __mmask32 tailMask = (__mmask32)((1ULL << tailDim) - 1);
                __m512h q0 = _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(tailMask, queryFP16 + simdDim));

                __m512h vRegs[vecBlock];
                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    vRegs[v] = _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(tailMask, vectors[v] + 2 * simdDim));
                }

                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    sum[v] = _mm512_fmadd_ph(q0, vRegs[v], sum[v]);
                }
            }

            #pragma unroll
            for (int32_t v = 0; v < vecBlock; ++v) {
                __m512 acc_ps = _mm512_setzero_ps();
                drain_ph_to_ps(acc_ps, sum[v]);
                scores[processedCount + v] = _mm512_reduce_add_ps(acc_ps);
            }
        }

        // Scalar tail with one-vector-ahead prefetch pipeline
        {
            constexpr int32_t unrollFactor = 4;

            for (; processedCount < numVectors; ++processedCount) {
                const auto* vecPtr = (const uint8_t*) format.getVectorPointer(internalVectorIds[processedCount]);

                // Prefetch the next vector via the format's side-effect-free address rather than
                // getVectorPointer(), which may reassemble a straddling vector into scratch storage and
                // invalidate vecPtr obtained just above. The format returns nullptr when it cannot offer
                // such an address, and the next-vector prefetch is simply skipped.
                if (processedCount + 1 < numVectors) {
                    if (const auto* nextPtr = format.prefetchAddress(internalVectorIds[processedCount + 1])) {
                        __builtin_prefetch(nextPtr, 0, 3);
                        __builtin_prefetch(nextPtr + 64, 0, 2);
                    }
                }

                __m512h s[unrollFactor];
                #pragma unroll
                for (int32_t u = 0; u < unrollFactor; ++u) {
                    s[u] = _mm512_setzero_ph();
                }

                const int32_t unrolledDim = simdDim & ~(unrollFactor * elemPerLoad - 1);
                int32_t i = 0;

                for (; i < unrolledDim; i += unrollFactor * elemPerLoad) {
                    #pragma unroll
                    for (int32_t u = 0; u < unrollFactor; ++u) {
                        __m512h q = _mm512_loadu_ph(queryFP16 + i + u * elemPerLoad);
                        __m512h v = _mm512_loadu_ph(vecPtr + 2 * (i + u * elemPerLoad));
                        s[u] = _mm512_fmadd_ph(q, v, s[u]);
                    }
                }

                for (; i < simdDim; i += elemPerLoad) {
                    __m512h q = _mm512_loadu_ph(queryFP16 + i);
                    __m512h v = _mm512_loadu_ph(vecPtr + 2 * i);
                    s[0] = _mm512_fmadd_ph(q, v, s[0]);
                }

                if (tailDim > 0) {
                    const __mmask32 tailMask = (__mmask32)((1ULL << tailDim) - 1);
                    __m512h q = _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(tailMask, queryFP16 + simdDim));
                    __m512h v = _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(tailMask, vecPtr + 2 * simdDim));
                    s[0] = _mm512_fmadd_ph(q, v, s[0]);
                }

                __m512 acc_ps = _mm512_setzero_ps();
                #pragma unroll
                for (int32_t u = 0; u < unrollFactor; ++u) {
                    drain_ph_to_ps(acc_ps, s[u]);
                }
                scores[processedCount] = _mm512_reduce_add_ps(acc_ps);
            }
        }

        epilogue.finishInBulk(scores, numVectors);
    }

    void calculateSimilarityInBulk(SimdVectorSearchContext* srchContext,
                                   int32_t* internalVectorIds,
                                   float* scores,
                                   const int32_t numVectors) {
        const auto* queryPtr = (const float*) srchContext->queryVectorSimdAligned;
        const int32_t dim = srchContext->dimension;

        // ---- Pre-convert query FP32 -> FP16 (once per call) ----
        // Use the dedicated query buffer, NOT srchContext->tmpBuffer: getVectorPointer() reassembles
        // vectors that straddle two mmap regions into tmpBuffer and may reallocate it mid-scan,
        // which would dangle this query pointer and produce NaN scores.
        auto& queryBuf = srchContext->queryConvertedBuffer;
        const size_t queryFP16Bytes = static_cast<size_t>(dim) * sizeof(_Float16);
        if (queryBuf.size() < queryFP16Bytes) {
            queryBuf.resize(queryFP16Bytes);
        }
        _Float16* queryFP16 = reinterpret_cast<_Float16*>(queryBuf.data());

        int32_t qi = 0;
        for (; qi + 16 <= dim; qi += 16) {
            __m256i converted = _mm512_cvtps_ph(
                _mm512_loadu_ps(queryPtr + qi),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(queryFP16 + qi), converted);
        }
        for (; qi < dim; ++qi) {
            queryFP16[qi] = static_cast<_Float16>(queryPtr[qi]);
        }

        // Lucene's flat FP16 records; the transform is the one this function was instantiated with.
        const LuceneFp16Format format(srchContext);
        const LuceneFp16Format::Epilogue<BulkScoreTransformFunc> epilogue{};

        scoreInBulk(format, epilogue, queryFP16, dim, internalVectorIds, scores, numVectors);
    }
};
#endif // __AVX512FP16__

template <BulkScoreTransform BulkScoreTransformFunc, ScoreTransform ScoreTransformFunc>
struct AVX512BF16L2 final : BaseSimilarityFunction<BulkScoreTransformFunc, ScoreTransformFunc> {
    // Scores `internalVectorIds[0..numVectors)` into `scores`. Format (bf16_format.h) locates each vector's BF16
    // values; Epilogue turns the raw squared L2 distances into scores in place. Both are compile-time parameters.
    template <typename Format, typename Epilogue>
    static FORCE_INLINE void scoreInBulk(const Format& format,
                                         const Epilogue& epilogue,
                                         const float* queryPtr,
                                         const int32_t dim,
                                         int32_t* internalVectorIds,
                                         float* scores,
                                         const int32_t numVectors) {
        static_assert(is_bf16_format<Format>::value, "Format must be one of the bf16_format.h formats");

        int32_t processedCount = 0;

        constexpr int32_t vecBlock      = 8;
        constexpr int32_t elemPerLoad   = 16;

        // SIMD-aligned dim and tail dim
        const int32_t simdDim = (dim / elemPerLoad) * elemPerLoad;
        const int32_t tailDim   = dim - simdDim;

        // Precompute tail mask
        const __mmask16 tailMask = tailDim > 0 ? (__mmask16)((1U << tailDim) - 1) : 0;

        __m512 sum[vecBlock];

        for (; processedCount <= numVectors - vecBlock; processedCount += vecBlock) {
            uint8_t* vectors[vecBlock];
            format.getVectorPointersInBulk(vectors, &internalVectorIds[processedCount], vecBlock);

            #pragma unroll
            for (int32_t v = 0; v < vecBlock; ++v) {
                sum[v] = _mm512_setzero_ps();
            }

            // Mask-free hot loop
            for (int32_t i = 0; i < simdDim; i += elemPerLoad) {
                __m512 q0 = _mm512_loadu_ps(queryPtr + i);

                __m512 vRegs[vecBlock];
                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    vRegs[v] = cvtbf16_ps(_mm256_loadu_si256((const __m256i*)(vectors[v] + 2 * i)));
                }

                if ((i + elemPerLoad) < dim) {
                    const int32_t nextByteOffset = (i + elemPerLoad) * 2;
                    #pragma unroll
                    for (int32_t v = 0; v < vecBlock; ++v) {
                        __builtin_prefetch(vectors[v] + nextByteOffset, 0, 3);
                    }
                    __builtin_prefetch(queryPtr + (i + elemPerLoad), 0, 3);
                }

                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    __m512 diff = _mm512_sub_ps(q0, vRegs[v]);
                    sum[v] = _mm512_fmadd_ps(diff, diff, sum[v]);
                }
            }

            // Single masked tail
            if (tailDim > 0) {
                __m512 q0 = _mm512_maskz_loadu_ps(tailMask, queryPtr + simdDim);

                __m512 vRegs[vecBlock];
                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    vRegs[v] = cvtbf16_ps(_mm256_maskz_loadu_epi16(tailMask, vectors[v] + 2 * simdDim));
                }

                #pragma unroll
                for (int32_t v = 0; v < vecBlock; ++v) {
                    __m512 diff = _mm512_sub_ps(q0, vRegs[v]);
                    sum[v] = _mm512_fmadd_ps(diff, diff, sum[v]);
                }
            }

            #pragma unroll
            for (int32_t v = 0; v < vecBlock; ++v) {
                scores[processedCount + v] = _mm512_reduce_add_ps(sum[v]);
            }
        }

        // Tail loop for remaining vectors
        for (; processedCount < numVectors; ++processedCount) {
            const auto* vecPtr = (const uint8_t*) format.getVectorPointer(internalVectorIds[processedCount]);
            __m512 sumScalar = _mm512_setzero_ps();

            for (int32_t i = 0; i < simdDim; i += elemPerLoad) {
                __m512 q = _mm512_loadu_ps(queryPtr + i);
                __m512 v = cvtbf16_ps(_mm256_loadu_si256((const __m256i*)(vecPtr + 2 * i)));
                __m512 diff = _mm512_sub_ps(q, v);
                sumScalar = _mm512_fmadd_ps(diff, diff, sumScalar);
            }

            if (tailDim > 0) {
                __m512 q = _mm512_maskz_loadu_ps(tailMask, queryPtr + simdDim);
                __m512 v = cvtbf16_ps(_mm256_maskz_loadu_epi16(tailMask, vecPtr + 2 * simdDim));
                __m512 diff = _mm512_sub_ps(q, v);
                sumScalar = _mm512_fmadd_ps(diff, diff, sumScalar);
            }

            scores[processedCount] = _mm512_reduce_add_ps(sumScalar);
        }

        epilogue.finishInBulk(scores, numVectors);
    }

    void calculateSimilarityInBulk(SimdVectorSearchContext* srchContext,
                                   int32_t* internalVectorIds,
                                   float* scores,
                                   const int32_t numVectors) {
        const auto* queryPtr = (const float*) srchContext->queryVectorSimdAligned;
        const int32_t dim = srchContext->dimension;

        // Lucene's flat BF16 records; the transform is the one this function was instantiated with.
        const LuceneBf16Format format(srchContext);
        const LuceneBf16Format::Epilogue<BulkScoreTransformFunc> epilogue{};

        scoreInBulk(format, epilogue, queryPtr, dim, internalVectorIds, scores, numVectors);
    }
};

//
// SQ (ADC: 4-bit query x 1-, 2- or 4-bit document codes)
//
// The code dot products are the runtime-dispatched kernels of sq_search_multibit_kernels.h. Where a vector's code bytes
// and correction factors live, and how they combine into a score, is the storage format's business (sq_format.h).

template <SQMetricMode Mode>
struct AVX512SQSimilarityFunction final : SimilarityFunction {
    // Scores Lucene's interleaved records (LuceneSqFormat) for the context's document code width: 1-bit
    // (SINGLE_BIT_QUERY_NIBBLE) with Lucene's unscaled document interval (Epilogue), 2-bit (DIBIT_QUERY_NIBBLE) and
    // 4-bit (PACKED_NIBBLE) with the MultiBitEpilogue. The scores are the Faiss-domain values; the callers apply the
    // score transform of Mode.
    static FORCE_INLINE void scoreLuceneSq(SimdVectorSearchContext* srchContext,
                                           int32_t* internalVectorIds,
                                           float* scores,
                                           const int32_t numVectors) {
        const auto* queryPtr = reinterpret_cast<const uint8_t*>(srchContext->queryVectorSimdAligned);
        const int32_t codeBytes = luceneSqCodeBytes(srchContext->dimension, srchContext->docBits);
        const LuceneSqFormat format(srchContext, codeBytes);
        const auto& kernel = sqSearchKernel(srchContext->docBits);

        if (srchContext->docBits == 1) {
            const LuceneSqFormat::Epilogue<Mode> epilogue(srchContext);
            scoreLuceneSqMultiBit(format, epilogue, kernel, queryPtr, codeBytes, internalVectorIds, scores, numVectors);
            return;
        }
        const LuceneSqFormat::MultiBitEpilogue<Mode> epilogue(srchContext);
        // A 2-bit code is bit plane 0 then bit plane 1; the dot product runs over one stripe.
        scoreLuceneSqMultiBit(format, epilogue, kernel, queryPtr, srchContext->docBits == 2 ? codeBytes / 2 : codeBytes,
                              internalVectorIds, scores, numVectors);
    }

    HOT_SPOT void calculateSimilarityInBulk(SimdVectorSearchContext* srchContext,
                                            int32_t* internalVectorIds,
                                            float* scores,
                                            const int32_t numVectors) {
        scoreLuceneSq(srchContext, internalVectorIds, scores, numVectors);

        if constexpr (Mode == SQMetricMode::MAX_IP) {
            FaissScoreToLuceneScoreTransform::ipToMaxIpTransformBulk(scores, numVectors);
        } else if constexpr (Mode == SQMetricMode::COSINE) {
            FaissScoreToLuceneScoreTransform::cosineTransformBulk(scores, numVectors);
        } else {
            FaissScoreToLuceneScoreTransform::l2TransformBulk(scores, numVectors);
        }
    }

    float calculateSimilarity(SimdVectorSearchContext* srchContext, const int32_t internalVectorId) {
        // One vector goes through the same kernels and epilogue as the bulk path.
        float score;
        int32_t vectorId = internalVectorId;
        scoreLuceneSq(srchContext, &vectorId, &score, 1);

        if constexpr (Mode == SQMetricMode::MAX_IP) {
            return FaissScoreToLuceneScoreTransform::ipToMaxIpTransform(score);
        } else if constexpr (Mode == SQMetricMode::COSINE) {
            return FaissScoreToLuceneScoreTransform::cosineTransform(score);
        } else {
            return FaissScoreToLuceneScoreTransform::l2Transform(score);
        }
    }
};

#endif  // KNN_AVX512_COMMON_SIMD_SIMILARITY_FUNCTION_CPP
