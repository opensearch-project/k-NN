/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <stdint.h>
#include <cmath>

#include "simd_similarity_function_common.cpp"
#include "faiss_score_to_lucene_transform.cpp"
#include "parameter_utils.h"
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

//
// Default (non-SIMD) similarity function backed by Faiss's SQDistanceComputer.
// Generic over the storage format (fp16_format.h / bf16_format.h, used for both FP16 and BF16), since the format
// only has to say where a vector lives: the actual decoding is delegated to the Faiss distance computer.
//
template <typename Format, BulkScoreTransform BulkScoreTransformFunc, ScoreTransform ScoreTransformFunc>
struct DefaultFaissSimilarityFunction final : BaseSimilarityFunction<BulkScoreTransformFunc, ScoreTransformFunc> {
    static_assert(is_fp16_format<Format>::value || is_bf16_format<Format>::value,
                  "Format must be one of the fp16_format.h or bf16_format.h formats");

    // Scores `internalVectorIds[0..numVectors)` into `scores` with the Faiss distance computer. Format locates each
    // vector's values; Epilogue turns the raw distances into scores in place. Both are compile-time parameters.
    template <typename Epilogue>
    static FORCE_INLINE void scoreInBulk(const Format& format,
                                         const Epilogue& epilogue,
                                         faiss::ScalarQuantizer::SQDistanceComputer* func,
                                         int32_t* internalVectorIds,
                                         float* scores,
                                         const int32_t numVectors) {
        for (int32_t i = 0 ; i < numVectors ; ++i) {
            // Calculate distance
            const auto* vector = format.getVectorPointer(internalVectorIds[i]);
            scores[i] = func->query_to_code(vector);
        }

        // Transform score values if it needs to
        epilogue.finishInBulk(scores, numVectors);
    }

    void calculateSimilarityInBulk(SimdVectorSearchContext* srchContext,
                                   int32_t* internalVectorIds,
                                   float* scores,
                                   const int32_t numVectors) {
        // Prepare similarity calculation
        auto func = dynamic_cast<faiss::ScalarQuantizer::SQDistanceComputer*>(srchContext->faissFunction.get());
        knn_jni::util::ParameterCheck::require_non_null(
            func, "Unexpected distance function acquired. Expected SQDistanceComputer, but it was something else");

        // Lucene's flat records; the transform is the one this function was instantiated with.
        const Format format(srchContext);
        const typename Format::template Epilogue<BulkScoreTransformFunc> epilogue{};

        scoreInBulk(format, epilogue, func, internalVectorIds, scores, numVectors);
    }
};

//
// FP16
//
// 1. Max IP
DefaultFaissSimilarityFunction<LuceneFp16Format, FaissScoreToLuceneScoreTransform::ipToMaxIpTransformBulk, FaissScoreToLuceneScoreTransform::ipToMaxIpTransform> DEFAULT_FP16_MAX_INNER_PRODUCT_SIMIL_FUNC;
// 2. L2
DefaultFaissSimilarityFunction<LuceneFp16Format, FaissScoreToLuceneScoreTransform::l2TransformBulk, FaissScoreToLuceneScoreTransform::l2Transform> DEFAULT_FP16_L2_SIMIL_FUNC;
// 3. Cosine (same IP kernel, but with cosine score transform for L2-normalized vectors)
DefaultFaissSimilarityFunction<LuceneFp16Format, FaissScoreToLuceneScoreTransform::cosineTransformBulk, FaissScoreToLuceneScoreTransform::cosineTransform> DEFAULT_FP16_COSINE_SIMIL_FUNC;

//
// BF16 - Uses the same default (Faiss SQDistanceComputer-based) approach as FP16
//
// 1. Max IP
DefaultFaissSimilarityFunction<LuceneBf16Format, FaissScoreToLuceneScoreTransform::ipToMaxIpTransformBulk, FaissScoreToLuceneScoreTransform::ipToMaxIpTransform> DEFAULT_BF16_MAX_INNER_PRODUCT_SIMIL_FUNC;
// 2. L2
DefaultFaissSimilarityFunction<LuceneBf16Format, FaissScoreToLuceneScoreTransform::l2TransformBulk, FaissScoreToLuceneScoreTransform::l2Transform> DEFAULT_BF16_L2_SIMIL_FUNC;

//
// SQ (ADC: 4-bit query x 1-, 2- or 4-bit document codes)
//
// The code dot products are the runtime-dispatched kernels of sq_search_multibit_kernels.h. Where a vector's code bytes
// and correction factors live, and how they combine into a score, is the storage format's business (sq_format.h).

template <SQMetricMode Mode>
struct DefaultSQSimilarityFunction final : SimilarityFunction {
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

//
// SQ
//
// 1. Max IP
DefaultSQSimilarityFunction<SQMetricMode::MAX_IP> SQ_IP_SIMIL_FUNC;
// 2. L2
DefaultSQSimilarityFunction<SQMetricMode::L2> SQ_L2_SIMIL_FUNC;
// 3. Cosine
DefaultSQSimilarityFunction<SQMetricMode::COSINE> SQ_COSINE_SIMIL_FUNC;

#ifndef __NO_SELECT_FUNCTION
SimilarityFunction* SimilarityFunction::selectSimilarityFunction(const NativeSimilarityFunctionType nativeFunctionType) {
    if (nativeFunctionType == NativeSimilarityFunctionType::FP16_MAXIMUM_INNER_PRODUCT) {
        return &DEFAULT_FP16_MAX_INNER_PRODUCT_SIMIL_FUNC;
    } else if (nativeFunctionType == NativeSimilarityFunctionType::FP16_L2) {
        return &DEFAULT_FP16_L2_SIMIL_FUNC;
    } else if (nativeFunctionType == NativeSimilarityFunctionType::BF16_MAXIMUM_INNER_PRODUCT) {
        return &DEFAULT_BF16_MAX_INNER_PRODUCT_SIMIL_FUNC;
    } else if (nativeFunctionType == NativeSimilarityFunctionType::BF16_L2) {
        return &DEFAULT_BF16_L2_SIMIL_FUNC;
    } else if (nativeFunctionType == NativeSimilarityFunctionType::SQ_IP) {
        return &SQ_IP_SIMIL_FUNC;
    } else if (nativeFunctionType == NativeSimilarityFunctionType::SQ_L2) {
        return &SQ_L2_SIMIL_FUNC;
    } else if (nativeFunctionType == NativeSimilarityFunctionType::SQ_COSINE) {
        return &SQ_COSINE_SIMIL_FUNC;
    } else if (nativeFunctionType == NativeSimilarityFunctionType::FP16_COSINE) {
        return &DEFAULT_FP16_COSINE_SIMIL_FUNC;
    }

    throw std::runtime_error("Invalid native similarity function type was given, nativeFunctionType="
                             + std::to_string(static_cast<int32_t>(nativeFunctionType)));
}
#endif
