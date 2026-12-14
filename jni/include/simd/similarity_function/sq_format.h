/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef OPENSEARCH_KNN_SIMD_SQ_FORMAT_H
#define OPENSEARCH_KNN_SIMD_SQ_FORMAT_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#include "platform_defs.h"
#include "simd/similarity_function/similarity_function.h"

namespace knn_jni::simd::similarity_function {

    // Storage formats for the 1-bit scalar-quantized (ADC) kernel: the SQ similarity function of each ISA file, whose
    // scoreInBulk is templated on the format. A format answers where vector `id`'s code bytes and correction factors
    // live (getVectorPointersInBulk, getVectorPointer, readDataCorrections, correctionsAddress) and, through its nested
    // Epilogue, how a code dot product and those corrections become a score (finish). The kernel never assumes a layout
    // itself, so a format that stores the same information differently (say, corrections in separate columnar arrays
    // rather than inline after each code) plugs in without touching the intrinsics. No common base, no virtual
    // function: the kernel is instantiated per format, and every member is FORCE_INLINE so the format folds into the
    // loop. is_sq_format (end of file) names the accepted formats for the kernel's static_assert.

    // The query is 4-bit quantized and transposed into 4 bit planes; the code dot product weights them 1, 2, 4, 8.
    constexpr float FOUR_BIT_SCALE = 1.0f / 15.0f;

    // Lucene's getDocPackedLength for the document code widths the SQ kernels support:
    //   1-bit SINGLE_BIT_QUERY_NIBBLE  (dimension + 7) / 8
    //   2-bit DIBIT_QUERY_NIBBLE       2 * ((dimension + 7) / 8)   (bit plane 0 then bit plane 1, one stripe each)
    //   4-bit PACKED_NIBBLE            (dimension + 1) / 2         (split-half nibbles)
    // The 4-bit query the kernels take is 4 * code bytes long for 1-bit codes (4 bit planes of one code length) and
    // 2 * code bytes for 2- and 4-bit codes (4 bit planes of one stripe; one code per dimension, respectively).
    static inline int32_t luceneSqCodeBytes(const int32_t dimension, const int32_t docBits) {
        if (docBits == 2) {
            return 2 * ((dimension + 7) / 8);
        }
        if (docBits == 4) {
            return (dimension + 1) / 2;
        }
        return (dimension + 7) / 8;
    }

    static inline int32_t luceneSqQueryBytes(const int32_t dimension, const int32_t docBits) {
        const int32_t codeBytes = luceneSqCodeBytes(dimension, docBits);
        return docBits == 1 ? 4 * codeBytes : 2 * codeBytes;
    }

    // Size of the last-level cache in bytes, read once: the L3 size where sysconf reports it (glibc), else 32 MiB.
    static inline int64_t sqLastLevelCacheBytes() {
        static const int64_t bytes = [] {
#if defined(_SC_LEVEL3_CACHE_SIZE)
            const long l3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
            if (l3 > 0) {
                return static_cast<int64_t>(l3);
            }
#endif
            return static_cast<int64_t>(32) << 20;
        }();
        return bytes;
    }

    // Lucene's layout: `id` is a slot in the context's vector region(s), oneVectorByteSize apart. Each element is
    // [code (binaryCodeBytes) | lowerInterval f32 | upperInterval f32 | additionalCorrection f32 | quantizedComponentSum i32].
    // Because oneVectorByteSize need not be a multiple of 4, elements can start at non-4-byte-aligned offsets, hence
    // memcpy for the corrections rather than a reinterpret_cast<float*>.
    struct LuceneSqFormat final {
        SimdVectorSearchContext* ctx;
        int32_t binaryCodeBytes;
        // Mapped size > LLC. mmapPageSizes holds cumulative end offsets, so the total is the last entry.
        bool mappedLargerThanLlc;

        FORCE_INLINE LuceneSqFormat(SimdVectorSearchContext* srchContext, const int32_t codeBytes)
            : ctx(srchContext),
              binaryCodeBytes(codeBytes),
              mappedLargerThanLlc(!srchContext->mmapPageSizes.empty()
                                  && srchContext->mmapPageSizes.back() > sqLastLevelCacheBytes()) {}

        FORCE_INLINE void getVectorPointersInBulk(uint8_t* vectors[], int32_t* internalVectorIds,
                                                  const int32_t numVectors) const {
            ctx->getVectorPointersInBulk(vectors, internalVectorIds, numVectors);
        }

        FORCE_INLINE uint8_t* getVectorPointer(const int32_t internalVectorId) const {
            return ctx->getVectorPointer(internalVectorId);
        }

        // Reads the correction factors that follow the code inside the same element. `ax` is the lower interval, `lx`
        // is upper - lower, `additional` the additional correction and `x1` the quantized component sum as a float.
        FORCE_INLINE void readDataCorrections(const uint8_t* dataVec, const int32_t /*internalVectorId*/,
                                              float& ax, float& lx, float& additional, float& x1) const {
            const uint8_t* ptr = dataVec + binaryCodeBytes;
            float lower, upper;
            std::memcpy(&lower,      ptr,      sizeof(float));
            std::memcpy(&upper,      ptr + 4,  sizeof(float));
            std::memcpy(&additional, ptr + 8,  sizeof(float));
            int32_t componentSum;
            std::memcpy(&componentSum, ptr + 12, sizeof(int32_t));
            ax = lower;
            lx = upper - lower;
            x1 = static_cast<float>(componentSum);
        }

        // Address to prefetch before readDataCorrections of the same vector.
        FORCE_INLINE const void* correctionsAddress(const uint8_t* dataVec, const int32_t /*internalVectorId*/) const {
            return dataVec + binaryCodeBytes;
        }

        // Bytes of one element: the code, then the correction factors readDataCorrections reads.
        FORCE_INLINE int32_t recordBytes() const {
            return binaryCodeBytes + 3 * static_cast<int32_t>(sizeof(float)) + static_cast<int32_t>(sizeof(int32_t));
        }

        // Whether the bulk loop (scoreLuceneSqMultiBit) should prefetch whole elements before scoring them. That pays
        // off when the vector region does not fit in the last-level cache, so the random elements of a bulk call come
        // from DRAM; on cache-resident regions the prefetches only take issue slots.
        FORCE_INLINE bool prefetchRecords() const {
            return mappedLargerThanLlc;
        }

        // Prefetch address of element `id`, or nullptr if it straddles two regions. Never touches tmpBuffer, so held
        // pointers stay valid.
        FORCE_INLINE const uint8_t* prefetchAddress(const int32_t internalVectorId) const {
            return ctx->getVectorPointerIfContiguous(internalVectorId);
        }

        // The query correction factors from the context's tmpBuffer (written by saveSQSearchContext) and the ADC score
        // math. `finish` returns the Faiss-domain value; the caller applies the FaissScoreToLuceneScoreTransform that
        // matches Mode.
        template <SQMetricMode Mode>
        struct Epilogue final {
            const int32_t dim;
            float ay;
            float ly;
            float queryAdditional;
            float y1;
            float centroidDp;

            FORCE_INLINE explicit Epilogue(const SimdVectorSearchContext* srchContext) : dim(srchContext->dimension) {
                const auto* queryCorrectionPtr = reinterpret_cast<const float*>(srchContext->tmpBuffer.data());
                ay = queryCorrectionPtr[0];
                ly = (queryCorrectionPtr[1] - queryCorrectionPtr[0]) * FOUR_BIT_SCALE;
                queryAdditional = queryCorrectionPtr[2];
                int32_t y1Raw; std::memcpy(&y1Raw, &queryCorrectionPtr[3], sizeof(int32_t));
                y1 = static_cast<float>(y1Raw);
                centroidDp = queryCorrectionPtr[4];
            }

            // `lx` is upper - lower, `x1` the component sum and `qcDist` the code dot product, each as a float.
            FORCE_INLINE float finish(const float ax, const float lx, const float additional, const float x1,
                                      const float qcDist) const {
                float score = ax * ay * dim
                            + ay * lx * x1
                            + ax * ly * y1
                            + lx * ly * qcDist;

                if constexpr (Mode == SQMetricMode::MAX_IP || Mode == SQMetricMode::COSINE) {
                    score += queryAdditional + additional - centroidDp;
                } else {
                    score = std::max(0.0F, queryAdditional + additional - 2 * score);
                }
                return score;
            }
        };

        // The Epilogue for 2- and 4-bit document codes: Lucene's quantizedScore scales the document interval by
        // SCALE_LUT[docBits - 1] = 1 / (2^docBits - 1) (1/3, 1/15). Kept apart from Epilogue so the 1-bit path does no
        // extra work per vector.
        template <SQMetricMode Mode>
        struct MultiBitEpilogue final {
            Epilogue<Mode> base;
            float docScale;

            FORCE_INLINE explicit MultiBitEpilogue(const SimdVectorSearchContext* srchContext)
                : base(srchContext), docScale(1.0f / static_cast<float>((1 << srchContext->docBits) - 1)) {}

            // `upperMinusLower` is upper - lower; Lucene's lx = (upper - lower) * scale.
            FORCE_INLINE float finish(const float ax, const float upperMinusLower, const float additional, const float x1,
                                      const float qcDist) const {
                return base.finish(ax, upperMinusLower * docScale, additional, x1, qcDist);
            }
        };
    };

    // The formats the SQ kernel accepts (its scoreInBulk static_asserts on it).
    template <class> struct is_sq_format : std::false_type {};
    template <> struct is_sq_format<LuceneSqFormat> : std::true_type {};
}

#endif  // OPENSEARCH_KNN_SIMD_SQ_FORMAT_H
