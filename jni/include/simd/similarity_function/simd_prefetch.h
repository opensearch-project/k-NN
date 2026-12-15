/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef OPENSEARCH_KNN_SIMD_PREFETCH_H
#define OPENSEARCH_KNN_SIMD_PREFETCH_H

#include <cstdint>

#if defined(__x86_64__) && defined(__GNUC__)
#include <xmmintrin.h>
#define KNN_SIMD_PREFETCH_X86 1
#endif

namespace knn_jni::simd::similarity_function {

#if defined(KNN_SIMD_PREFETCH_X86)
    // Locality 3 = prefetcht0 (L1), else prefetcht1 (L2). _mm_prefetch because GCC 13 -O2/-O3 deletes the
    // prefetch-only loops below when they use __builtin_prefetch.
    template <int Locality>
    static inline void simdPrefetch(const uint8_t* address) {
        _mm_prefetch(reinterpret_cast<const char*>(address), Locality == 3 ? _MM_HINT_T0 : _MM_HINT_T1);
    }

    // Prefetches `count` records line-major (line 0 of every record, then line 1, ...) to keep many records in flight.
    // Records may be unaligned, so each record's last byte is prefetched too.
    template <int Locality>
    static inline void simdPrefetchLines(const uint8_t* const* records, const int32_t count, const int32_t recordBytes) {
        for (int32_t offset = 0; offset < recordBytes; offset += 64) {
            for (int32_t k = 0; k < count; ++k) {
                simdPrefetch<Locality>(records[k] + offset);
            }
        }
        for (int32_t k = 0; k < count; ++k) {
            simdPrefetch<Locality>(records[k] + recordBytes - 1);
        }
    }
#endif

    // Largest record set prefetched into L1; larger sets go to L2. Measured on 4-bit SQ: 768-d chunks (~8 KB) score
    // fastest from L1, 1536-d chunks (~16 KB) from L2.
    constexpr int32_t kSimdPrefetchL1Bytes = 12 * 1024;

    // Prefetches into L1 up to kSimdPrefetchL1Bytes, else into L2. No-op off x86.
    static inline void simdPrefetchRecords(const uint8_t* const* records, const int32_t count, const int32_t recordBytes) {
#if defined(KNN_SIMD_PREFETCH_X86)
        if (static_cast<int64_t>(count) * recordBytes <= kSimdPrefetchL1Bytes) {
            simdPrefetchLines<3>(records, count, recordBytes);
        } else {
            simdPrefetchLines<2>(records, count, recordBytes);
        }
#else
        (void) records;
        (void) count;
        (void) recordBytes;
#endif
    }

}  // namespace knn_jni::simd::similarity_function

#endif  // OPENSEARCH_KNN_SIMD_PREFETCH_H
