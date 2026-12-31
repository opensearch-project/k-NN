/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import java.io.IOException;

/**
 * An input that can take a batch of vector reads whole and decide its own prefetch, instead of the byte-range hints a
 * caller would build for it.
 */
public interface VectorPrefetchable {

    /**
     * Hints that the vectors at these ordinals will be read next, in ascending order. The vector at ordinal o starts at
     * {@code baseOffset + o * vectorByteLength} in this input. The caller must not change the array before it reads them.
     *
     * @param baseOffset where the vector at ordinal 0 starts in this input
     * @param vectorByteLength the bytes of one vector, which is also the stride between vectors
     * @param sortedOrds the ordinals, in ascending order
     * @param numOrds how many of the array's ordinals the batch holds
     * @return true if this input took the batch, or false, holding nothing, for the caller to send its usual hints
     * @throws IOException if the batch cannot be held
     */
    boolean prefetchVectors(long baseOffset, long vectorByteLength, int[] sortedOrds, int numOrds) throws IOException;
}
