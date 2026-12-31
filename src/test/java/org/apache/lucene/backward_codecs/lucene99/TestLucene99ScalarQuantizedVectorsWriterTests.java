/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.apache.lucene.backward_codecs.lucene99;

import org.opensearch.knn.KNNTestCase;

/**
 * The writer's default confidence interval, used whenever a mapping has no {@code confidence_interval}, has to be the one
 * Lucene computes: {@code max(0.9, 1 - 1 / (dimension + 1))}. A lower value clips more of the vector components and costs
 * recall for 7-bit scalar quantization.
 */
public class TestLucene99ScalarQuantizedVectorsWriterTests extends KNNTestCase {

    public void testCalculateDefaultConfidenceInterval_whenDimensionIsLarge_thenMatchesLucene() {
        assertEquals(1f - 1f / 769, Lucene99ScalarQuantizedVectorsWriter.calculateDefaultConfidenceInterval(768), 1e-6f);
        assertEquals(1f - 1f / 1537, Lucene99ScalarQuantizedVectorsWriter.calculateDefaultConfidenceInterval(1536), 1e-6f);
    }

    public void testCalculateDefaultConfidenceInterval_whenDimensionIsSmall_thenFloorsAtMinimum() {
        assertEquals(0.9f, Lucene99ScalarQuantizedVectorsWriter.calculateDefaultConfidenceInterval(2), 1e-6f);
        assertEquals(0.9f, Lucene99ScalarQuantizedVectorsWriter.calculateDefaultConfidenceInterval(9), 1e-6f);
    }
}
