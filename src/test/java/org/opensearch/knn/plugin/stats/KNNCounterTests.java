/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.plugin.stats;

import org.opensearch.knn.KNNTestCase;

public class KNNCounterTests extends KNNTestCase {
    public void testGetName() {
        assertEquals(StatNames.GRAPH_QUERY_ERRORS.getName(), KNNCounter.GRAPH_QUERY_ERRORS.getName());
    }

    public void testCount() {
        assertEquals((Long) 0L, KNNCounter.GRAPH_QUERY_ERRORS.getCount());

        for (long i = 0; i < 100; i++) {
            KNNCounter.GRAPH_QUERY_ERRORS.increment();
            assertEquals((Long) (i + 1), KNNCounter.GRAPH_QUERY_ERRORS.getCount());
        }
    }

    public void testAdd() {
        final long before = KNNCounter.EXACT_DISTANCE_COMPUTATIONS.getCount();

        KNNCounter.EXACT_DISTANCE_COMPUTATIONS.add(0);
        assertEquals((Long) before, KNNCounter.EXACT_DISTANCE_COMPUTATIONS.getCount());

        KNNCounter.EXACT_DISTANCE_COMPUTATIONS.add(2048);
        assertEquals((Long) (before + 2048), KNNCounter.EXACT_DISTANCE_COMPUTATIONS.getCount());

        KNNCounter.EXACT_DISTANCE_COMPUTATIONS.add(1);
        assertEquals((Long) (before + 2049), KNNCounter.EXACT_DISTANCE_COMPUTATIONS.getCount());
    }
}
