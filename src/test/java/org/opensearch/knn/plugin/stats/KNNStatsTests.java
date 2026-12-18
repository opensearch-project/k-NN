/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.plugin.stats;

import org.opensearch.knn.KNNTestCase;

import java.util.List;
import java.util.Map;

/**
 * Unit tests for {@link KNNStats}, focusing on the remote vector index build stats map which surfaces the
 * {@link KNNRemoteIndexBuildValue} counters (including the merge-abort and terminal-exception counters) through
 * the {@code _stats} API.
 */
public class KNNStatsTests extends KNNTestCase {

    @Override
    public void tearDown() throws Exception {
        super.tearDown();
        for (KNNRemoteIndexBuildValue value : KNNRemoteIndexBuildValue.values()) {
            value.reset();
        }
        // KNNCounter is process-wide static state, so leaving values behind would leak into other tests.
        for (KNNCounter counter : List.of(
            KNNCounter.PRE_ANN_EXACT_SEARCH_REQUESTS,
            KNNCounter.POST_ANN_EXACT_SEARCH_REQUESTS,
            KNNCounter.ANN_DISTANCE_COMPUTATIONS,
            KNNCounter.EXACT_DISTANCE_COMPUTATIONS
        )) {
            counter.set(0);
        }
    }

    /**
     * The remote vector index build stats expose client, repository, and build sub-maps, and the client sub-map
     * surfaces every client-side counter including the benign-termination counters added for early merge abort.
     */
    @SuppressWarnings("unchecked")
    public void testRemoteIndexBuildStatsMapContainsAllCounters() {
        KNNStats knnStats = new KNNStats();

        Object remoteStatsValue = knnStats.getStats().get(StatNames.REMOTE_VECTOR_INDEX_BUILD_STATS.getName()).getValue();
        assertTrue(remoteStatsValue instanceof Map);
        Map<String, Map<String, Object>> remoteStats = (Map<String, Map<String, Object>>) remoteStatsValue;

        // The three sub-maps must all be present.
        assertTrue(remoteStats.containsKey(StatNames.CLIENT_STATS.getName()));
        assertTrue(remoteStats.containsKey(StatNames.REPOSITORY_STATS.getName()));
        assertTrue(remoteStats.containsKey(StatNames.BUILD_STATS.getName()));

        Map<String, Object> clientStats = remoteStats.get(StatNames.CLIENT_STATS.getName());
        assertTrue(clientStats.containsKey(KNNRemoteIndexBuildValue.INDEX_BUILD_SUCCESS_COUNT.getName()));
        assertTrue(clientStats.containsKey(KNNRemoteIndexBuildValue.INDEX_BUILD_FAILURE_COUNT.getName()));
        // Benign-termination counters added for the early merge-abort feature.
        assertTrue(clientStats.containsKey(KNNRemoteIndexBuildValue.INDEX_BUILD_MERGE_ABORT_EXCEPTION.getName()));
        assertTrue(clientStats.containsKey(KNNRemoteIndexBuildValue.INDEX_BUILD_TERMINAL_EXCEPTION.getName()));
    }

    /**
     * The stats map is backed by a supplier, so incrementing the underlying counters is reflected the next time the
     * stat value is read.
     */
    @SuppressWarnings("unchecked")
    public void testRemoteIndexBuildStatsReflectCounterValues() {
        KNNRemoteIndexBuildValue.INDEX_BUILD_MERGE_ABORT_EXCEPTION.increment();
        KNNRemoteIndexBuildValue.INDEX_BUILD_TERMINAL_EXCEPTION.increment();
        KNNRemoteIndexBuildValue.INDEX_BUILD_TERMINAL_EXCEPTION.increment();

        KNNStats knnStats = new KNNStats();
        Map<String, Map<String, Object>> remoteStats = (Map<String, Map<String, Object>>) knnStats.getStats()
            .get(StatNames.REMOTE_VECTOR_INDEX_BUILD_STATS.getName())
            .getValue();
        Map<String, Object> clientStats = remoteStats.get(StatNames.CLIENT_STATS.getName());

        assertEquals(1L, (long) (Long) clientStats.get(KNNRemoteIndexBuildValue.INDEX_BUILD_MERGE_ABORT_EXCEPTION.getName()));
        assertEquals(2L, (long) (Long) clientStats.get(KNNRemoteIndexBuildValue.INDEX_BUILD_TERMINAL_EXCEPTION.getName()));
        assertEquals(0L, (long) (Long) clientStats.get(KNNRemoteIndexBuildValue.INDEX_BUILD_FAILURE_COUNT.getName()));
    }

    /**
     * The counters that make filtered search branch selection observable are all surfaced as node stats.
     */
    public void testFilteredSearchBranchStatsAreRegistered() {
        final Map<String, KNNStat<?>> stats = new KNNStats().getStats();

        for (StatNames statName : List.of(
            StatNames.PRE_ANN_EXACT_SEARCH_REQUESTS,
            StatNames.POST_ANN_EXACT_SEARCH_REQUESTS,
            StatNames.ANN_DISTANCE_COMPUTATIONS,
            StatNames.EXACT_DISTANCE_COMPUTATIONS
        )) {
            assertTrue("missing stat " + statName.getName(), stats.containsKey(statName.getName()));
            assertFalse("expected a node stat for " + statName.getName(), stats.get(statName.getName()).isClusterLevel());
        }
    }

    /**
     * The exact search counters read straight through their suppliers, and {@code ann_distance_computations} sums
     * the Java counter with the Faiss total read over JNI. Faiss contributes 0 when its library is not loaded, so
     * the Java side must still be visible.
     */
    public void testDistanceComputationStatsReflectCounterValues() {
        final long annBefore = (Long) new KNNStats().getStats().get(StatNames.ANN_DISTANCE_COMPUTATIONS.getName()).getValue();
        final long exactBefore = (Long) new KNNStats().getStats().get(StatNames.EXACT_DISTANCE_COMPUTATIONS.getName()).getValue();

        KNNCounter.ANN_DISTANCE_COMPUTATIONS.add(300);
        KNNCounter.EXACT_DISTANCE_COMPUTATIONS.add(700);
        KNNCounter.PRE_ANN_EXACT_SEARCH_REQUESTS.increment();
        KNNCounter.POST_ANN_EXACT_SEARCH_REQUESTS.increment();
        KNNCounter.POST_ANN_EXACT_SEARCH_REQUESTS.increment();

        final Map<String, KNNStat<?>> stats = new KNNStats().getStats();
        assertEquals(annBefore + 300, (long) (Long) stats.get(StatNames.ANN_DISTANCE_COMPUTATIONS.getName()).getValue());
        assertEquals(exactBefore + 700, (long) (Long) stats.get(StatNames.EXACT_DISTANCE_COMPUTATIONS.getName()).getValue());
        assertEquals(1L, (long) (Long) stats.get(StatNames.PRE_ANN_EXACT_SEARCH_REQUESTS.getName()).getValue());
        assertEquals(2L, (long) (Long) stats.get(StatNames.POST_ANN_EXACT_SEARCH_REQUESTS.getName()).getValue());
    }
}
