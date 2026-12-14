/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.bwc;

import org.opensearch.client.ResponseException;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.knn.index.engine.KNNEngine;

import java.io.IOException;

import static org.opensearch.knn.TestUtils.NODES_BWC_CLUSTER;
import static org.opensearch.knn.common.KNNConstants.TOP_LEVEL_PARAMETER_ENGINE;

/**
 * Covers nmslib set through the top-level "engine" mapping parameter with no "method" block. Old clusters on 3.3.0
 * through 3.10.x accept this mapping and create a real nmslib index. During and after a rolling upgrade, that index
 * must stay searchable and accept new docs. Once the cluster is fully upgraded, creating a new index the same way is
 * rejected.
 * <p>
 * Runs only from old clusters on 3.10.x: before 3.10.0 a native nmslib index build can crash the node's JVM
 * (#3621), so the old cluster cannot reliably host the index. See {@link #isTopLevelNmslibPermittedOnOldCluster}.
 */
public class TopLevelNmslibEngineBWCIT extends AbstractRollingUpgradeTestCase {

    private static final String TEST_FIELD = "test-field";
    private static final int DIMENSION = 8;
    private static final int NUM_DOCS = 10;
    private static final int K = 5;
    private static final String EXPECTED_MESSAGE =
        "nmslib engine is deprecated and cannot be used for new index creation in OpenSearch from 3.0.0.";

    public void testTopLevelNmslib_rollingUpgrade_thenExistingIndexWorksAndNewIndexBlocked() throws Exception {
        if (isTopLevelNmslibPermittedOnOldCluster(getBWCVersion()) == false) {
            logger.info("Skipping test, top-level nmslib engine not accepted by old cluster in version: {}", getBWCVersion());
            return;
        }
        waitForClusterHealthGreen(NODES_BWC_CLUSTER);

        switch (getClusterType()) {
            case OLD:
                createKnnIndex(testIndex, getKNNDefaultIndexSettings(), topLevelNmslibMapping());
                addKNNDocs(testIndex, TEST_FIELD, DIMENSION, 0, NUM_DOCS);
                // Flush so the nmslib segment is on disk before the upgrade
                flush(testIndex, true);
                break;
            case MIXED:
                final int docsBefore = isFirstMixedRound() ? NUM_DOCS : 2 * NUM_DOCS;
                validateKNNSearch(testIndex, TEST_FIELD, DIMENSION, docsBefore, K);
                addKNNDocs(testIndex, TEST_FIELD, DIMENSION, docsBefore, NUM_DOCS);
                break;
            case UPGRADED:
                validateKNNSearch(testIndex, TEST_FIELD, DIMENSION, 3 * NUM_DOCS, K);
                addKNNDocs(testIndex, TEST_FIELD, DIMENSION, 3 * NUM_DOCS, NUM_DOCS);
                forceMergeKnnIndex(testIndex);
                validateKNNSearch(testIndex, TEST_FIELD, DIMENSION, 4 * NUM_DOCS, K);

                ResponseException e = expectThrows(
                    ResponseException.class,
                    () -> createKnnIndex(testIndex + "_new", getKNNDefaultIndexSettings(), topLevelNmslibMapping())
                );
                assertTrue(e.getMessage(), e.getMessage().contains(EXPECTED_MESSAGE));

                deleteKNNIndex(testIndex);
                break;
        }
    }

    private String topLevelNmslibMapping() throws IOException {
        return XContentFactory.jsonBuilder()
            .startObject()
            .startObject("properties")
            .startObject(TEST_FIELD)
            .field("type", "knn_vector")
            .field("dimension", DIMENSION)
            .field(TOP_LEVEL_PARAMETER_ENGINE, KNNEngine.NMSLIB.getName())
            .endObject()
            .endObject()
            .endObject()
            .toString();
    }
}
