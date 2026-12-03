/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.bwc;

import org.opensearch.client.ResponseException;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.knn.index.engine.KNNEngine;

import java.io.IOException;

import static org.opensearch.knn.common.KNNConstants.TOP_LEVEL_PARAMETER_ENGINE;

/**
 * Covers nmslib set through the top-level "engine" mapping parameter with no "method" block. Old clusters on 3.3.0
 * through 3.10.x accept this mapping and create a real nmslib index. After upgrade, that index must keep loading, stay
 * searchable and accept new docs, while creating a new index the same way is rejected.
 * <p>
 * Runs only from old clusters on 3.10.x: before 3.10.0 a native nmslib index build can crash the node's JVM
 * (#3621), so the old cluster cannot reliably host the index. See {@link #isTopLevelNmslibPermittedOnOldCluster}.
 */
public class TopLevelNmslibEngineBWCIT extends AbstractRestartUpgradeTestCase {

    private static final String TEST_FIELD = "test-field";
    private static final int DIMENSION = 8;
    private static final int NUM_DOCS = 10;
    private static final int K = 5;
    private static final String EXPECTED_MESSAGE =
        "nmslib engine is deprecated and cannot be used for new index creation in OpenSearch from 3.0.0.";

    public void testTopLevelNmslib_onOldClusterThenUpgraded_thenExistingIndexWorksAndNewIndexBlocked() throws Exception {
        if (isTopLevelNmslibPermittedOnOldCluster(getBWCVersion()) == false) {
            logger.info("Skipping test, top-level nmslib engine not accepted by old cluster in version: {}", getBWCVersion());
            return;
        }

        if (isRunningAgainstOldCluster()) {
            createKnnIndex(testIndex, getKNNDefaultIndexSettings(), topLevelNmslibMapping());
            addKNNDocs(testIndex, TEST_FIELD, DIMENSION, 0, NUM_DOCS);
            // Flush so the nmslib segment is on disk before the upgrade
            flush(testIndex, true);
        } else {
            validateKNNSearch(testIndex, TEST_FIELD, DIMENSION, NUM_DOCS, K);
            addKNNDocs(testIndex, TEST_FIELD, DIMENSION, NUM_DOCS, NUM_DOCS);
            forceMergeKnnIndex(testIndex);
            validateKNNSearch(testIndex, TEST_FIELD, DIMENSION, 2 * NUM_DOCS, K);

            ResponseException e = expectThrows(
                ResponseException.class,
                () -> createKnnIndex(testIndex + "_new", getKNNDefaultIndexSettings(), topLevelNmslibMapping())
            );
            assertTrue(e.getMessage(), e.getMessage().contains(EXPECTED_MESSAGE));

            deleteKNNIndex(testIndex);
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
