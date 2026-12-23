/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.bwc;

import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.opensearch.Version;
import org.opensearch.client.Request;
import org.opensearch.client.ResponseException;
import org.opensearch.common.settings.Settings;
import org.opensearch.index.query.MatchAllQueryBuilder;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import static org.opensearch.knn.TestUtils.FIELD;
import static org.opensearch.knn.TestUtils.NODES_BWC_CLUSTER;
import static org.opensearch.knn.TestUtils.NUMBER_OF_REPLICAS;
import static org.opensearch.knn.TestUtils.NUMBER_OF_SHARDS;
import static org.opensearch.knn.TestUtils.QUERY_VALUE;
import static org.opensearch.knn.common.KNNConstants.KNN_ENGINE;
import static org.opensearch.knn.common.KNNConstants.KNN_METHOD;
import static org.opensearch.knn.common.KNNConstants.LUCENE_NAME;
import static org.opensearch.knn.common.KNNConstants.METHOD_HNSW;
import static org.opensearch.knn.common.KNNConstants.METHOD_PARAMETER_SPACE_TYPE;

/**
 * Covers byte and binary knn_vector fields in indices created before 2.17 without index.knn, which stores vectors only
 * as doc values.
 * <p>
 * Without a method, these fields must not get the legacy default method (NMSLIB hnsw) when the mapping is loaded after an
 * upgrade: it only supports float, so the index, and with it the node, would fail to start (#3643). With a method, which
 * was accepted on non-k-NN indices before 2.17, they must keep loading with that method.
 */
public class NonKNNIndexByteBinaryIT extends AbstractRestartUpgradeTestCase {

    private static final String TEST_FIELD = "test-field";
    private static final int BYTE_DIMENSION = 4;
    private static final int BINARY_DIMENSION = 32;
    private static final int NUM_DOCS = 10;
    private static final int K = 5;

    public void testByteWithoutMethod() throws Exception {
        if (isOldClusterBetween(Version.V_2_9_0, Version.V_2_17_0) == false) {
            return;
        }
        waitForClusterHealthGreen(NODES_BWC_CLUSTER);

        if (isRunningAgainstOldCluster()) {
            createKnnIndex(testIndex, nonKNNSettings(), createKnnIndexMapping(TEST_FIELD, BYTE_DIMENSION, VectorDataType.BYTE));
            addKNNByteDocs(testIndex, TEST_FIELD, BYTE_DIMENSION, 0, NUM_DOCS);
        } else {
            assertExactSearch(SpaceType.L2, byteVector(NUM_DOCS), NUM_DOCS);
            assertNotBuiltForANN(byteVector(NUM_DOCS));

            addKNNByteDocs(testIndex, TEST_FIELD, BYTE_DIMENSION, NUM_DOCS, NUM_DOCS);
            assertExactSearchBeforeAndAfterForceMerge(SpaceType.L2, byteVector(2 * NUM_DOCS));
            deleteKNNIndex(testIndex);
        }
    }

    public void testBinaryWithoutMethod() throws Exception {
        if (isOldClusterBetween(Version.V_2_16_0, Version.V_2_17_0) == false) {
            return;
        }
        waitForClusterHealthGreen(NODES_BWC_CLUSTER);

        if (isRunningAgainstOldCluster()) {
            createKnnIndex(testIndex, nonKNNSettings(), createKnnIndexMapping(TEST_FIELD, BINARY_DIMENSION, VectorDataType.BINARY));
            addBinaryDocs(0, NUM_DOCS);
        } else {
            assertExactSearch(SpaceType.HAMMING, binaryVector(BINARY_DIMENSION), NUM_DOCS);
            assertNotBuiltForANN(binaryVector(BINARY_DIMENSION));

            addBinaryDocs(NUM_DOCS, NUM_DOCS);
            assertExactSearchBeforeAndAfterForceMerge(SpaceType.HAMMING, binaryVector(BINARY_DIMENSION));
            deleteKNNIndex(testIndex);
        }
    }

    public void testByteWithLuceneMethod() throws Exception {
        if (isOldClusterBetween(Version.V_2_9_0, Version.V_2_17_0) == false) {
            return;
        }
        waitForClusterHealthGreen(NODES_BWC_CLUSTER);

        if (isRunningAgainstOldCluster()) {
            createKnnIndex(
                testIndex,
                nonKNNSettings(),
                createKnnIndexMapping(
                    TEST_FIELD,
                    BYTE_DIMENSION,
                    METHOD_HNSW,
                    LUCENE_NAME,
                    SpaceType.L2.getValue(),
                    true,
                    VectorDataType.BYTE
                )
            );
            addKNNByteDocs(testIndex, TEST_FIELD, BYTE_DIMENSION, 0, NUM_DOCS);
        } else {
            assertEquals(LUCENE_NAME, getMethodFromMapping().get(KNN_ENGINE));
            assertExactSearch(SpaceType.L2, byteVector(NUM_DOCS), NUM_DOCS);

            addKNNByteDocs(testIndex, TEST_FIELD, BYTE_DIMENSION, NUM_DOCS, NUM_DOCS);
            assertExactSearchBeforeAndAfterForceMerge(SpaceType.L2, byteVector(2 * NUM_DOCS));
            deleteKNNIndex(testIndex);
        }
    }

    // index.knn is left out on purpose: unset is the default, and counts as a non-k-NN index
    private Settings nonKNNSettings() {
        return Settings.builder().put(NUMBER_OF_SHARDS, 1).put(NUMBER_OF_REPLICAS, 0).build();
    }

    private boolean isOldClusterBetween(Version fromInclusive, Version toExclusive) {
        String bwcVersion = getBWCVersion().map(v -> v.replace("-SNAPSHOT", "")).orElse(null);
        if (bwcVersion != null
            && Version.fromString(bwcVersion).onOrAfter(fromInclusive)
            && Version.fromString(bwcVersion).before(toExclusive)) {
            return true;
        }
        logger.info("Skipping test, it needs an old cluster in [{}, {}), got {}", fromInclusive, toExclusive, bwcVersion);
        return false;
    }

    // Same vectors as addKNNByteDocs
    private static List<Integer> byteVector(int docId) {
        List<Integer> vector = new ArrayList<>();
        for (int i = 0; i < BYTE_DIMENSION; i++) {
            vector.add(docId);
        }
        return vector;
    }

    // The first bitsSet bits are 1, so the hamming distance to the all-ones vector is unique for every bitsSet
    private static List<Integer> binaryVector(int bitsSet) {
        List<Integer> vector = new ArrayList<>();
        for (int i = 0; i < BINARY_DIMENSION; i += Byte.SIZE) {
            int bitsInByte = Math.max(0, Math.min(Byte.SIZE, bitsSet - i));
            vector.add((int) (byte) (0xFF << (Byte.SIZE - bitsInByte)));
        }
        return vector;
    }

    private void addBinaryDocs(int firstDocId, int numDocs) throws Exception {
        for (int i = firstDocId; i < firstDocId + numDocs; i++) {
            addKnnDoc(testIndex, Integer.toString(i), TEST_FIELD, binaryVector(i));
        }
        flushIndex(testIndex);
    }

    // The docs added after the upgrade are in different segments than the ones from the old cluster, which were written by
    // another field mapper. Force merge puts them together.
    private void assertExactSearchBeforeAndAfterForceMerge(SpaceType spaceType, List<Integer> queryVector) throws Exception {
        assertExactSearch(spaceType, queryVector, 2 * NUM_DOCS);
        forceMergeKnnIndex(testIndex);
        assertEquals(1, getTotalSegmentCount(testIndex));
        assertExactSearch(spaceType, queryVector, 2 * NUM_DOCS);
    }

    // For all vectors in this test, the higher the doc id the closer it is to the query vector
    private void assertExactSearch(SpaceType spaceType, List<Integer> queryVector, int numDocs) throws Exception {
        assertEquals(numDocs, getDocCount(testIndex));

        Map<String, Object> params = Map.of(FIELD, TEST_FIELD, QUERY_VALUE, queryVector, METHOD_PARAMETER_SPACE_TYPE, spaceType.getValue());
        Request request = constructKNNScriptQueryRequest(testIndex, new MatchAllQueryBuilder(), params, K);
        List<String> actualIds = parseIds(EntityUtils.toString(client().performRequest(request).getEntity()));

        List<String> expectedIds = new ArrayList<>();
        for (int i = 1; i <= K; i++) {
            expectedIds.add(Integer.toString(numDocs - i));
        }
        assertEquals(expectedIds, actualIds);
    }

    private void assertNotBuiltForANN(List<Integer> queryVector) {
        Request request = new Request("POST", "/" + testIndex + "/_search");
        request.setJsonEntity(
            String.format(Locale.ROOT, "{\"query\":{\"knn\":{\"%s\":{\"vector\":%s,\"k\":%d}}}}", TEST_FIELD, queryVector, K)
        );
        ResponseException e = expectThrows(ResponseException.class, () -> client().performRequest(request));
        assertTrue(e.getMessage(), e.getMessage().contains("is not built for ANN search"));
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> getMethodFromMapping() throws Exception {
        Map<String, Object> properties = (Map<String, Object>) getIndexMappingAsMap(testIndex).get("properties");
        return (Map<String, Object>) ((Map<String, Object>) properties.get(TEST_FIELD)).get(KNN_METHOD);
    }
}
