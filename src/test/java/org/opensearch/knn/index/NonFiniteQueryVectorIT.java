/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The OpenSearch Contributors require contributions made to
 * this file be licensed under the Apache-2.0 license or a
 * compatible open source license.
 *
 * Modifications Copyright OpenSearch Contributors. See
 * GitHub history for details.
 */

package org.opensearch.knn.index;

import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.opensearch.client.ResponseException;
import org.opensearch.knn.KNNRestTestCase;
import org.opensearch.knn.common.KNNConstants;

import static org.opensearch.test.OpenSearchTestCase.assumeFalse;

import java.util.Locale;

/**
 * End-to-end guard against the k-NN NaN query-vector crash: a query vector with a NaN or infinite component must be
 * rejected with a 4xx before it reaches native engine code, and the node must stay up.
 *
 * Both native engines were independently vulnerable to one search with such a vector: nmslib's HNSW search segfaulted
 * in a NaN-unsafe sort comparator, and Faiss segfaulted in faiss::HNSW::MinimaxHeap::pop_min. The checks live in
 * KNNQueryBuilder and JNIService.
 *
 * The vectors are sent as raw JSON, the way a client sends them, so "NaN" and a value that overflows a float to
 * +Infinity (1e39) travel the real request path. After each rejection we run a finite query again: a crash would make
 * that follow-up fail with a connection error, not a 4xx, so a green run proves the node survived.
 */
public class NonFiniteQueryVectorIT extends KNNRestTestCase {

    private static final int DIMENSION = 4;
    private static final int K = 2;
    private static final String FIELD = "v";

    private static final String[] NON_FINITE_VECTORS = new String[] {
        "[\"NaN\", \"NaN\", \"NaN\", \"NaN\"]",
        "[1.0, \"NaN\", 3.0, 4.0]",
        "[1e39, 1e39, 1e39, 1e39]",
        "[1.0, 1e39, 3.0, 4.0]",
        "[1.0, -1e39, 3.0, 4.0]" };

    public void testNmslibRejectsNonFiniteKnnQuery() throws Exception {
        // nmslib cannot create new indices from OpenSearch 3.0; on those versions this engine is serve-only and the
        // query-path guard is covered by the faiss/lucene cases plus the unit tests. Skip the engine here when index
        // creation is rejected as deprecated, so the test still runs on 2.x where nmslib indices can be created.
        for (String spaceType : new String[] { "l2", "innerproduct", "cosinesimil" }) {
            try {
                assertKnnQueryRejectsNonFinite(KNNConstants.NMSLIB_NAME, spaceType);
            } catch (ResponseException e) {
                String body = EntityUtils.toString(e.getResponse().getEntity());
                assumeFalse("nmslib index creation is deprecated on this version; skipping", body.contains("nmslib engine is deprecated"));
                throw e;
            }
        }
    }

    public void testFaissRejectsNonFiniteKnnQuery() throws Exception {
        for (String spaceType : new String[] { "l2", "innerproduct" }) {
            assertKnnQueryRejectsNonFinite(KNNConstants.FAISS_NAME, spaceType);
        }
    }

    public void testLuceneRejectsNonFiniteKnnQuery() throws Exception {
        for (String spaceType : new String[] { "l2", "cosinesimil" }) {
            assertKnnQueryRejectsNonFinite(KNNConstants.LUCENE_NAME, spaceType);
        }
    }

    private void assertKnnQueryRejectsNonFinite(String engine, String spaceType) throws Exception {
        String indexName = ("non-finite-" + engine + "-" + spaceType).toLowerCase(Locale.ROOT);
        createKnnIndex(
            indexName,
            getKNNDefaultIndexSettings(),
            createKnnIndexMapping(FIELD, DIMENSION, KNNConstants.METHOD_HNSW, engine, spaceType)
        );
        addKnnDoc(indexName, "1", FIELD, new Float[] { 1.0f, 2.0f, 3.0f, 4.0f });
        addKnnDoc(indexName, "2", FIELD, new Float[] { -1.0f, -2.0f, -3.0f, -4.0f });
        addKnnDoc(indexName, "3", FIELD, new Float[] { 0.5f, 0.25f, 0.75f, 0.1f });
        refreshAllIndices();

        assertEquals(200, searchKNNIndex(indexName, knnQuery("[0.5, 0.5, 0.5, 0.5]"), K).getStatusLine().getStatusCode());

        for (String badVector : NON_FINITE_VECTORS) {
            ResponseException e = expectThrows(ResponseException.class, () -> searchKNNIndex(indexName, knnQuery(badVector), K));
            String body = EntityUtils.toString(e.getResponse().getEntity());
            assertEquals(
                String.format(Locale.ROOT, "[%s/%s] must reject a non-finite query vector with 400; body: %s", engine, spaceType, body),
                400,
                e.getResponse().getStatusLine().getStatusCode()
            );
        }

        // The node survived every rejection.
        assertEquals(200, searchKNNIndex(indexName, knnQuery("[0.5, 0.5, 0.5, 0.5]"), K).getStatusLine().getStatusCode());
        deleteKNNIndex(indexName);
    }

    private static String knnQuery(String vectorJson) {
        return String.format(Locale.ROOT, "{\"size\":%d,\"query\":{\"knn\":{\"%s\":{\"vector\":%s,\"k\":%d}}}}", K, FIELD, vectorJson, K);
    }
}
