/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch;

import lombok.SneakyThrows;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.knn.TestUtils;
import org.opensearch.knn.index.KNNSettings;
import org.opensearch.knn.index.query.KNNQueryBuilder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.common.annotation.ExpectRemoteBuildValidation;

import static org.opensearch.knn.common.KNNConstants.METHOD_PARAMETER_EF_SEARCH;
import static org.opensearch.knn.index.KNNSettings.KNN_INDEX;
import static org.opensearch.knn.index.KNNSettings.MEMORY_OPTIMIZED_KNN_SEARCH_MODE;

public class MOSFaissFloatIndexIT extends AbstractMemoryOptimizedKnnSearchIT {

    @ExpectRemoteBuildValidation
    public void testNonNestedFloatIndexWithL2() {
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, true, SpaceType.L2, NO_ADDITIONAL_SETTINGS);
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, false, SpaceType.L2, NO_ADDITIONAL_SETTINGS);
    }

    @ExpectRemoteBuildValidation
    public void testNestedFloatIndexWithL2() {
        doTestNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, SpaceType.L2, NO_ADDITIONAL_SETTINGS);
    }

    @ExpectRemoteBuildValidation
    public void testNonNestedFloatIndexWithIP() {
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, true, SpaceType.INNER_PRODUCT, NO_ADDITIONAL_SETTINGS);
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, false, SpaceType.INNER_PRODUCT, NO_ADDITIONAL_SETTINGS);
    }

    @ExpectRemoteBuildValidation
    public void testNestedFloatIndexWithIP() {
        doTestNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, SpaceType.INNER_PRODUCT, NO_ADDITIONAL_SETTINGS);
    }

    @ExpectRemoteBuildValidation
    public void testNonNestedFloatIndexWithCosine() {
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, true, SpaceType.COSINESIMIL, NO_ADDITIONAL_SETTINGS);
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, false, SpaceType.COSINESIMIL, NO_ADDITIONAL_SETTINGS);
    }

    @ExpectRemoteBuildValidation
    public void testNestedFloatIndexWithCosine() {
        doTestNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, SpaceType.COSINESIMIL, NO_ADDITIONAL_SETTINGS);
    }

    public void testWhenNoIndexBuilt() {
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, true, SpaceType.L2, NO_BUILD_HNSW);
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, false, SpaceType.L2, NO_BUILD_HNSW);
    }

    /**
     * With no ef_search on the query, memory-optimized search uses the mapping's method.parameters.ef_search, else
     * index.knn.algo_param.ef_search, else that setting's default (100). Each case checks that a query without ef_search
     * returns exactly the hits of a query with the expected explicit ef_search, and not those of the other candidates.
     */
    @SneakyThrows
    public void testEfSearchPrecedence_whenQuerySetsNone() {
        assertQueryWithoutEfSearchUses(null, null, 100);
        assertQueryWithoutEfSearchUses(20, null, 20);
        assertQueryWithoutEfSearchUses(null, 300, 300);
        assertQueryWithoutEfSearchUses(20, 300, 20);
    }

    private void assertQueryWithoutEfSearchUses(final Integer mappingEfSearch, final Integer indexEfSearch, final int expectedEfSearch)
        throws Exception {
        final String indexName = INDEX_NAME + "_ef_search_" + mappingEfSearch + "_" + indexEfSearch;
        final int dimension = 32;
        final int k = 5;
        // A sparse graph makes the result depend on ef_search, so the candidates can be told apart
        final XContentBuilder mappingBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("properties")
            .startObject(FIELD_NAME)
            .field("type", "knn_vector")
            .field("dimension", dimension)
            .startObject("method")
            .field("name", "hnsw")
            .field("engine", "faiss")
            .field("space_type", "l2")
            .startObject("parameters")
            .field("m", 4)
            .field("ef_construction", 16);
        if (mappingEfSearch != null) {
            mappingBuilder.field(METHOD_PARAMETER_EF_SEARCH, mappingEfSearch);
        }
        final String mapping = mappingBuilder.endObject().endObject().endObject().endObject().endObject().toString();
        final Settings.Builder settings = Settings.builder()
            .put("number_of_shards", 1)
            .put("number_of_replicas", 0)
            .put(KNN_INDEX, true)
            .put(MEMORY_OPTIMIZED_KNN_SEARCH_MODE, true);
        if (indexEfSearch != null) {
            settings.put(KNNSettings.KNN_ALGO_PARAM_EF_SEARCH, indexEfSearch);
        }
        createKnnIndex(indexName, settings.build(), mapping);
        bulkAddKnnDocs(indexName, FIELD_NAME, TestUtils.randomlyGenerateStandardVectors(3000, dimension, 1), 3000);
        forceMergeKnnIndex(indexName);

        final List<float[]> queryVectors = new ArrayList<>();
        for (int i = 0; i < 30; i++) {
            final float[] queryVector = new float[dimension];
            for (int d = 0; d < dimension; d++) {
                queryVector[d] = (float) random().nextGaussian();
            }
            queryVectors.add(queryVector);
        }
        final List<List<String>> withoutEfSearch = searchIds(indexName, queryVectors, k, null);
        assertEquals(searchIds(indexName, queryVectors, k, expectedEfSearch), withoutEfSearch);
        for (int candidate : new int[] { k, 20, 100, 300 }) {
            if (candidate != expectedEfSearch) {
                assertNotEquals("ef_search " + candidate, searchIds(indexName, queryVectors, k, candidate), withoutEfSearch);
            }
        }
        deleteKNNIndex(indexName);
    }

    private List<List<String>> searchIds(final String indexName, final List<float[]> queryVectors, final int k, final Integer efSearch)
        throws Exception {
        final List<List<String>> ids = new ArrayList<>();
        for (float[] queryVector : queryVectors) {
            final KNNQueryBuilder query = KNNQueryBuilder.builder()
                .fieldName(FIELD_NAME)
                .vector(queryVector)
                .k(k)
                .methodParameters(efSearch == null ? null : Map.of(METHOD_PARAMETER_EF_SEARCH, efSearch))
                .build();
            ids.add(parseIds(EntityUtils.toString(searchKNNIndex(indexName, query, k).getEntity())));
        }
        return ids;
    }
}
