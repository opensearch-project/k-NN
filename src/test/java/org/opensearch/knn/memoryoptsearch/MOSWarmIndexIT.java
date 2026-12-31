/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch;

import lombok.SneakyThrows;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.opensearch.client.Response;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.core.xcontent.ToXContent;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.index.query.QueryBuilders;
import org.opensearch.knn.common.annotation.ExpectRemoteBuildValidation;
import org.opensearch.knn.generate.SearchTestHelper;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.mapper.CompressionLevel;
import org.opensearch.knn.index.mapper.Mode;
import org.opensearch.knn.index.query.KNNQueryBuilder;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;

import static org.opensearch.knn.common.KNNConstants.LUCENE_NAME;
import static org.opensearch.knn.common.KNNConstants.METHOD_HNSW;
import static org.opensearch.knn.generate.DocumentsGenerator.DIMENSIONS;
import static org.opensearch.knn.generate.DocumentsGenerator.FILTER_FIELD_NAME;
import static org.opensearch.knn.generate.DocumentsGenerator.ID_FIELD_NAME;
import static org.opensearch.knn.generate.DocumentsGenerator.KNN_FIELD_NAME;
import static org.opensearch.knn.generate.DocumentsGenerator.MAX_VECTOR_ELEMENT_VALUE;
import static org.opensearch.knn.generate.DocumentsGenerator.MIN_VECTOR_ELEMENT_VALUE;
import static org.opensearch.knn.index.KNNSettings.KNN_INDEX;
import static org.opensearch.knn.index.KNNSettings.MEMORY_OPTIMIZED_KNN_SEARCH_MODE;

public class MOSWarmIndexIT extends AbstractMemoryOptimizedKnnSearchIT {
    private static final String WARM_INDEX_SETTING = "index.warm";
    private static final Consumer<Settings.Builder> WARM_INDEX = settingsBuilder -> settingsBuilder.put(WARM_INDEX_SETTING, true);
    private static final String WARM_INDEX_NAME = INDEX_NAME + "_warm";
    private static final String HOT_INDEX_NAME = INDEX_NAME + "_hot";
    private static final int TWIN_NUM_DOCUMENTS = 100;
    private static final int TWIN_TOP_K = 10;
    private static final int TWIN_NUM_QUERIES = 3;

    @Override
    protected boolean isMemoryOptimizedSearchSettingEnabled() {
        return false;
    }

    @ExpectRemoteBuildValidation
    public void testNonNestedFloatIndexWithL2() {
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, true, SpaceType.L2, WARM_INDEX);
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, false, SpaceType.L2, WARM_INDEX);
    }

    @ExpectRemoteBuildValidation
    public void testNestedFloatIndexWithL2() {
        doTestNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, SpaceType.L2, WARM_INDEX);
    }

    @ExpectRemoteBuildValidation
    public void testNonNestedFloatIndexWithIP() {
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, true, SpaceType.INNER_PRODUCT, WARM_INDEX);
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, false, SpaceType.INNER_PRODUCT, WARM_INDEX);
    }

    @ExpectRemoteBuildValidation
    public void testNonNestedByteIndexWithL2() {
        doTestNonNestedIndex(VectorDataType.BYTE, EMPTY_PARAMS, true, SpaceType.L2, WARM_INDEX);
        doTestNonNestedIndex(VectorDataType.BYTE, EMPTY_PARAMS, false, SpaceType.L2, WARM_INDEX);
    }

    @ExpectRemoteBuildValidation
    public void testNestedByteIndexWithL2() {
        doTestNestedIndex(VectorDataType.BYTE, EMPTY_PARAMS, SpaceType.L2, WARM_INDEX);
    }

    @ExpectRemoteBuildValidation
    public void testNonNestedBinaryIndexWithHamming() {
        doTestNonNestedIndex(VectorDataType.BINARY, EMPTY_PARAMS, false, SpaceType.HAMMING, WARM_INDEX);
    }

    @ExpectRemoteBuildValidation
    public void testNonNestedHalfFloatIndexWithL2() {
        doTestNonNestedIndex(VectorDataType.HALF_FLOAT, EMPTY_PARAMS, false, SpaceType.L2, WARM_INDEX);
    }

    public void testWhenNoIndexBuilt() {
        final Consumer<Settings.Builder> warmIndexWithoutHnsw = NO_BUILD_HNSW.andThen(WARM_INDEX);
        doTestNonNestedIndex(VectorDataType.FLOAT, EMPTY_PARAMS, false, SpaceType.L2, warmIndexWithoutHnsw);
    }

    @SneakyThrows
    public void testWarmIndexMatchesHotIndex() {
        final String mapping = new NonNestedNMappingSchema().knnFieldName(KNN_FIELD_NAME)
            .dimension(DIMENSIONS)
            .dataType(VectorDataType.FLOAT)
            .mode(Mode.NOT_CONFIGURED)
            .compressionLevel(CompressionLevel.x1)
            .methodParamString("{\"ef_search\": " + TWIN_NUM_DOCUMENTS + "}")
            .spaceType(SpaceType.L2)
            .filterFieldName(FILTER_FIELD_NAME)
            .idFieldName(ID_FIELD_NAME)
            .createString();
        createTwinIndex(WARM_INDEX_NAME, true, mapping);
        createTwinIndex(HOT_INDEX_NAME, false, mapping);

        for (int i = 0; i < TWIN_NUM_DOCUMENTS; ++i) {
            final float[] vector = randomVector();
            final Map<String, String> attributes = Map.of(FILTER_FIELD_NAME, "filter-" + (i % 2), ID_FIELD_NAME, "id-" + i);
            addKnnDocWithAttributes(WARM_INDEX_NAME, Integer.toString(i), KNN_FIELD_NAME, vector, attributes);
            addKnnDocWithAttributes(HOT_INDEX_NAME, Integer.toString(i), KNN_FIELD_NAME, vector, attributes);
        }
        for (final String indexName : List.of(WARM_INDEX_NAME, HOT_INDEX_NAME)) {
            flushIndex(indexName);
            forceMergeKnnIndex(indexName, 1);
            refreshIndex(indexName);
        }

        final List<Set<String>> warmResults = new ArrayList<>();
        final List<Set<String>> hotResults = new ArrayList<>();
        for (int i = 0; i < TWIN_NUM_QUERIES; ++i) {
            final float[] queryVector = randomVector();
            final float minScore = midpointScoreAfterTopK(queryVector);
            final List<KNNQueryBuilder> queries = List.of(
                KNNQueryBuilder.builder().fieldName(KNN_FIELD_NAME).vector(queryVector).k(TWIN_TOP_K).build(),
                KNNQueryBuilder.builder()
                    .fieldName(KNN_FIELD_NAME)
                    .vector(queryVector)
                    .k(TWIN_TOP_K)
                    .filter(QueryBuilders.termQuery(FILTER_FIELD_NAME, "filter-0"))
                    .build(),
                KNNQueryBuilder.builder().fieldName(KNN_FIELD_NAME).vector(queryVector).minScore(minScore).build(),
                KNNQueryBuilder.builder().fieldName(KNN_FIELD_NAME).vector(queryVector).maxDistance(1 / minScore - 1).build()
            );
            for (final KNNQueryBuilder query : queries) {
                warmResults.add(new HashSet<>(searchIds(WARM_INDEX_NAME, query, TWIN_NUM_DOCUMENTS)));
                hotResults.add(new HashSet<>(searchIds(HOT_INDEX_NAME, query, TWIN_NUM_DOCUMENTS)));
            }
        }

        assertEquals(hotResults, warmResults);
        assertTrue(warmResults.stream().allMatch(ids -> ids.size() == TWIN_TOP_K));
        assertEquals(0, getTotalGraphsInCache(WARM_INDEX_NAME));
        assertEquals(1, getTotalGraphsInCache(HOT_INDEX_NAME));

        deleteKNNIndex(WARM_INDEX_NAME);
        deleteKNNIndex(HOT_INDEX_NAME);
    }

    @SneakyThrows
    public void testLuceneWarmIndex() {
        final Settings settings = Settings.builder().put(buildKNNIndexSettings(0)).put(WARM_INDEX_SETTING, true).build();
        createKnnIndex(WARM_INDEX_NAME, settings, createKnnIndexMapping(FIELD_NAME, 2, METHOD_HNSW, LUCENE_NAME));
        for (int i = 0; i < 5; ++i) {
            addKnnDoc(WARM_INDEX_NAME, Integer.toString(i), FIELD_NAME, new Float[] { (float) i, (float) i });
        }
        refreshIndex(WARM_INDEX_NAME);

        final KNNQueryBuilder query = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(new float[] { 0.0f, 0.0f }).k(3).build();
        final List<String> ids = searchIds(WARM_INDEX_NAME, query, 3);

        assertEquals(List.of("0", "1", "2"), ids);
        assertEquals(0, getTotalGraphsInCache(WARM_INDEX_NAME));

        deleteKNNIndex(WARM_INDEX_NAME);
    }

    private void createTwinIndex(final String indexName, final boolean isWarmIndex, final String mapping) throws Exception {
        final Settings settings = Settings.builder()
            .put("number_of_shards", 1)
            .put("number_of_replicas", 0)
            .put(KNN_INDEX, true)
            .put(MEMORY_OPTIMIZED_KNN_SEARCH_MODE, false)
            .put(WARM_INDEX_SETTING, isWarmIndex)
            .build();
        createKnnIndex(indexName, settings, mapping);
    }

    private static float[] randomVector() {
        return SearchTestHelper.generateOneSingleFloatVector(DIMENSIONS, MIN_VECTOR_ELEMENT_VALUE, MAX_VECTOR_ELEMENT_VALUE, false);
    }

    // Halfway between the k-th and (k+1)-th hot scores, so radial search returns exactly the top k.
    private float midpointScoreAfterTopK(final float[] queryVector) throws Exception {
        final KNNQueryBuilder query = KNNQueryBuilder.builder().fieldName(KNN_FIELD_NAME).vector(queryVector).k(TWIN_TOP_K + 1).build();
        final List<Double> scores = parseScores(EntityUtils.toString(search(HOT_INDEX_NAME, query, TWIN_TOP_K + 1).getEntity()));
        return (float) ((scores.get(TWIN_TOP_K - 1) + scores.get(TWIN_TOP_K)) / 2);
    }

    private List<String> searchIds(final String indexName, final KNNQueryBuilder query, final int size) throws Exception {
        return parseIds(EntityUtils.toString(search(indexName, query, size).getEntity()));
    }

    private Response search(final String indexName, final KNNQueryBuilder query, final int size) throws Exception {
        final XContentBuilder builder = XContentFactory.jsonBuilder().startObject().startObject("query");
        query.doXContent(builder, ToXContent.EMPTY_PARAMS);
        builder.endObject().endObject();
        return searchKNNIndex(indexName, builder, size);
    }
}
