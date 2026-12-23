/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.integ;

import com.carrotsearch.randomizedtesting.annotations.ParametersFactory;
import lombok.SneakyThrows;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.junit.Before;
import org.opensearch.client.Request;
import org.opensearch.client.Response;
import org.opensearch.client.ResponseException;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.core.rest.RestStatus;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.knn.CompressionTestConfig;
import org.opensearch.knn.DerivedSourceTestCase;
import org.opensearch.knn.DerivedSourceUtils;
import org.opensearch.knn.Pair;
import org.opensearch.knn.common.KNNConstants;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.common.annotation.ExpectRemoteBuildValidation;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

import static org.hamcrest.Matchers.containsString;
import static org.opensearch.knn.DerivedSourceUtils.DERIVED_ENABLED_WITH_SEGREP_SETTINGS;
import static org.opensearch.knn.DerivedSourceUtils.TEST_DIMENSION;
import static org.opensearch.knn.DerivedSourceUtils.randomVectorSupplier;
import static org.opensearch.knn.common.KNNConstants.DIMENSION;

/**
 * Integration tests for derived source feature for vector fields. Currently, with derived source, there are
 * a few gaps in functionality. Ignoring tests for now as feature is experimental.
 */
public class DerivedSourceIT extends DerivedSourceTestCase {

    public DerivedSourceIT(CompressionTestConfig compressionConfig) {
        super(compressionConfig);
    }

    @ParametersFactory(argumentFormatting = "compression:%1$s")
    public static Collection<Object[]> compressionParameters() {
        return List.<Object[]>of(new Object[] { CompressionTestConfig.X1 }, new Object[] { CompressionTestConfig.X32 });
    }

    private final String snapshot = "snapshot-test";
    private final String repository = "repo";

    @Before
    @SneakyThrows
    public void setUp() {
        super.setUp();
        final String pathRepo = System.getProperty("tests.path.repo");
        Settings repoSettings = Settings.builder().put("compress", randomBoolean()).put("location", pathRepo).build();
        registerRepository(repository, "fs", true, repoSettings);
    }

    @SneakyThrows
    @ExpectRemoteBuildValidation
    public void testFlatFields() {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getFlatIndexContexts("derivedit", true, true);
        testDerivedSourceE2E(indexConfigContexts);
    }

    @SneakyThrows
    @ExpectRemoteBuildValidation
    public void testFlatFieldsWithCore() {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getFlatIndexContexts("derivedit", true, false, true);
        testDerivedSourceE2E(indexConfigContexts);
    }

    @ExpectRemoteBuildValidation
    public void testMetaFieldsWithKnn() {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getIndexContextsWithMetaFields("derivedit", true, true);
        testMetaFields(indexConfigContexts);
    }

    @ExpectRemoteBuildValidation
    public void testMetaFieldsWithCore() {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getIndexContextsWithMetaFields("derivedit", true, false, true);
        testMetaFields(indexConfigContexts);
    }

    /**
     * Regression test for routing_missing_exception in by-query operations on join-field child documents
     * when {@code _routing.required} is true and the child contains a populated {@code knn_vector}.
     *
     * See https://github.com/opensearch-project/k-NN/issues/3395
     */
    @SneakyThrows
    @ExpectRemoteBuildValidation
    public void testByQueryOperations_preserveRouting_forJoinChildWithVector() {
        final String indexName = "derived-join-routing-" + randomLowerCaseString();
        final String routing = "company-1";

        Settings settings = Settings.builder()
            .put("index.knn", true)
            .put("index.knn.derived_source.enabled", true)
            .put("number_of_shards", 1)
            .put("number_of_replicas", 0)
            .build();

        XContentBuilder mappingBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("_routing")
            .field("required", true)
            .endObject()
            .startObject("properties")
            .startObject("company")
            .field("type", "keyword")
            .endObject()
            .startObject("join_field")
            .field("type", "join")
            .startObject("relations")
            .field("course", "chunk")
            .endObject()
            .endObject()
            .startObject("embedding")
            .field("type", "knn_vector")
            .field(DIMENSION, 3)
            .startObject("method")
            .field("name", "hnsw")
            .field("space_type", "l2")
            .field("engine", "faiss")
            .endObject()
            .endObject()
            .startObject("metadata")
            .startObject("properties")
            .startObject("courseId")
            .field("type", "keyword")
            .endObject()
            .startObject("topicType")
            .field("type", "keyword")
            .endObject()
            .endObject()
            .endObject()
            .endObject()
            .endObject();

        createKnnIndex(indexName, settings, mappingBuilder.toString());

        XContentBuilder parentDoc = XContentFactory.jsonBuilder()
            .startObject()
            .field("company", routing)
            .field("join_field", "course")
            .endObject();
        addKnnDoc(indexName, "course-1", parentDoc.toString(), routing);

        XContentBuilder childDoc = XContentFactory.jsonBuilder()
            .startObject()
            .field("company", routing)
            .startObject("join_field")
            .field("name", "chunk")
            .field("parent", "course-1")
            .endObject()
            .array("embedding", 0.1f, 0.2f, 0.3f)
            .startObject("metadata")
            .field("courseId", "course-1")
            .field("topicType", "article")
            .endObject()
            .endObject();
        addKnnDoc(indexName, "course-1_chunk_0", childDoc.toString(), routing);
        refreshAllIndices();

        // delete_by_query should not fail with routing_missing_exception when request routing is provided
        XContentBuilder deleteByQuery = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("query")
            .startObject("bool")
            .startArray("must")
            .startObject()
            .startObject("term")
            .field("company", routing)
            .endObject()
            .endObject()
            .startObject()
            .startObject("term")
            .field("metadata.topicType", "article")
            .endObject()
            .endObject()
            .endArray()
            .endObject()
            .endObject()
            .endObject();

        Request deleteRequest = new Request("POST", "/" + indexName + "/_delete_by_query");
        deleteRequest.addParameter("routing", routing);
        deleteRequest.addParameter("refresh", "true");
        deleteRequest.addParameter("conflicts", "proceed");
        deleteRequest.setJsonEntity(deleteByQuery.toString());
        Map<String, Object> deleteResponse = entityAsMap(client().performRequest(deleteRequest));
        assertTrue("Expected delete_by_query to have no failures", ((List<?>) deleteResponse.get("failures")).isEmpty());
        assertEquals(1, ((Number) deleteResponse.get("deleted")).intValue());

        // Re-index child and ensure update_by_query also succeeds with required routing
        addKnnDoc(indexName, "course-1_chunk_0", childDoc.toString(), routing);
        refreshAllIndices();

        XContentBuilder updateByQuery = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("script")
            .field("lang", "painless")
            .field("source", "ctx._source.metadata.topicType = params.v")
            .startObject("params")
            .field("v", "updated")
            .endObject()
            .endObject()
            .startObject("query")
            .startObject("bool")
            .startArray("must")
            .startObject()
            .startObject("term")
            .field("company", routing)
            .endObject()
            .endObject()
            .startObject()
            .startObject("term")
            .field("metadata.topicType", "article")
            .endObject()
            .endObject()
            .endArray()
            .endObject()
            .endObject()
            .endObject();

        Request updateRequest = new Request("POST", "/" + indexName + "/_update_by_query");
        updateRequest.addParameter("routing", routing);
        updateRequest.addParameter("refresh", "true");
        updateRequest.addParameter("conflicts", "proceed");
        updateRequest.setJsonEntity(updateByQuery.toString());
        Map<String, Object> updateResponse = entityAsMap(client().performRequest(updateRequest));
        assertTrue("Expected update_by_query to have no failures", ((List<?>) updateResponse.get("failures")).isEmpty());
        assertEquals(1, ((Number) updateResponse.get("updated")).intValue());

        Map<String, Object> updatedDoc = getKnnDoc(indexName, "course-1_chunk_0", routing);
        Map<String, Object> updatedMetadata = (Map<String, Object>) updatedDoc.get("metadata");
        assertEquals("updated", updatedMetadata.get("topicType"));
    }

    @SneakyThrows
    @ExpectRemoteBuildValidation
    public void testObjectField() {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getObjectIndexContexts("derivedit", true);
        testDerivedSourceE2E(indexConfigContexts);
    }

    @SneakyThrows
    @ExpectRemoteBuildValidation
    public void testNestedField() {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getNestedIndexContexts("derivedit", true);
        testDerivedSourceE2E(indexConfigContexts);
    }

    @SneakyThrows
    public void testNestedFieldWithCore() {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getNestedIndexContexts("derivedit", true, true);
        expectThrows(
            ResponseException.class,
            () -> createKnnIndex(
                indexConfigContexts.get(0).indexName,
                indexConfigContexts.get(0).getSettings(),
                indexConfigContexts.get(0).getMapping()
            )
        );
    }

    @SneakyThrows
    @ExpectRemoteBuildValidation
    public void testDerivedSource_whenSegrepLocal_thenDisabled() {
        // Set the data type input for float fields as byte. If derived source gets enabled, the original and derived
        // wont match because original will have source like [0, 1, 2] and derived will have [0.0, 1.0, 2.0]
        final List<Pair<String, Boolean>> indexPrefixToEnabled = List.of(
            new Pair<>("original-enable-", true),
            new Pair<>("original-disable-", false)
        );
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = new ArrayList<>();
        long consistentRandomSeed = random().nextLong();
        for (Pair<String, Boolean> index : indexPrefixToEnabled) {
            Random random = new Random(consistentRandomSeed);
            DerivedSourceUtils.IndexConfigContext indexConfigContext = DerivedSourceUtils.IndexConfigContext.builder()
                .indexName(getIndexName("deriveit", index.getFirst(), false))
                .derivedEnabled(index.getSecond())
                .random(random)
                .settings(index.getSecond() ? DERIVED_ENABLED_WITH_SEGREP_SETTINGS : null)
                .fields(
                    List.of(
                        DerivedSourceUtils.NestedFieldContext.builder()
                            .fieldPath("nested_1")
                            .children(
                                List.of(
                                    DerivedSourceUtils.KNNVectorFieldTypeContext.builder()
                                        .fieldPath("nested_1.test_vector")
                                        .dimension(TEST_DIMENSION)
                                        .valueSupplier(randomVectorSupplier(random, TEST_DIMENSION, VectorDataType.BYTE))
                                        .build()
                                )
                            )
                            .build(),
                        DerivedSourceUtils.NestedFieldContext.builder()
                            .fieldPath("nested_2")
                            .children(
                                List.of(
                                    DerivedSourceUtils.TextFieldType.builder().fieldPath("nested_2.test-text").build(),
                                    DerivedSourceUtils.KNNVectorFieldTypeContext.builder()
                                        .fieldPath("nested_2.test_vector")
                                        .dimension(TEST_DIMENSION)
                                        .valueSupplier(randomVectorSupplier(random, TEST_DIMENSION, VectorDataType.BYTE))
                                        .build(),
                                    DerivedSourceUtils.NestedFieldContext.builder()
                                        .fieldPath("nested_2.nested_3")
                                        .children(
                                            List.of(
                                                DerivedSourceUtils.KNNVectorFieldTypeContext.builder()
                                                    .fieldPath("nested_2.nested_3.test_vector")
                                                    .dimension(TEST_DIMENSION)
                                                    .valueSupplier(randomVectorSupplier(random, TEST_DIMENSION, VectorDataType.BYTE))
                                                    .build(),
                                                DerivedSourceUtils.IntFieldType.builder().fieldPath("nested_2.nested_3.test-int").build()
                                            )
                                        )
                                        .build()
                                )
                            )
                            .build(),
                        DerivedSourceUtils.KNNVectorFieldTypeContext.builder()
                            .dimension(TEST_DIMENSION)
                            .valueSupplier(randomVectorSupplier(random, TEST_DIMENSION, VectorDataType.BYTE))
                            .fieldPath("test_vector")
                            .build(),
                        DerivedSourceUtils.TextFieldType.builder().fieldPath("test-text").build(),
                        DerivedSourceUtils.IntFieldType.builder().fieldPath("test-int").build()
                    )
                )
                .build();
            indexConfigContext.init();
            indexConfigContexts.add(indexConfigContext);
        }

        prepareOriginalIndices(indexConfigContexts);
    }

    /**
     * Tests that kNN handles bad documents the same when derived source is enabled and disabled.
     * @throws java.io.IOException
     */
    public void testDerivedSource_HandlesInvalidDocuments() throws IOException {
        List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts = getCustomAnalyzerIndexContexts("derivedit", true, true);

        assertTrue(1 < indexConfigContexts.size());
        DerivedSourceUtils.IndexConfigContext derivedSourceEnabledContext = indexConfigContexts.get(0);
        DerivedSourceUtils.IndexConfigContext derivedSourceDisabledContext = indexConfigContexts.get(1);
        createKnnIndex(
            derivedSourceEnabledContext.indexName,
            derivedSourceEnabledContext.getSettings(),
            derivedSourceEnabledContext.getMapping()
        );
        createKnnIndex(
            derivedSourceDisabledContext.indexName,
            derivedSourceDisabledContext.getSettings(),
            derivedSourceDisabledContext.getMapping()
        );
        for (int i = 0; i < derivedSourceDisabledContext.docCount; i++) {
            String doc1 = derivedSourceEnabledContext.buildDoc();
            String doc2 = derivedSourceDisabledContext.buildDoc();
            assertEquals(doc1, doc2);
            boolean dsEnabledException = false;
            boolean dsDisabledException = false;
            try {
                addKnnDoc(derivedSourceEnabledContext.getIndexName(), String.valueOf(i + 1), doc1);
            } catch (ResponseException e) {
                assertTrue(e.getMessage().contains("number_format_exception"));
                dsEnabledException = true;
            }
            try {
                addKnnDoc(derivedSourceDisabledContext.getIndexName(), String.valueOf(i + 1), doc2);
            } catch (ResponseException e) {
                assertTrue(e.getMessage().contains("number_format_exception"));
                dsDisabledException = true;
            }
            assertEquals(dsEnabledException, dsDisabledException);
        }
    }

    private void testMetaFields(List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts) {
        List<String> metaFields = List.of(ROUTING_FIELD, "_id", "_score");

        assertEquals("Expected 6 index contexts for meta fields test", 6, indexConfigContexts.size());
        prepareOriginalIndices(indexConfigContexts);

        List<Object> searchResults = testSearch(indexConfigContexts);
        assertFalse("Search results should not be empty", searchResults.isEmpty());

        for (int i = 0; i < searchResults.size(); i++) {
            Object searchResult = searchResults.get(i);
            assertNotNull("Search result at index " + i + " should not be null", searchResult);

            Map<String, Object> hits = (Map<String, Object>) searchResult;
            for (String metaField : metaFields) {
                assertTrue(
                    String.format(Locale.ROOT, "Missing meta field '%s' in search result %d", metaField, i),
                    hits.containsKey(metaField)
                );
                assertNotNull(
                    String.format(Locale.ROOT, "Meta field '%s' value should not be null in search result %d", metaField, i),
                    hits.get(metaField)
                );
            }
        }
    }

    /**
     * Tests that bulk indexing with dynamic templates works correctly when derived source is enabled.
     * This is a regression test for https://github.com/opensearch-project/k-NN/issues/3012
     *
     * The bug: When bulk indexing documents with dynamic templates that create different field
     * mappings per document, only the
     * first document's vector was correctly reconstructed. Subsequent documents returned the
     * mask value (1) instead of the actual vector.
     *
     * Root cause: Segment attributes were written at segment creation time (in fieldsWriter()),
     * when only the first document's dynamic mapping existed. The fix moves attribute writing
     * to finish(), when all documents have been parsed and all mappings exist.
     */
    @SneakyThrows
    public void testDerivedSource_withDynamicTemplates_andBulkIndexing() {
        String indexName = "test-derived-dynamic-template";
        int dimension = 3;

        Settings settings = Settings.builder()
            .put("number_of_shards", 1)
            .put("number_of_replicas", 0)
            .put("index.knn", true)
            .put("index.knn.derived_source.enabled", true)
            .build();

        XContentBuilder mappingsBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startArray("dynamic_templates")
            .startObject()
            .startObject("knn_vector_template")
            .field("path_match", "similar_products_vector.*.clip_vit_base_patch32")
            .startObject("mapping")
            .field("type", "knn_vector")
            .field("dimension", dimension);
        addCompressionMappingFields(mappingsBuilder);
        mappingsBuilder.startObject("method")
            .field("engine", "faiss")
            .field("space_type", "l2")
            .field("name", "hnsw")
            .endObject()
            .endObject()
            .endObject()
            .endObject()
            .endArray()
            .endObject();

        createKnnIndex(indexName, settings, mappingsBuilder.toString());

        StringBuilder bulkRequestBody = new StringBuilder();

        bulkRequestBody.append("{\"index\": {\"_index\": \"").append(indexName).append("\", \"_id\": \"doc1\"}}\n");
        bulkRequestBody.append("{\"similar_products_vector\": {\"key_1001\": {\"clip_vit_base_patch32\": [1.0, 1.0, 1.0]}}}\n");

        bulkRequestBody.append("{\"index\": {\"_index\": \"").append(indexName).append("\", \"_id\": \"doc2\"}}\n");
        bulkRequestBody.append("{\"similar_products_vector\": {\"key_1002\": {\"clip_vit_base_patch32\": [2.0, 2.0, 2.0]}}}\n");

        bulkRequestBody.append("{\"index\": {\"_index\": \"").append(indexName).append("\", \"_id\": \"doc3\"}}\n");
        bulkRequestBody.append("{\"similar_products_vector\": {\"key_1003\": {\"clip_vit_base_patch32\": [3.0, 3.0, 3.0]}}}\n");

        Request bulkRequest = new Request("POST", "/_bulk");
        bulkRequest.setJsonEntity(bulkRequestBody.toString());
        Response bulkResponse = client().performRequest(bulkRequest);
        assertEquals(RestStatus.OK.getStatus(), bulkResponse.getStatusLine().getStatusCode());

        refreshIndex(indexName);

        Map<String, Object> doc1Source = getKnnDoc(indexName, "doc1");
        Map<String, Object> doc2Source = getKnnDoc(indexName, "doc2");
        Map<String, Object> doc3Source = getKnnDoc(indexName, "doc3");

        List<Float> retrievedVector1 = extractVector(doc1Source, "similar_products_vector", "key_1001", "clip_vit_base_patch32");
        List<Float> retrievedVector2 = extractVector(doc2Source, "similar_products_vector", "key_1002", "clip_vit_base_patch32");
        List<Float> retrievedVector3 = extractVector(doc3Source, "similar_products_vector", "key_1003", "clip_vit_base_patch32");

        assertNotNull("Vector 1 should not be null - got mask value instead of array", retrievedVector1);
        assertNotNull("Vector 2 should not be null - got mask value instead of array", retrievedVector2);
        assertNotNull("Vector 3 should not be null - got mask value instead of array", retrievedVector3);

        assertEquals("Vector 1 should have correct dimension", dimension, retrievedVector1.size());
        assertEquals("Vector 2 should have correct dimension", dimension, retrievedVector2.size());
        assertEquals("Vector 3 should have correct dimension", dimension, retrievedVector3.size());

        deleteKNNIndex(indexName);
    }

    @SneakyThrows
    public void testDerivedSource_withMixedCaseObjectVectorField() {
        String indexName = getIndexName("derived-source", "mixed-case", false);
        int dimension = 3;

        Settings settings = Settings.builder()
            .put("number_of_shards", 1)
            .put("number_of_replicas", 0)
            .put("index.knn", true)
            .put("index.knn.derived_source.enabled", true)
            .build();

        XContentBuilder mappingBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject("vectorSearch")
            .startObject(KNNConstants.PROPERTIES)
            .startObject("nameVector")
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingBuilder);
        mappingBuilder.startObject("method")
            .field("engine", "lucene")
            .field("space_type", "l2")
            .field("name", "hnsw")
            .endObject()
            .endObject()
            .endObject()
            .endObject()
            .endObject()
            .endObject();

        createKnnIndex(indexName, settings, mappingBuilder.toString());

        XContentBuilder docBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("vectorSearch")
            .array("nameVector", 1.0f, 2.0f, 3.0f)
            .endObject()
            .endObject();

        addKnnDoc(indexName, "1", docBuilder.toString());
        refreshIndex(indexName);

        List<?> retrievedVector = extractVector(getKnnDoc(indexName, "1"), "vectorSearch", "nameVector");

        assertNotNull("Mixed-case vector field should be reconstructed instead of returning the mask value", retrievedVector);
        assertEquals(dimension, retrievedVector.size());
        assertEquals(1.0f, ((Number) retrievedVector.get(0)).floatValue(), 0.0f);
        assertEquals(2.0f, ((Number) retrievedVector.get(1)).floatValue(), 0.0f);
        assertEquals(3.0f, ((Number) retrievedVector.get(2)).floatValue(), 0.0f);

        deleteKNNIndex(indexName);
    }

    /**
     * Single method for running end to end tests for different index configurations for derived source. In general,
     * flow of operations are
     *
     * @param indexConfigContexts {@link DerivedSourceUtils.IndexConfigContext}
     */
    @SneakyThrows
    private void testDerivedSourceE2E(List<DerivedSourceUtils.IndexConfigContext> indexConfigContexts) {
        assertEquals(6, indexConfigContexts.size());

        // Prepare the indices by creating them and ingesting data into them
        prepareOriginalIndices(indexConfigContexts);

        // Merging
        testMerging(indexConfigContexts);

        // Update. Skipping update tests for nested docs for now. Will add in the future.
        testUpdate(indexConfigContexts);

        // Delete
        testDelete(indexConfigContexts);

        // Search
        testSearch(indexConfigContexts);

        // Reindex
        testReindex(indexConfigContexts);

        // Snapshot restore
        testSnapshotRestore(
            repository,
            snapshot + getTestName().toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9-]", ""),
            indexConfigContexts
        );
    }

    @SneakyThrows
    public void testDefaultSetting() {
        String indexName = getIndexName("defaults", "test", false);
        String fieldName = "test";
        String indexNameDisabled = "disabled";
        int dimension = 16;
        XContentBuilder builder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("properties")
            .startObject(fieldName)
            .field("type", "knn_vector")
            .field("dimension", dimension);
        addCompressionMappingFields(builder);
        builder.endObject().endObject().endObject();
        String mapping = builder.toString();
        createKnnIndex(indexName, mapping);
        validateDerivedSetting(indexName, true);
        createIndex(indexNameDisabled, Settings.builder().build());
        validateDerivedSetting(indexNameDisabled, false);
    }

    @SneakyThrows
    public void testBlockSettingIfKNNFalse() {
        String indexName = getIndexName("setting-blocked", "test", false);
        String fieldName = "test";
        int dimension = 16;
        XContentBuilder builder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("properties")
            .startObject(fieldName)
            .field("type", "knn_vector")
            .field("dimension", dimension);
        addCompressionMappingFields(builder);
        builder.endObject().endObject().endObject();
        String mapping = builder.toString();
        expectThrows(
            ResponseException.class,
            () -> createKnnIndex(
                indexName,
                Settings.builder().put("index.knn", false).put("index.knn.derived_source.enabled", true).build(),
                mapping
            )
        );

        expectThrows(
            ResponseException.class,
            () -> createKnnIndex(indexName, Settings.builder().put("index.knn.derived_source.enabled", true).build(), mapping)
        );
    }

    @SneakyThrows
    public void testSourceFiltering_withVariousIncludeExcludeCombinations() {
        String indexName = getIndexName("source-filtering", "combinations", false);
        String VECTOR_FIELD_1 = "test_vector";
        String VECTOR_FIELD_2 = "temp_vector";
        String VECTOR_FIELD_3 = "user_vector";
        String TEXT_FIELD = "description";
        int DIMENSION = 3;

        // Create index with multiple vector fields and a text field
        XContentBuilder mappingBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject(VECTOR_FIELD_1)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(KNNConstants.DIMENSION, DIMENSION);
        addCompressionMappingFields(mappingBuilder);
        mappingBuilder.endObject()
            .startObject(VECTOR_FIELD_2)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(KNNConstants.DIMENSION, DIMENSION);
        addCompressionMappingFields(mappingBuilder);
        mappingBuilder.endObject()
            .startObject(VECTOR_FIELD_3)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(KNNConstants.DIMENSION, DIMENSION);
        addCompressionMappingFields(mappingBuilder);
        mappingBuilder.endObject().startObject(TEXT_FIELD).field(KNNConstants.TYPE, "text").endObject().endObject().endObject();

        createKnnIndex(
            indexName,
            Settings.builder().put("index.knn", true).put("index.knn.derived_source.enabled", true).build(),
            mappingBuilder.toString()
        );

        // Index a document with all fields
        XContentBuilder docBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .array(VECTOR_FIELD_1, 1.0f, 2.0f, 3.0f)
            .array(VECTOR_FIELD_2, 4.0f, 5.0f, 6.0f)
            .array(VECTOR_FIELD_3, 7.0f, 8.0f, 9.0f)
            .field(TEXT_FIELD, "test description")
            .endObject();
        addKnnDoc(indexName, "1", docBuilder.toString());

        refreshIndex(indexName);

        // Test 1: No filtering - all fields returned
        assertSourceFiltering(
            indexName,
            null,  // includes
            null,  // excludes
            new String[] { VECTOR_FIELD_1, VECTOR_FIELD_2, VECTOR_FIELD_3, TEXT_FIELD },  // expected present
            new String[] {}  // expected absent
        );

        // Test 2: Only includes - only specified fields returned
        assertSourceFiltering(
            indexName,
            new String[] { VECTOR_FIELD_1, TEXT_FIELD },
            null,
            new String[] { VECTOR_FIELD_1, TEXT_FIELD },
            new String[] { VECTOR_FIELD_2, VECTOR_FIELD_3 }
        );

        // Test 3: Only excludes - all except specified fields returned
        assertSourceFiltering(
            indexName,
            null,
            new String[] { VECTOR_FIELD_1 },
            new String[] { VECTOR_FIELD_2, VECTOR_FIELD_3, TEXT_FIELD },
            new String[] { VECTOR_FIELD_1 }
        );

        // Test 4: Both includes and excludes - throws IllegalArgumentException because vector field cannot be in both includes and excludes
        ResponseException ex = expectThrows(
            ResponseException.class,
            () -> searchWithSourceIncludesExcludes(
                indexName,
                new String[] { VECTOR_FIELD_1, VECTOR_FIELD_2, TEXT_FIELD },
                new String[] { VECTOR_FIELD_2 }
            )
        );
        assertThat(
            ex.getMessage(),
            containsString("The same entry [" + VECTOR_FIELD_2 + "] cannot be both included and excluded in _source.")
        );

        // Test 5: Wildcard includes - only matching fields returned
        assertSourceFiltering(
            indexName,
            new String[] { "t*" },  // matches test_vector, temp_vector
            null,
            new String[] { VECTOR_FIELD_1, VECTOR_FIELD_2 },
            new String[] { VECTOR_FIELD_3, TEXT_FIELD }
        );

        // Test 6: Wildcard excludes - all except matching fields returned
        assertSourceFiltering(
            indexName,
            null,
            new String[] { "t*" },  // excludes test_vector, temp_vector
            new String[] { VECTOR_FIELD_3, TEXT_FIELD },
            new String[] { VECTOR_FIELD_1, VECTOR_FIELD_2 }
        );

        // Test 7: Wildcard includes with specific excludes
        assertSourceFiltering(
            indexName,
            new String[] { "t*", VECTOR_FIELD_3 },  // includes test_vector, temp_vector, user_vector
            new String[] { VECTOR_FIELD_1 },  // excludes test_vector
            new String[] { VECTOR_FIELD_2, VECTOR_FIELD_3 },
            new String[] { VECTOR_FIELD_1, TEXT_FIELD }
        );

        // Test 8: Empty includes array - all fields returned (no filtering)
        assertSourceFiltering(
            indexName,
            new String[] {},
            null,
            new String[] { VECTOR_FIELD_1, VECTOR_FIELD_2, VECTOR_FIELD_3, TEXT_FIELD },
            new String[] {}
        );

        // Test 9: Empty excludes array - all fields returned (no filtering)
        assertSourceFiltering(
            indexName,
            null,
            new String[] {},
            new String[] { VECTOR_FIELD_1, VECTOR_FIELD_2, VECTOR_FIELD_3, TEXT_FIELD },
            new String[] {}
        );
    }

    @SneakyThrows
    public void testDerivedSource_whenParentHasManyNestedDocs_thenReturnsOwnVectors() {
        String indexName = getIndexName("derived-source", "many-nested-docs", false);
        int dimension = 3;
        // More nested docs than the first offset window used to look up the first child of a parent
        int fillerCount = 200;

        Settings settings = Settings.builder()
            .put("number_of_shards", 1)
            .put("number_of_replicas", 0)
            .put("index.knn", true)
            .put("index.knn.derived_source.enabled", true)
            .build();

        XContentBuilder mappingBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject("name")
            .field(KNNConstants.TYPE, "keyword")
            .endObject()
            .startObject("items")
            .field(KNNConstants.TYPE, "nested")
            .startObject(KNNConstants.PROPERTIES)
            .startObject("vec")
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingBuilder);
        mappingBuilder.startObject("method")
            .field("engine", "faiss")
            .field("space_type", "l2")
            .field("name", "hnsw")
            .endObject()
            .endObject()
            .endObject()
            .endObject()
            .startObject("other")
            .field(KNNConstants.TYPE, "nested")
            .startObject(KNNConstants.PROPERTIES)
            .startObject("n")
            .field(KNNConstants.TYPE, "integer")
            .endObject()
            .endObject()
            .endObject()
            .endObject()
            .endObject();

        createKnnIndex(indexName, settings, mappingBuilder.toString());

        XContentBuilder firstDoc = XContentFactory.jsonBuilder()
            .startObject()
            .field("name", "first")
            .startArray("items")
            .startObject()
            .array("vec", 1.0f, 1.0f, 1.0f)
            .endObject()
            .startObject()
            .array("vec", 2.0f, 2.0f, 2.0f)
            .endObject()
            .endArray()
            .endObject();

        XContentBuilder secondDoc = XContentFactory.jsonBuilder()
            .startObject()
            .field("name", "second")
            .startArray("items")
            .startObject()
            .array("vec", 8.0f, 8.0f, 8.0f)
            .endObject()
            .startObject()
            .array("vec", 9.0f, 9.0f, 9.0f)
            .endObject()
            .endArray()
            .startArray("other");
        for (int i = 0; i < fillerCount; i++) {
            secondDoc.startObject().field("n", i).endObject();
        }
        secondDoc.endArray().endObject();

        // Index both docs before refreshing so that they end up in the same segment
        addKnnDoc(indexName, "1", firstDoc.toString());
        addKnnDoc(indexName, "2", secondDoc.toString());
        refreshIndex(indexName);

        assertNestedVectors(getKnnDoc(indexName, "2"), 8.0f, 9.0f);

        // A partial update rebuilds the document from the derived source, so the vectors must survive it
        Request updateRequest = new Request("POST", "/" + indexName + "/_update/2?refresh=true");
        updateRequest.setJsonEntity("{\"doc\": {\"name\": \"second-updated\"}}");
        client().performRequest(updateRequest);

        assertNestedVectors(getKnnDoc(indexName, "2"), 8.0f, 9.0f);
        assertNestedVectors(getKnnDoc(indexName, "1"), 1.0f, 2.0f);

        deleteKNNIndex(indexName);
    }

    @SuppressWarnings("unchecked")
    private void assertNestedVectors(Map<String, Object> source, float... expectedValues) {
        List<Map<String, Object>> items = (List<Map<String, Object>>) source.get("items");
        assertNotNull(items);
        assertEquals(expectedValues.length, items.size());
        for (int i = 0; i < expectedValues.length; i++) {
            List<?> vector = (List<?>) items.get(i).get("vec");
            assertNotNull(vector);
            for (Object value : vector) {
                assertEquals(expectedValues[i], ((Number) value).floatValue(), 0.0f);
            }
        }
    }

    @SuppressWarnings("unchecked")
    private List<Float> extractVector(Map<String, Object> source, String... path) {
        Object current = source;
        for (String key : path) {
            if (current instanceof Map) {
                current = ((Map<String, Object>) current).get(key);
            } else {
                return null;
            }
        }
        if (current instanceof List) {
            return (List<Float>) current;
        }
        return null;
    }

    @SneakyThrows
    public void testDerivedSource_withMappingLevelSourceFiltering() {
        String VECTOR_FIELD_1 = "included_vector";
        String VECTOR_FIELD_2 = "excluded_vector";
        String TEXT_FIELD = "title";
        int dimension = 3;

        // Test 1: Index with _source.includes - only included_vector should be in source
        String indexWithIncludes = getIndexName("source-mapping", "includes", false);
        XContentBuilder mappingWithIncludes = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("_source")
            .array("includes", VECTOR_FIELD_1, TEXT_FIELD)
            .endObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject(VECTOR_FIELD_1)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithIncludes);
        mappingWithIncludes.endObject()
            .startObject(VECTOR_FIELD_2)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithIncludes);
        mappingWithIncludes.endObject().startObject(TEXT_FIELD).field(KNNConstants.TYPE, "text").endObject().endObject().endObject();

        createKnnIndex(
            indexWithIncludes,
            Settings.builder().put("index.knn", true).put("index.knn.derived_source.enabled", true).build(),
            mappingWithIncludes.toString()
        );

        XContentBuilder docBuilder1 = XContentFactory.jsonBuilder()
            .startObject()
            .array(VECTOR_FIELD_1, 1.0f, 2.0f, 3.0f)
            .array(VECTOR_FIELD_2, 4.0f, 5.0f, 6.0f)
            .field(TEXT_FIELD, "test document")
            .endObject();
        addKnnDoc(indexWithIncludes, "1", docBuilder1.toString());
        refreshIndex(indexWithIncludes);

        // Verify - included_vector should be present (derived), excluded_vector should be absent
        assertMappingLevelSourceFiltering(indexWithIncludes, new String[] { VECTOR_FIELD_1, TEXT_FIELD }, new String[] { VECTOR_FIELD_2 });

        // Test 2: Index with _source.excludes - excluded_vector should not be in source
        String indexWithExcludes = getIndexName("source-mapping", "excludes", false);
        XContentBuilder mappingWithExcludes = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("_source")
            .array("excludes", VECTOR_FIELD_2)
            .endObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject(VECTOR_FIELD_1)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithExcludes);
        mappingWithExcludes.endObject()
            .startObject(VECTOR_FIELD_2)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithExcludes);
        mappingWithExcludes.endObject().startObject(TEXT_FIELD).field(KNNConstants.TYPE, "text").endObject().endObject().endObject();

        createKnnIndex(
            indexWithExcludes,
            Settings.builder().put("index.knn", true).put("index.knn.derived_source.enabled", true).build(),
            mappingWithExcludes.toString()
        );

        XContentBuilder docBuilder2 = XContentFactory.jsonBuilder()
            .startObject()
            .array(VECTOR_FIELD_1, 1.0f, 2.0f, 3.0f)
            .array(VECTOR_FIELD_2, 4.0f, 5.0f, 6.0f)
            .field(TEXT_FIELD, "test document")
            .endObject();
        addKnnDoc(indexWithExcludes, "1", docBuilder2.toString());
        refreshIndex(indexWithExcludes);

        // Verify
        assertMappingLevelSourceFiltering(indexWithExcludes, new String[] { VECTOR_FIELD_1, TEXT_FIELD }, new String[] { VECTOR_FIELD_2 });

        // Test 3: Index with both _source.includes and _source.excludes - excludes override includes
        String indexWithBoth = getIndexName("source-mapping", "both", false);
        XContentBuilder mappingWithBoth = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("_source")
            .array("includes", VECTOR_FIELD_1, VECTOR_FIELD_2, TEXT_FIELD)
            .array("excludes", VECTOR_FIELD_2)
            .endObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject(VECTOR_FIELD_1)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithBoth);
        mappingWithBoth.endObject()
            .startObject(VECTOR_FIELD_2)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithBoth);
        mappingWithBoth.endObject().startObject(TEXT_FIELD).field(KNNConstants.TYPE, "text").endObject().endObject().endObject();

        createKnnIndex(
            indexWithBoth,
            Settings.builder().put("index.knn", true).put("index.knn.derived_source.enabled", true).build(),
            mappingWithBoth.toString()
        );

        XContentBuilder docBuilder3 = XContentFactory.jsonBuilder()
            .startObject()
            .array(VECTOR_FIELD_1, 1.0f, 2.0f, 3.0f)
            .array(VECTOR_FIELD_2, 4.0f, 5.0f, 6.0f)
            .field(TEXT_FIELD, "test document")
            .endObject();
        addKnnDoc(indexWithBoth, "1", docBuilder3.toString());
        refreshIndex(indexWithBoth);

        // Verify - excludes should override includes
        assertMappingLevelSourceFiltering(indexWithBoth, new String[] { VECTOR_FIELD_1, TEXT_FIELD }, new String[] { VECTOR_FIELD_2 });

        // Test 4: Wildcard includes
        String indexWithWildcardIncludes = getIndexName("source-mapping", "wildcard-includes", false);
        XContentBuilder mappingWithWildcardIncludes = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("_source")
            .array("includes", "included_*", TEXT_FIELD)
            .endObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject(VECTOR_FIELD_1)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithWildcardIncludes);
        mappingWithWildcardIncludes.endObject()
            .startObject(VECTOR_FIELD_2)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithWildcardIncludes);
        mappingWithWildcardIncludes.endObject()
            .startObject(TEXT_FIELD)
            .field(KNNConstants.TYPE, "text")
            .endObject()
            .endObject()
            .endObject();

        createKnnIndex(
            indexWithWildcardIncludes,
            Settings.builder().put("index.knn", true).put("index.knn.derived_source.enabled", true).build(),
            mappingWithWildcardIncludes.toString()
        );

        XContentBuilder docBuilder4 = XContentFactory.jsonBuilder()
            .startObject()
            .array(VECTOR_FIELD_1, 1.0f, 2.0f, 3.0f)
            .array(VECTOR_FIELD_2, 4.0f, 5.0f, 6.0f)
            .field(TEXT_FIELD, "test document")
            .endObject();
        addKnnDoc(indexWithWildcardIncludes, "1", docBuilder4.toString());
        refreshIndex(indexWithWildcardIncludes);

        // Verify - only included_vector matches wildcard
        assertMappingLevelSourceFiltering(
            indexWithWildcardIncludes,
            new String[] { VECTOR_FIELD_1, TEXT_FIELD },
            new String[] { VECTOR_FIELD_2 }
        );

        // Test 5: Wildcard excludes
        String indexWithWildcardExcludes = getIndexName("source-mapping", "wildcard-excludes", false);
        XContentBuilder mappingWithWildcardExcludes = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("_source")
            .array("excludes", "excluded_*")
            .endObject()
            .startObject(KNNConstants.PROPERTIES)
            .startObject(VECTOR_FIELD_1)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithWildcardExcludes);
        mappingWithWildcardExcludes.endObject()
            .startObject(VECTOR_FIELD_2)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mappingWithWildcardExcludes);
        mappingWithWildcardExcludes.endObject()
            .startObject(TEXT_FIELD)
            .field(KNNConstants.TYPE, "text")
            .endObject()
            .endObject()
            .endObject();

        createKnnIndex(
            indexWithWildcardExcludes,
            Settings.builder().put("index.knn", true).put("index.knn.derived_source.enabled", true).build(),
            mappingWithWildcardExcludes.toString()
        );

        XContentBuilder docBuilder5 = XContentFactory.jsonBuilder()
            .startObject()
            .array(VECTOR_FIELD_1, 1.0f, 2.0f, 3.0f)
            .array(VECTOR_FIELD_2, 4.0f, 5.0f, 6.0f)
            .field(TEXT_FIELD, "test document")
            .endObject();
        addKnnDoc(indexWithWildcardExcludes, "1", docBuilder5.toString());
        refreshIndex(indexWithWildcardExcludes);

        // Verify - excluded_vector matches wildcard
        assertMappingLevelSourceFiltering(
            indexWithWildcardExcludes,
            new String[] { VECTOR_FIELD_1, TEXT_FIELD },
            new String[] { VECTOR_FIELD_2 }
        );
    }

    /**
     * Regression test for https://github.com/opensearch-project/k-NN/issues/3316.
     *
     * When derived source is enabled AND the mapping filters _source (e.g. _source.excludes on an
     * unrelated field), a segment merge used to re-inject the vector back into the stored _source,
     * durably bloating the merged segment. This verifies that after a force-merge:
     *   - a derived-source index that excludes an unrelated keyword field stays roughly the size of
     *     the equivalent derived-source index with no exclude (i.e. the vector is NOT re-injected), and
     *   - it is meaningfully smaller than the same index with derived source disabled (where the full
     *     vector really is stored in _source), and
     *   - search still returns the full reconstructed vector and omits the excluded field.
     */
    @SneakyThrows
    public void testDerivedSource_withSourceExclude_doesNotAddVectorsInSourceOnMerge() {
        String vectorField = "test_vector";
        String excludedKeywordField = "label";
        int dimension = 128;
        int docCount = 500;

        String derivedExclude = getIndexName("source-exclude-merge", "derived-exclude", false);
        String nonDerivedExclude = getIndexName("source-exclude-merge", "nonderived-exclude", false);
        String derivedNoExclude = getIndexName("source-exclude-merge", "derived-noexclude", false);

        createSourceExcludeIndex(derivedExclude, vectorField, excludedKeywordField, dimension, true, true);
        createSourceExcludeIndex(nonDerivedExclude, vectorField, excludedKeywordField, dimension, false, true);
        createSourceExcludeIndex(derivedNoExclude, vectorField, excludedKeywordField, dimension, true, false);

        // Index the same docs into each index, refreshing in batches so multiple segments are created.
        Random random = new Random(1234);
        for (int i = 1; i <= docCount; i++) {
            float[] vector = new float[dimension];
            for (int d = 0; d < dimension; d++) {
                vector[d] = random.nextFloat();
            }
            String docId = String.valueOf(i);
            String doc = XContentFactory.jsonBuilder()
                .startObject()
                .field(vectorField, vector)
                .field(excludedKeywordField, "label-" + i)
                .endObject()
                .toString();
            addKnnDoc(derivedExclude, docId, doc);
            addKnnDoc(nonDerivedExclude, docId, doc);
            addKnnDoc(derivedNoExclude, docId, doc);
            if (i % 100 == 0) {
                refreshIndex(derivedExclude);
                refreshIndex(nonDerivedExclude);
                refreshIndex(derivedNoExclude);
            }
        }

        forceMergeKnnIndex(derivedExclude, 1);
        forceMergeKnnIndex(nonDerivedExclude, 1);
        forceMergeKnnIndex(derivedNoExclude, 1);

        // Correctness (the #2472 guard): a search fetching 10+ adjacent documents still reconstructs
        // the full vector into _source, and the excluded field is absent.
        assertVectorPresentAndFieldExcluded(derivedExclude, vectorField, excludedKeywordField, dimension, 20);

        // kNN search must return identical top-k results across all three indices - the fix must not
        // change what the vector index returns, only what is stored in _source.
        float[] queryVector = new float[dimension];
        Random queryRandom = new Random(4321);
        for (int d = 0; d < dimension; d++) {
            queryVector[d] = queryRandom.nextFloat();
        }
        int k = 10;
        List<String> derivedExcludeIds = knnSearchDocIds(derivedExclude, vectorField, queryVector, k);
        List<String> nonDerivedExcludeIds = knnSearchDocIds(nonDerivedExclude, vectorField, queryVector, k);
        List<String> derivedNoExcludeIds = knnSearchDocIds(derivedNoExclude, vectorField, queryVector, k);

        assertEquals("Expected k results from derived+exclude index", k, derivedExcludeIds.size());
        assertEquals(
            "derived+exclude and non-derived+exclude indices should return the same top-k docs",
            nonDerivedExcludeIds,
            derivedExcludeIds
        );
        assertEquals(
            "derived+exclude and derived+no-exclude indices should return the same top-k docs",
            derivedNoExcludeIds,
            derivedExcludeIds
        );

        // Size assertions are only meaningful in exhaustive mode; mirror the existing size checks.
        if (isExhaustive()) {
            int derivedExcludeSize = indexSizeInBytes(derivedExclude);
            int nonDerivedExcludeSize = indexSizeInBytes(nonDerivedExclude);
            int derivedNoExcludeSize = indexSizeInBytes(derivedNoExclude);

            // The bug's signature: with the fix, the derived+exclude index must stay well below the
            // non-derived index (which really stores the full vector in _source).
            assertTrue(
                String.format(
                    Locale.ROOT,
                    "derived+exclude index (%d bytes) should be smaller than non-derived+exclude index (%d bytes)",
                    derivedExcludeSize,
                    nonDerivedExcludeSize
                ),
                derivedExcludeSize < nonDerivedExcludeSize
            );

            // Excluding an unrelated field should not inflate the derived index relative to the
            // no-exclude baseline. Allow modest overhead (recovery source is out of scope here) but
            // it must be far below the full-vector size.
            assertTrue(
                String.format(
                    Locale.ROOT,
                    "derived+exclude index (%d bytes) should stay close to derived+no-exclude baseline (%d bytes),"
                        + " not bloat toward the non-derived size (%d bytes)",
                    derivedExcludeSize,
                    derivedNoExcludeSize,
                    nonDerivedExcludeSize
                ),
                derivedExcludeSize < derivedNoExcludeSize + (nonDerivedExcludeSize - derivedNoExcludeSize) / 2
            );
        }
    }

    @SneakyThrows
    @SuppressWarnings("unchecked")
    private void assertVectorPresentAndFieldExcluded(String indexName, String vectorField, String excludedField, int dimension, int size) {
        XContentBuilder searchBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .field("size", size)
            .startObject("query")
            .startObject("match_all")
            .endObject()
            .endObject()
            .endObject();

        Request searchRequest = new Request("POST", "/" + indexName + "/_search");
        searchRequest.setJsonEntity(searchBuilder.toString());
        Response response = client().performRequest(searchRequest);

        Map<String, Object> responseMap = entityAsMap(response);
        Map<String, Object> hits = (Map<String, Object>) responseMap.get("hits");
        List<Map<String, Object>> hitsList = (List<Map<String, Object>>) hits.get("hits");

        assertTrue("Expected at least 10 hits to exercise the sequential fetch path", hitsList.size() >= 10);
        for (Map<String, Object> hit : hitsList) {
            Map<String, Object> source = (Map<String, Object>) hit.get("_source");
            assertTrue(
                String.format(Locale.ROOT, "Vector field '%s' should be reconstructed into _source", vectorField),
                source.containsKey(vectorField)
            );
            assertEquals(
                String.format(Locale.ROOT, "Reconstructed vector '%s' should have full dimension", vectorField),
                dimension,
                ((List<Object>) source.get(vectorField)).size()
            );
            assertFalse(
                String.format(Locale.ROOT, "Excluded field '%s' should be absent from _source", excludedField),
                source.containsKey(excludedField)
            );
        }
    }

    @SneakyThrows
    @SuppressWarnings("unchecked")
    private List<String> knnSearchDocIds(String indexName, String vectorField, float[] queryVector, int k) {
        XContentBuilder queryBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("query")
            .startObject("knn")
            .startObject(vectorField)
            .field("vector", queryVector)
            .field("k", k)
            .endObject()
            .endObject()
            .endObject()
            .endObject();

        Response response = searchKNNIndex(indexName, queryBuilder, k);
        List<Object> hits = parseSearchResponseHits(EntityUtils.toString(response.getEntity()));

        List<String> docIds = new ArrayList<>();
        for (Object hit : hits) {
            docIds.add((String) ((Map<String, Object>) hit).get("_id"));
        }
        return docIds;
    }

    @SneakyThrows
    private void createSourceExcludeIndex(
        String indexName,
        String vectorField,
        String excludedKeywordField,
        int dimension,
        boolean derivedSourceEnabled,
        boolean withExclude
    ) {
        XContentBuilder mapping = XContentFactory.jsonBuilder().startObject();
        if (withExclude) {
            mapping.startObject("_source").array("excludes", excludedKeywordField).endObject();
        }
        mapping.startObject(KNNConstants.PROPERTIES)
            .startObject(vectorField)
            .field(KNNConstants.TYPE, KNNConstants.TYPE_KNN_VECTOR)
            .field(DIMENSION, dimension);
        addCompressionMappingFields(mapping);
        mapping.endObject().startObject(excludedKeywordField).field(KNNConstants.TYPE, "keyword").endObject().endObject().endObject();

        createKnnIndex(
            indexName,
            Settings.builder().put("index.knn", true).put("index.knn.derived_source.enabled", derivedSourceEnabled).build(),
            mapping.toString()
        );
    }

    @SneakyThrows
    private void assertMappingLevelSourceFiltering(String indexName, String[] expectedPresent, String[] expectedAbsent) {
        XContentBuilder searchBuilder = XContentFactory.jsonBuilder()
            .startObject()
            .startObject("query")
            .startObject("match_all")
            .endObject()
            .endObject()
            .endObject();

        Request searchRequest = new Request("POST", "/" + indexName + "/_search");
        searchRequest.setJsonEntity(searchBuilder.toString());
        Response response = client().performRequest(searchRequest);

        Map<String, Object> responseMap = entityAsMap(response);
        Map<String, Object> hits = (Map<String, Object>) responseMap.get("hits");
        List<Map<String, Object>> hitsList = (List<Map<String, Object>>) hits.get("hits");

        assertEquals("Expected 1 hit", 1, hitsList.size());
        Map<String, Object> source = (Map<String, Object>) hitsList.get(0).get("_source");

        for (String field : expectedPresent) {
            assertTrue(
                String.format(Locale.ROOT, "Field '%s' should be present in _source for index '%s'", field, indexName),
                source.containsKey(field)
            );
        }

        for (String field : expectedAbsent) {
            assertFalse(
                String.format(Locale.ROOT, "Field '%s' should be absent from _source for index '%s'", field, indexName),
                source.containsKey(field)
            );
        }
    }

}
