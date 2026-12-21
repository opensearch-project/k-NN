/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.query;

import com.google.common.collect.ImmutableMap;
import lombok.SneakyThrows;
import org.apache.lucene.search.ByteVectorSimilarityQuery;
import org.apache.lucene.search.FloatVectorSimilarityQuery;
import org.apache.lucene.search.MatchNoDocsQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.util.VectorUtil;
import org.junit.Before;
import org.mockito.MockedStatic;
import org.opensearch.Version;
import org.opensearch.action.search.SearchRequest;
import org.opensearch.cluster.ClusterModule;
import org.opensearch.cluster.ClusterState;
import org.opensearch.cluster.metadata.IndexMetadata;
import org.opensearch.cluster.metadata.IndexNameExpressionResolver;
import org.opensearch.cluster.metadata.Metadata;
import org.opensearch.cluster.service.ClusterService;
import org.opensearch.common.io.stream.BytesStreamOutput;
import org.opensearch.common.settings.Settings;
import org.opensearch.core.common.io.stream.NamedWriteableAwareStreamInput;
import org.opensearch.core.common.io.stream.NamedWriteableRegistry;
import org.opensearch.core.common.io.stream.StreamInput;
import org.opensearch.core.index.Index;
import org.opensearch.index.IndexSettings;
import org.opensearch.index.mapper.NumberFieldMapper;
import org.opensearch.index.query.BoolQueryBuilder;
import org.opensearch.index.query.MatchAllQueryBuilder;
import org.opensearch.index.query.QueryBuilder;
import org.opensearch.index.query.QueryBuilders;
import org.opensearch.index.query.QueryCoordinatorContext;
import org.opensearch.index.query.QueryRewriteContext;
import org.opensearch.index.query.QueryShardContext;
import org.opensearch.index.query.TermQueryBuilder;
import org.opensearch.index.query.QueryBuilderVisitor;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.engine.qframe.QuantizationConfig;
import org.opensearch.knn.index.mapper.CompressionLevel;
import org.opensearch.knn.index.mapper.KNNMappingConfig;
import org.opensearch.knn.index.mapper.KNNVectorFieldType;
import org.opensearch.knn.index.mapper.Mode;
import org.opensearch.knn.index.query.lucene.LuceneEngineKnnVectorQuery;
import org.opensearch.knn.index.query.nativelib.NativeEngineKnnVectorQuery;
import org.opensearch.knn.index.query.rescore.RescoreContext;
import org.opensearch.knn.index.util.KNNClusterUtil;
import org.opensearch.knn.index.engine.Encoder;
import org.opensearch.knn.index.engine.KNNMethodContext;
import org.opensearch.knn.index.engine.MethodComponentContext;
import org.opensearch.knn.index.engine.ResolvedIndexSpec;
import org.opensearch.knn.index.KNNSettings;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.VectorQueryType;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.query.exactsearch.ExactSearcher;
import org.opensearch.knn.indices.ModelDao;
import org.opensearch.knn.indices.ModelMetadata;
import org.opensearch.knn.indices.ModelState;
import org.opensearch.knn.quantization.enums.ScalarQuantizationType;
import org.opensearch.search.SearchService;
import org.opensearch.search.builder.SearchSourceBuilder;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Collectors;

import static java.util.Collections.emptyMap;
import static org.hamcrest.Matchers.instanceOf;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockStatic;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.opensearch.knn.index.KNNClusterTestUtils.mockClusterService;

public class KNNQueryBuilderTests extends KNNTestCase {

    private static final String FIELD_NAME = "myvector";
    private static final int K = 1;
    private static final int EF_SEARCH = 10;
    private static final Map<String, ?> HNSW_METHOD_PARAMS = Map.of("ef_search", EF_SEARCH);
    private static final Float MAX_DISTANCE = 1.0f;
    private static final Float MIN_SCORE = 0.5f;
    private static final TermQueryBuilder TERM_QUERY = QueryBuilders.termQuery("field", "value");
    private static final float[] QUERY_VECTOR = new float[] { 1.0f, 2.0f, 3.0f, 4.0f };

    @Before
    @Override
    public void setUp() throws Exception {
        super.setUp();

        // Mocked index setting as MemoryOptimizedSearchSupportSpec needs this.
        final ClusterState clusterState = mock(ClusterState.class);
        final Metadata metadata = mock(Metadata.class);
        final IndexMetadata indexMetadata = mock(IndexMetadata.class);
        final Settings settings = mock(Settings.class);
        when(clusterService.state()).thenReturn(clusterState);
        when(clusterState.getMetadata()).thenReturn(metadata);
        when(metadata.index(anyString())).thenReturn(indexMetadata);
        when(indexMetadata.getSettings()).thenReturn(settings);
        when(indexMetadata.getCreationVersion()).thenReturn(Version.CURRENT);

        // Initialize RescoreRadialSearchQuery singleton for tests that trigger radial search on quantized indices
        RescoreRadialSearchQuery.initialize(new ExactSearcher(mock(ModelDao.OpenSearchKNNModelDao.class)));
    }

    public void testInvalidK() {
        float[] queryVector = { 1.0f, 1.0f };

        /**
         * -ve k
         */
        expectThrows(IllegalArgumentException.class, () -> new KNNQueryBuilder(FIELD_NAME, queryVector, -K));

        /**
         * zero k
         */
        expectThrows(IllegalArgumentException.class, () -> new KNNQueryBuilder(FIELD_NAME, queryVector, 0));

        /**
         * k > KNNQueryBuilder.K_MAX
         */
        expectThrows(IllegalArgumentException.class, () -> new KNNQueryBuilder(FIELD_NAME, queryVector, KNNQueryBuilder.K_MAX + K));
    }

    public void testInvalidDistance() {
        float[] queryVector = { 1.0f, 1.0f };
        /**
         * null distance
         */
        expectThrows(
            IllegalArgumentException.class,
            () -> KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(queryVector).maxDistance(null).build()
        );
    }

    public void testInvalidScore() {
        float[] queryVector = { 1.0f, 1.0f };
        /**
         * null min_score
         */
        expectThrows(
            IllegalArgumentException.class,
            () -> KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(queryVector).minScore(null).build()
        );

        /**
         * negative min_score
         */
        expectThrows(
            IllegalArgumentException.class,
            () -> KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(queryVector).minScore(-1.0f).build()
        );

        /**
         * min_score = 0
         */
        expectThrows(
            IllegalArgumentException.class,
            () -> KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(queryVector).minScore(0.0f).build()
        );
    }

    public void testEmptyVector() {
        /**
         * null query vector
         */
        float[] queryVector = null;
        expectThrows(IllegalArgumentException.class, () -> new KNNQueryBuilder(FIELD_NAME, queryVector, K));

        /**
         * empty query vector
         */
        float[] queryVector1 = {};
        expectThrows(IllegalArgumentException.class, () -> new KNNQueryBuilder(FIELD_NAME, queryVector1, K));

        /**
         * null query vector with distance
         */
        float[] queryVector2 = null;
        expectThrows(
            IllegalArgumentException.class,
            () -> KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(queryVector2).maxDistance(MAX_DISTANCE).build()
        );

        /**
         * empty query vector with distance
         */
        float[] queryVector3 = {};
        expectThrows(
            IllegalArgumentException.class,
            () -> KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(queryVector3).maxDistance(MAX_DISTANCE).build()
        );
    }

    @Override
    protected NamedWriteableRegistry writableRegistry() {
        final List<NamedWriteableRegistry.Entry> entries = ClusterModule.getNamedWriteables();
        entries.add(new NamedWriteableRegistry.Entry(QueryBuilder.class, KNNQueryBuilder.NAME, KNNQueryBuilder::new));
        entries.add(new NamedWriteableRegistry.Entry(QueryBuilder.class, TermQueryBuilder.NAME, TermQueryBuilder::new));
        return new NamedWriteableRegistry(entries);
    }

    /**
     * Mocks a KNNVectorFieldType with a permissive default resolved spec (FAISS HNSW, flat encoder,
     * no compression) since the query path requires a non-null spec. Tests exercising spec-driven
     * behavior re-stub {@code getResolvedSpec()} with their own spec.
     */
    private static KNNVectorFieldType mockFieldTypeWithDefaultSpec() {
        KNNVectorFieldType mockFieldType = mock(KNNVectorFieldType.class);
        ResolvedIndexSpec defaultSpec = ResolvedIndexSpec.builder()
            .engine(KNNEngine.FAISS)
            .methodName(org.opensearch.knn.common.KNNConstants.METHOD_HNSW)
            .encoderType(Encoder.EncoderType.FLAT)
            .vectorDataType(VectorDataType.FLOAT)
            .dimension(4)
            .indexVersionCreated(Version.CURRENT)
            .build();
        when(mockFieldType.getResolvedSpec()).thenReturn(defaultSpec);
        return mockFieldType;
    }

    public void testDoToQuery_Normal() {
        // Make query builder with a query vector
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, QUERY_VECTOR, K);

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(getDefaultKNNMethodContext(), 4));
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(QUERY_VECTOR);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // Build a query per shard
        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Do validations
        assertEquals(knnQueryBuilder.getK(), (Integer) query.getK());
        assertEquals(knnQueryBuilder.fieldName(), query.getField());
        assertEquals(knnQueryBuilder.vector(), query.getVector());
        // Since default space type is L2, no transform has been made
        assertEquals(knnQueryBuilder.vector(), query.getOriginalQueryVector());
    }

    @SneakyThrows
    public void testDoToQuery_whenNormal_whenDoRadiusSearch_whenDistanceThreshold_thenSucceed() {
        // Create a query builder with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        // For L2, we don't do vector transformation
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(QUERY_VECTOR);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));

        // Build a query
        FloatVectorSimilarityQuery query = (FloatVectorSimilarityQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Get Lucene similarity as a threshold e.g. distance -> radial threshold
        float resultSimilarity = KNNEngine.LUCENE.distanceToRadialThreshold(MAX_DISTANCE, SpaceType.L2);

        // Validations
        assertTrue(query.toString().contains("resultSimilarity=" + resultSimilarity));
        // traversalSimilarity replaced by decay in Lucene 10.5 - no longer in toString
    }

    @SneakyThrows
    public void testDoToQuery_whenNormal_whenDoRadiusSearch_whenScoreThreshold_thenSucceed() {
        // Create a query builder with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(MIN_SCORE).build();

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        // For L2, we don't do vector transformation
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(QUERY_VECTOR);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // L2, HNSW and Lucene engine
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));

        // Build a query
        FloatVectorSimilarityQuery query = (FloatVectorSimilarityQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validation
        assertTrue(query.toString().contains("resultSimilarity=" + 0.5f));
    }

    @SneakyThrows
    public void testDoToQuery_whenDoRadiusSearch_whenPassNegativeDistance_whenSupportedSpaceType_thenSucceed() {
        float negativeDistance = -1.0f;

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(negativeDistance)
            .build();
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.INNER_PRODUCT, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // After distanceToRadialThreshold, IP distances are negated for Faiss-native space
        assertEquals(-negativeDistance, query.getRadius(), 0);
    }

    public void testDoToQuery_whenDoRadiusSearch_whenPassNegativeDistance_whenUnSupportedSpaceType_thenException() {
        float negativeDistance = -1.0f;

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(negativeDistance)
            .build();
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    @SneakyThrows
    public void testDoToQuery_whenDoRadiusSearch_whenPassScoreMoreThanOne_whenSupportedSpaceType_thenSucceed() {
        float score = 5f;

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(score).build();
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.INNER_PRODUCT, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // For INNER_PRODUCT with score > 1, the correct transformation is: distance = score - 1
        // With score = 5, the expected distance (radius) is 4.0
        assertEquals(score - 1, query.getRadius(), 0);
    }

    public void testDoToQuery_whenDoRadiusSearch_whenPassScoreMoreThanOne_whenUnsupportedSpaceType_thenException() {
        float score = 5f;
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(score).build();
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    @SneakyThrows
    public void testDoToQuery_whenPassNegativeDistance_whenSupportedSpaceType_thenSucceed() {
        float negativeDistance = -1.0f;
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(negativeDistance)
            .build();

        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.INNER_PRODUCT, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // After distanceToRadialThreshold, IP distances are negated for Faiss-native space
        assertEquals(-negativeDistance, query.getRadius(), 0);
    }

    public void testDoToQuery_whenPassNegativeDistance_whenUnSupportedSpaceType_thenException() {
        float negativeDistance = -1.0f;

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(negativeDistance)
            .build();

        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    public void testDoToQuery_whenRescoreOnByteField_thenException() {
        for (KNNEngine engine : new KNNEngine[] { KNNEngine.LUCENE, KNNEngine.FAISS }) {
            KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
                .fieldName(FIELD_NAME)
                .vector(new float[] { 1.0f, 2.0f })
                .k(K)
                .rescoreContext(RescoreContext.getDefault())
                .build();
            QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
            KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
            when(mockQueryShardContext.index()).thenReturn(new Index("dummy", "dummy"));
            when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.BYTE);
            when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
            MethodComponentContext methodComponentContext = new MethodComponentContext(
                org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
                ImmutableMap.of()
            );
            KNNMethodContext knnMethodContext = new KNNMethodContext(engine, SpaceType.L2, methodComponentContext);
            when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 2));

            Exception e = expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
            assertEquals("[knn] rescore is not supported for field [" + FIELD_NAME + "] with data_type [byte]", e.getMessage());
        }
    }

    public void testDoToQuery_whenRadialSearchOnBinaryIndex_thenException() {
        float[] queryVector = { 1.0f };
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(queryVector)
            .maxDistance(MAX_DISTANCE)
            .build();
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.BINARY);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.HAMMING, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 8));
        ResolvedIndexSpec spec = ResolvedIndexSpec.builder()
            .engine(KNNEngine.FAISS)
            .methodName("hnsw")
            .vectorDataType(VectorDataType.BINARY)
            .dimension(8)
            .build();
        when(mockKNNVectorField.getResolvedSpec()).thenReturn(spec);
        Exception e = expectThrows(UnsupportedOperationException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
        assertTrue(e.getMessage().contains("Radial search is not supported"));
    }

    public void testDoToQuery_whenRadialSearchOnUnsupportedQuantizedEncoder_thenException() {
        // Given: a radial search query on a quantized index whose encoder has no rescoring path (PQ)
        float[] queryVector = { 1.0f };
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(queryVector)
            .maxDistance(MAX_DISTANCE)
            .build();

        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext);
        KNNMappingConfig bqMappingConfig = new KNNMappingConfig() {
            @Override
            public Optional<KNNMethodContext> getKnnMethodContext() {
                return Optional.of(knnMethodContext);
            }

            @Override
            public int getDimension() {
                return 1;
            }

            public Mode getMode() {
                return Mode.ON_DISK;
            }

            public QuantizationConfig getQuantizationConfig() {
                return QuantizationConfig.builder().quantizationType(ScalarQuantizationType.ONE_BIT).build();
            }
        };
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(bqMappingConfig);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        ResolvedIndexSpec spec = ResolvedIndexSpec.builder()
            .engine(KNNEngine.FAISS)
            .methodName("hnsw")
            .encoderType(Encoder.EncoderType.PQ)
            .quantizationBits(Encoder.QuantizationBits.FULL_PRECISION)
            .compressionLevel(CompressionLevel.x8)
            .vectorDataType(VectorDataType.FLOAT)
            .dimension(1)
            .build();
        when(mockKNNVectorField.getResolvedSpec()).thenReturn(spec);

        // When/Then: PQ is quantized but not served by the size-bounded rescoring path, so still blocked
        Exception e = expectThrows(UnsupportedOperationException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
        assertTrue(e.getMessage(), e.getMessage().contains("Radial search is not supported for this configuration"));
    }

    // Given: a Faiss index with an SQ compression level radial search still rejects (x4 / 7-bit)
    // When: radial search is attempted
    // Then: UnsupportedOperationException is thrown
    public void testDoToQuery_whenRadialSearchOnUnsupportedCompressionLevel_thenException() {
        float[] queryVector = { 1.0f };
        Index dummyIndex = new Index("dummy", "dummy");
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext);

        // 2-bit (x16) and 4-bit (x8) SQ are now served by the size-bounded rescoring path (#3491),
        // leaving 7-bit (x4) as the only SQ width still rejected for radial search.
        CompressionLevel[] unsupportedLevels = { CompressionLevel.x4 };
        Encoder.QuantizationBits[] unsupportedBits = { Encoder.QuantizationBits.SEVEN };
        for (int i = 0; i < unsupportedLevels.length; i++) {
            CompressionLevel level = unsupportedLevels[i];
            KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
                .fieldName(FIELD_NAME)
                .vector(queryVector)
                .maxDistance(MAX_DISTANCE)
                .build();

            QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
            KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
            when(mockQueryShardContext.index()).thenReturn(dummyIndex);
            when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
            when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);

            final CompressionLevel compressionLevel = level;
            when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(new KNNMappingConfig() {
                @Override
                public Optional<KNNMethodContext> getKnnMethodContext() {
                    return Optional.of(knnMethodContext);
                }

                @Override
                public int getDimension() {
                    return 1;
                }

                @Override
                public CompressionLevel getCompressionLevel() {
                    return compressionLevel;
                }
            });
            ResolvedIndexSpec spec = ResolvedIndexSpec.builder()
                .engine(KNNEngine.FAISS)
                .methodName("hnsw")
                .encoderType(Encoder.EncoderType.SQ)
                .quantizationBits(unsupportedBits[i])
                .compressionLevel(level)
                .vectorDataType(VectorDataType.FLOAT)
                .dimension(1)
                .build();
            when(mockKNNVectorField.getResolvedSpec()).thenReturn(spec);

            Exception e = expectThrows(UnsupportedOperationException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
            assertTrue(e.getMessage(), e.getMessage().contains("Radial search is not supported for this configuration"));
        }
    }

    // Flat-method 32x SQ radial search is now blocked unconditionally.
    // See CHANGELOG / disable-quantized-radial work.
    @AwaitsFix(bugUrl = "https://github.com/opensearch-project/k-NN/issues/3452")
    public void testDoToQuery_whenRadialSearchOnFlatMethod32x_thenNoException() {
        // Given: a flat method index with 32x compression (1-bit SQ implied by flat method)
        float[] queryVector = { 1.0f };
        Index dummyIndex = new Index("dummy", "dummy");
        MethodComponentContext flatMethodComponent = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_FLAT,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, flatMethodComponent);
        KNNMappingConfig flat32xConfig = new KNNMappingConfig() {
            @Override
            public Optional<KNNMethodContext> getKnnMethodContext() {
                return Optional.of(knnMethodContext);
            }

            @Override
            public int getDimension() {
                return 1;
            }

            @Override
            public CompressionLevel getCompressionLevel() {
                return CompressionLevel.x32;
            }
        };

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(queryVector)
            .maxDistance(MAX_DISTANCE)
            .build();
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockKNNVectorField.transformQueryVector(queryVector)).thenReturn(queryVector);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(flat32xConfig);
        ResolvedIndexSpec flat32xSpec = ResolvedIndexSpec.builder()
            .engine(KNNEngine.LUCENE)
            .methodName(org.opensearch.knn.common.KNNConstants.METHOD_FLAT)
            .encoderType(Encoder.EncoderType.SQ)
            .quantizationBits(Encoder.QuantizationBits.ONE)
            .compressionLevel(CompressionLevel.x32)
            .vectorDataType(VectorDataType.FLOAT)
            .dimension(1)
            .build();
        when(mockKNNVectorField.getResolvedSpec()).thenReturn(flat32xSpec);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        // When: radial search is attempted
        Query query = knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Then: validation passes — flat method with 32x is recognized as 1-bit SQ
        assertNotNull(query);
        assertTrue(query instanceof RescoreRadialSearchQuery);
    }

    public void testDoToQuery_whenRadialSearchOnLuceneFlat32x_thenException() {
        float[] queryVector = { 1.0f };
        Index dummyIndex = new Index("dummy", "dummy");
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_FLAT,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, methodComponentContext);
        KNNMappingConfig luceneFlat32xMappingConfig = new KNNMappingConfig() {
            @Override
            public Optional<KNNMethodContext> getKnnMethodContext() {
                return Optional.of(knnMethodContext);
            }

            @Override
            public int getDimension() {
                return 1;
            }

            @Override
            public CompressionLevel getCompressionLevel() {
                return CompressionLevel.x32;
            }
        };
        ResolvedIndexSpec spec = ResolvedIndexSpec.builder()
            .engine(KNNEngine.LUCENE)
            .methodName("hnsw")
            .encoderType(Encoder.EncoderType.BQ)
            .compressionLevel(CompressionLevel.x32)
            .vectorDataType(VectorDataType.FLOAT)
            .dimension(1)
            .build();

        // Test with maxDistance
        KNNQueryBuilder knnQueryBuilderWithDistance = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(queryVector)
            .maxDistance(MAX_DISTANCE)
            .build();
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(luceneFlat32xMappingConfig);
        when(mockKNNVectorField.getResolvedSpec()).thenReturn(spec);
        Exception e = expectThrows(UnsupportedOperationException.class, () -> knnQueryBuilderWithDistance.doToQuery(mockQueryShardContext));
        assertTrue(e.getMessage(), e.getMessage().contains("Radial search is not supported for this configuration"));

        // Test with minScore
        KNNQueryBuilder knnQueryBuilderWithScore = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(queryVector)
            .minScore(MIN_SCORE)
            .build();
        QueryShardContext mockQueryShardContext2 = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField2 = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext2.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField2.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext2.fieldMapper(anyString())).thenReturn(mockKNNVectorField2);
        when(mockKNNVectorField2.getKnnMappingConfig()).thenReturn(luceneFlat32xMappingConfig);
        when(mockKNNVectorField2.getResolvedSpec()).thenReturn(spec);
        Exception e2 = expectThrows(UnsupportedOperationException.class, () -> knnQueryBuilderWithScore.doToQuery(mockQueryShardContext2));
        assertTrue(e2.getMessage(), e2.getMessage().contains("Radial search is not supported for this configuration"));
    }

    public void testDoToQuery_KnnQueryWithFilter_Lucene() {
        // Create q builder witha vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .filter(TERM_QUERY)
            .build();

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        // For L2, we don't do vector transformation
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(QUERY_VECTOR);

        // HNSW, L2 and Lucene engine
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // When
        Query query = knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Then
        assertNotNull(query);
        assertTrue(query.getClass().isAssignableFrom(LuceneEngineKnnVectorQuery.class));
    }

    @SneakyThrows
    public void testDoToQuery_whenDoRadiusSearch_whenDistanceThreshold_whenFilter_thenSucceed() {
        // Create a query builder with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .filter(TERM_QUERY)
            .build();

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        // For L2, we don't do vector transformation
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(QUERY_VECTOR);
        knnQueryBuilder = (KNNQueryBuilder) knnQueryBuilder.doRewrite(mockQueryShardContext);
        // HNSW, L2 and using Lucene engine
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // Create a query
        Query query = knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validations
        assertNotNull(query);
        assertTrue(query instanceof FloatVectorSimilarityQuery);
    }

    @SneakyThrows
    public void testDoToQuery_whenDoRadiusSearch_whenScoreThreshold_whenFilter_thenSucceed() {
        // Create a query builder with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .filter(TERM_QUERY)
            .build();

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        // For L2, we don't do vector transformation
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(QUERY_VECTOR);
        knnQueryBuilder = (KNNQueryBuilder) knnQueryBuilder.doRewrite(mockQueryShardContext);
        // HNSW, L2 and Lucene engine
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // Create a query
        Query query = knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validations
        assertNotNull(query);
        assertTrue(query instanceof FloatVectorSimilarityQuery);
    }

    @SneakyThrows
    public void testDoToQuery_WhenknnQueryWithFilterAndFaissEngine_thenSuccess() {
        // Given
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // When
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .filter(TERM_QUERY)
            .methodParameters(HNSW_METHOD_PARAMS)
            .build();

        Query query = knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Then
        assertNotNull(query);
        assertTrue(query instanceof KNNQuery);
        assertEquals(HNSW_METHOD_PARAMS, ((KNNQuery) query).getMethodParameters());
    }

    public void testDoToQuery_ThrowsIllegalArgumentExceptionForUnknownMethodParameter() {

        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        when(mockQueryShardContext.index()).thenReturn(new Index("dummy", "dummy"));
        KNNMethodContext knnMethodContext = new KNNMethodContext(
            KNNEngine.LUCENE,
            SpaceType.COSINESIMIL,
            new MethodComponentContext("hnsw", Map.of())
        );
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));

        float[] queryVector = { 1.0f, 2.0f, 3.0f, 4.0f };
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(queryVector)
            .k(K)
            .methodParameters(Map.of("nprobes", 10))
            .build();

        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    public void testDoToQuery_whenknnQueryWithFilterAndNmsLibEngine_thenException() {
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, QUERY_VECTOR, K, TERM_QUERY);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.NMSLIB, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    public void testDoToQuery_whenMemoryOptimizedSearchIsEnabled() {
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, true, VectorDataType.FLOAT, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, true, VectorDataType.FLOAT, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, true, VectorDataType.BYTE, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, true, VectorDataType.BYTE, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, false, VectorDataType.FLOAT, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, false, VectorDataType.FLOAT, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, false, VectorDataType.BYTE, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, false, VectorDataType.BYTE, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, true, VectorDataType.BINARY, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, true, VectorDataType.BINARY, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, false, VectorDataType.BINARY, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(true, false, VectorDataType.BINARY, false);

        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, true, VectorDataType.FLOAT, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, true, VectorDataType.FLOAT, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, true, VectorDataType.BYTE, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, true, VectorDataType.BYTE, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, false, VectorDataType.FLOAT, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, false, VectorDataType.FLOAT, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, false, VectorDataType.BYTE, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, false, VectorDataType.BYTE, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, false, VectorDataType.BINARY, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, false, VectorDataType.BINARY, false);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, true, VectorDataType.BINARY, true);
        do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(false, true, VectorDataType.BINARY, false);
    }

    private void do_testDoToQuery_whenMemoryOptimizedSearchIsEnabled(
        final boolean memoryOptimizedSearchEnabled,
        final boolean memoryOptimizedSearchEnabledInField,
        VectorDataType vectorDataType,
        final boolean doRescore
    ) {

        try (MockedStatic<KNNSettings> knnSettingsMockedStatic = mockStatic(KNNSettings.class)) {
            // Index setting mocking
            knnSettingsMockedStatic.when(() -> KNNSettings.isMemoryOptimizedKnnSearchModeEnabled(any()))
                .thenReturn(memoryOptimizedSearchEnabled);

            // Query vector
            final float[] queryVector;
            final int dimension = 8;
            if (vectorDataType == VectorDataType.BINARY) {
                // Binary vector, e.g. 77 = 0b1001101, [0, 1, 0, 0, 1, 1, 0, 1]
                queryVector = new float[] { 77f };
            } else {
                queryVector = new float[] { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
            }
            KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K, TERM_QUERY);

            // Query shard context
            Index dummyIndex = new Index("dummy", "dummy");
            QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
            when(mockQueryShardContext.index()).thenReturn(dummyIndex);

            // Field type
            KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
            when(mockKNNVectorField.getIndexCreatedVersion()).thenReturn(Version.CURRENT);
            // For L2, we don't do vector transformation
            when(mockKNNVectorField.transformQueryVector(queryVector)).thenReturn(queryVector);
            when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
            when(mockKNNVectorField.isMemoryOptimizedSearchAvailable()).thenReturn(memoryOptimizedSearchEnabledInField);
            when(mockKNNVectorField.getVectorDataType()).thenReturn(vectorDataType);
            if (doRescore) {
                when(mockKNNVectorField.resolveRescoreContext(any())).thenReturn(mock(RescoreContext.class));
            }

            // Method context
            MethodComponentContext methodComponentContext = new MethodComponentContext(
                org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
                ImmutableMap.of()
            );
            final KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext);

            // KNN mapping config
            when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, dimension));

            // Execute `doToQuery`
            final Query query = knnQueryBuilder.doToQuery(mockQueryShardContext);
            // If memory optimized search is on then, use Lucene query
            final KNNQuery knnQuery;
            final boolean memoryOptimizedEnabled = memoryOptimizedSearchEnabled && memoryOptimizedSearchEnabledInField;
            if (memoryOptimizedEnabled) {
                // Regardless rescoring, once memory optimized search is enabled, It always uses NativeEngineKnnVectorQuery
                knnQuery = ((NativeEngineKnnVectorQuery) query).getKnnQuery();
            } else {
                // We use NativeEngineKnnVectorQuery only if when rescoring when memory optimized is turned off.
                if (doRescore) {
                    knnQuery = ((NativeEngineKnnVectorQuery) query).getKnnQuery();
                } else {
                    knnQuery = (KNNQuery) query;
                }
            }

            if (vectorDataType == VectorDataType.BYTE || vectorDataType == VectorDataType.BINARY) {
                assertNotNull("byteQueryVector should always be set for " + vectorDataType, knnQuery.getByteQueryVector());
                byte[] expectedByteVector = new byte[queryVector.length];
                for (int i = 0; i < queryVector.length; i++) {
                    expectedByteVector[i] = (byte) queryVector[i];
                }
                assertArrayEquals(expectedByteVector, knnQuery.getByteQueryVector());
            }
            if (memoryOptimizedEnabled && vectorDataType == VectorDataType.FLOAT) {
                assertArrayEquals(queryVector, knnQuery.getQueryVector(), 0f);
            }
        }
    }

    public void testDoToQuery_whenWarmIndex_thenMemoryOptimizedSearch() {
        for (VectorDataType vectorDataType : List.of(VectorDataType.FLOAT, VectorDataType.BYTE, VectorDataType.BINARY)) {
            final float[] queryVector = vectorDataType == VectorDataType.BINARY ? new float[] { 77f } : QUERY_VECTOR;
            final KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K);

            final Query warmQuery = doToQueryWithWarmIndex(knnQueryBuilder, KNNEngine.FAISS, vectorDataType, true);
            final Query hotQuery = doToQueryWithWarmIndex(knnQueryBuilder, KNNEngine.FAISS, vectorDataType, false);

            assertEquals(NativeEngineKnnVectorQuery.class, warmQuery.getClass());
            assertTrue(((NativeEngineKnnVectorQuery) warmQuery).getKnnQuery().isMemoryOptimizedSearch());
            assertEquals(KNNQuery.class, hotQuery.getClass());
            assertFalse(((KNNQuery) hotQuery).isMemoryOptimizedSearch());
        }
    }

    public void testDoToQuery_whenWarmIndex_whenRadialSearch_thenMemoryOptimizedRadius() {
        final KNNQueryBuilder maxDistanceQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();
        final KNNQueryBuilder minScoreQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .minScore(MIN_SCORE)
            .build();

        final KNNQuery warmMaxDistanceQuery = (KNNQuery) doToQueryWithWarmIndex(
            maxDistanceQueryBuilder,
            KNNEngine.FAISS,
            VectorDataType.FLOAT,
            true
        );
        final KNNQuery hotMaxDistanceQuery = (KNNQuery) doToQueryWithWarmIndex(
            maxDistanceQueryBuilder,
            KNNEngine.FAISS,
            VectorDataType.FLOAT,
            false
        );
        final KNNQuery warmMinScoreQuery = (KNNQuery) doToQueryWithWarmIndex(
            minScoreQueryBuilder,
            KNNEngine.FAISS,
            VectorDataType.FLOAT,
            true
        );
        final KNNQuery hotMinScoreQuery = (KNNQuery) doToQueryWithWarmIndex(
            minScoreQueryBuilder,
            KNNEngine.FAISS,
            VectorDataType.FLOAT,
            false
        );

        assertTrue(warmMaxDistanceQuery.isMemoryOptimizedSearch());
        assertEquals(
            MemoryOptimizedSearchScoreConverter.distanceToRadialThreshold(MAX_DISTANCE, SpaceType.L2),
            warmMaxDistanceQuery.getRadius(),
            0
        );
        assertFalse(hotMaxDistanceQuery.isMemoryOptimizedSearch());
        assertEquals(KNNEngine.FAISS.distanceToRadialThreshold(MAX_DISTANCE, SpaceType.L2), hotMaxDistanceQuery.getRadius(), 0);
        assertTrue(warmMinScoreQuery.isMemoryOptimizedSearch());
        assertEquals(MemoryOptimizedSearchScoreConverter.scoreToRadialThreshold(MIN_SCORE, SpaceType.L2), warmMinScoreQuery.getRadius(), 0);
        assertFalse(hotMinScoreQuery.isMemoryOptimizedSearch());
        assertEquals(KNNEngine.FAISS.scoreToRadialThreshold(MIN_SCORE, SpaceType.L2), hotMinScoreQuery.getRadius(), 0);
    }

    public void testDoToQuery_whenWarmIndex_whenLuceneEngine_thenLuceneQuery() {
        final KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, QUERY_VECTOR, K);

        final Query query = doToQueryWithWarmIndex(knnQueryBuilder, KNNEngine.LUCENE, VectorDataType.FLOAT, true);

        assertEquals(LuceneEngineKnnVectorQuery.class, query.getClass());
    }

    private Query doToQueryWithWarmIndex(
        final KNNQueryBuilder knnQueryBuilder,
        final KNNEngine knnEngine,
        final VectorDataType vectorDataType,
        final boolean isWarmIndex
    ) {
        try (MockedStatic<KNNSettings> knnSettingsMockedStatic = mockStatic(KNNSettings.class)) {
            knnSettingsMockedStatic.when(() -> KNNSettings.isMemoryOptimizedKnnSearchModeEnabled(any())).thenReturn(false);
            knnSettingsMockedStatic.when(() -> KNNSettings.isWarmIndex(any())).thenReturn(isWarmIndex);

            QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
            when(mockQueryShardContext.index()).thenReturn(new Index("dummy", "dummy"));
            IndexSettings indexSettings = mock(IndexSettings.class);
            when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
            when(indexSettings.getMaxResultWindow()).thenReturn(1000);
            KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
            when(mockKNNVectorField.getIndexCreatedVersion()).thenReturn(Version.CURRENT);
            when(mockKNNVectorField.isMemoryOptimizedSearchAvailable()).thenReturn(true);
            when(mockKNNVectorField.getVectorDataType()).thenReturn(vectorDataType);
            when(mockKNNVectorField.transformQueryVector(any())).thenAnswer(invocation -> invocation.getArgument(0));
            MethodComponentContext methodComponentContext = new MethodComponentContext(
                org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
                ImmutableMap.of()
            );
            KNNMethodContext knnMethodContext = new KNNMethodContext(knnEngine, SpaceType.L2, methodComponentContext);
            when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(
                getMappingConfigForMethodMapping(knnMethodContext, vectorDataType == VectorDataType.BINARY ? 8 : 4)
            );
            when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

            return knnQueryBuilder.doToQuery(mockQueryShardContext);
        }
    }

    public void testDoToQuery_whenMemoryOptimizedAndMappingHasEfSearch_thenQueryCarriesIt() {
        assertEquals(Map.of("ef_search", 128), doToQueryWithEfSearch(mappingConfigWithEfSearch(128), null, true).getMethodParameters());
        assertEquals(Map.of("ef_search", 128), doToQueryWithEfSearch(mappingConfigWithEfSearch(128), Map.of(), true).getMethodParameters());
    }

    public void testDoToQuery_whenMemoryOptimizedAndQueryHasEfSearch_thenQueryValueWins() {
        assertEquals(
            HNSW_METHOD_PARAMS,
            doToQueryWithEfSearch(mappingConfigWithEfSearch(128), HNSW_METHOD_PARAMS, true).getMethodParameters()
        );
    }

    public void testDoToQuery_whenMemoryOptimizedAndMappingHasNoEfSearch_thenMethodParametersUnchanged() {
        assertNull(doToQueryWithEfSearch(mappingConfigWithEfSearch(null), null, true).getMethodParameters());
    }

    public void testDoToQuery_whenNotMemoryOptimized_thenMappingEfSearchNotCarried() {
        // The native engine reads the mapping's ef_search from the graph file
        assertNull(doToQueryWithEfSearch(mappingConfigWithEfSearch(128), null, false).getMethodParameters());
    }

    public void testDoToQuery_whenMemoryOptimizedAndFromModel_thenModelEfSearchNotCarried() {
        // A model's stored ef_search may be a default, so it must not override index.knn.algo_param.ef_search
        final String modelId = "test-model-id";
        final ModelMetadata modelMetadata = mock(ModelMetadata.class);
        when(modelMetadata.getKnnEngine()).thenReturn(KNNEngine.FAISS);
        when(modelMetadata.getSpaceType()).thenReturn(SpaceType.L2);
        when(modelMetadata.getState()).thenReturn(ModelState.CREATED);
        when(modelMetadata.getMethodComponentContext()).thenReturn(
            new MethodComponentContext(org.opensearch.knn.common.KNNConstants.METHOD_HNSW, Map.of("ef_search", 100))
        );
        when(modelMetadata.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        final ModelDao modelDao = mock(ModelDao.class);
        when(modelDao.getMetadata(modelId)).thenReturn(modelMetadata);
        KNNQueryBuilder.initialize(modelDao);

        assertNull(doToQueryWithEfSearch(getMappingConfigForModelMapping(modelId, 4), null, true).getMethodParameters());
    }

    public void testDoToQuery_whenMemoryOptimizedQuantizedRadial_thenFirstPassCarriesMappingEfSearch() {
        try (MockedStatic<KNNSettings> knnSettingsMockedStatic = mockStatic(KNNSettings.class)) {
            knnSettingsMockedStatic.when(() -> KNNSettings.isMemoryOptimizedKnnSearchModeEnabled(any())).thenReturn(true);
            final KNNVectorFieldType fieldType = mockFieldTypeWithDefaultSpec();
            when(fieldType.getResolvedSpec()).thenReturn(
                ResolvedIndexSpec.builder()
                    .engine(KNNEngine.FAISS)
                    .methodName(org.opensearch.knn.common.KNNConstants.METHOD_HNSW)
                    .encoderType(Encoder.EncoderType.SQ)
                    .quantizationBits(Encoder.QuantizationBits.ONE)
                    .compressionLevel(CompressionLevel.x32)
                    .vectorDataType(VectorDataType.FLOAT)
                    .dimension(4)
                    .indexVersionCreated(Version.CURRENT)
                    .build()
            );
            when(fieldType.getIndexCreatedVersion()).thenReturn(Version.CURRENT);
            when(fieldType.isMemoryOptimizedSearchAvailable()).thenReturn(true);
            when(fieldType.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
            when(fieldType.transformQueryVector(any())).thenAnswer(invocation -> invocation.getArgument(0));
            when(fieldType.getKnnMappingConfig()).thenReturn(mappingConfigWithEfSearch(128));
            final IndexSettings indexSettings = mock(IndexSettings.class);
            when(indexSettings.getMaxResultWindow()).thenReturn(1000);
            final QueryShardContext context = mock(QueryShardContext.class);
            when(context.index()).thenReturn(new Index("dummy", "dummy"));
            when(context.getIndexSettings()).thenReturn(indexSettings);
            when(context.fieldMapper(FIELD_NAME)).thenReturn(fieldType);

            final Query query = KNNQueryBuilder.builder()
                .fieldName(FIELD_NAME)
                .vector(QUERY_VECTOR)
                .minScore(MIN_SCORE)
                .size(10)
                .build()
                .doToQuery(context);

            final Query firstPass = ((RescoreRadialSearchQuery) query).getInnerQuery();
            assertEquals(Map.of("ef_search", 128), ((NativeEngineKnnVectorQuery) firstPass).getKnnQuery().getMethodParameters());
        }
    }

    private static KNNMappingConfig mappingConfigWithEfSearch(final Integer efSearch) {
        final MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            efSearch == null ? Map.of() : Map.of("ef_search", efSearch)
        );
        return getMappingConfigForMethodMapping(new KNNMethodContext(KNNEngine.FAISS, SpaceType.L2, methodComponentContext), 4);
    }

    private KNNQuery doToQueryWithEfSearch(
        final KNNMappingConfig mappingConfig,
        final Map<String, ?> queryMethodParameters,
        final boolean memoryOptimizedSearchEnabled
    ) {
        try (MockedStatic<KNNSettings> knnSettingsMockedStatic = mockStatic(KNNSettings.class)) {
            knnSettingsMockedStatic.when(() -> KNNSettings.isMemoryOptimizedKnnSearchModeEnabled(any()))
                .thenReturn(memoryOptimizedSearchEnabled);
            final KNNVectorFieldType fieldType = mockFieldTypeWithDefaultSpec();
            when(fieldType.getIndexCreatedVersion()).thenReturn(Version.CURRENT);
            when(fieldType.isMemoryOptimizedSearchAvailable()).thenReturn(true);
            when(fieldType.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
            when(fieldType.transformQueryVector(any())).thenAnswer(invocation -> invocation.getArgument(0));
            when(fieldType.getKnnMappingConfig()).thenReturn(mappingConfig);
            final QueryShardContext context = mock(QueryShardContext.class);
            when(context.index()).thenReturn(new Index("dummy", "dummy"));
            when(context.fieldMapper(FIELD_NAME)).thenReturn(fieldType);

            final KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
                .fieldName(FIELD_NAME)
                .vector(QUERY_VECTOR)
                .k(K)
                .methodParameters(queryMethodParameters)
                .build();
            final Query query = knnQueryBuilder.doToQuery(context);
            // The builder is serialized and compared, so it must keep what the user sent
            assertEquals(queryMethodParameters, knnQueryBuilder.getMethodParameters());
            return query instanceof NativeEngineKnnVectorQuery nativeQuery ? nativeQuery.getKnnQuery() : (KNNQuery) query;
        }
    }

    @SneakyThrows
    public void testDoToQuery_FromModel() {
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, QUERY_VECTOR, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);

        // Dimension is -1. In this case, model metadata will need to provide dimension
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        String modelId = "test-model-id";
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForModelMapping(modelId, 4));

        // Mock the modelDao to return mocked modelMetadata
        ModelMetadata modelMetadata = mock(ModelMetadata.class);
        when(modelMetadata.getKnnEngine()).thenReturn(KNNEngine.FAISS);
        when(modelMetadata.getSpaceType()).thenReturn(SpaceType.COSINESIMIL);
        when(modelMetadata.getState()).thenReturn(ModelState.CREATED);
        when(modelMetadata.getMethodComponentContext()).thenReturn(new MethodComponentContext("ivf", emptyMap()));
        when(modelMetadata.getVectorDataType()).thenReturn(VectorDataType.DEFAULT);
        ModelDao modelDao = mock(ModelDao.class);
        when(modelDao.getMetadata(modelId)).thenReturn(modelMetadata);
        KNNQueryBuilder.initialize(modelDao);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // Create a query
        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validations
        assertEquals(knnQueryBuilder.getK(), (Integer) query.getK());
        assertEquals(knnQueryBuilder.fieldName(), query.getField());
        // We save the given vector in original vector field.
        assertEquals(knnQueryBuilder.vector(), query.getOriginalQueryVector());
    }

    @SneakyThrows
    public void testDoToQuery_whenFromModel_whenDoRadiusSearch_whenDistanceThreshold_thenSucceed() {
        // Create a query with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);

        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        // For L2, we don't do transformation
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(QUERY_VECTOR);
        String modelId = "test-model-id";
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForModelMapping(modelId, 4));

        // IVF, L2 and Faiss ModelDao mocking
        ModelMetadata modelMetadata = mock(ModelMetadata.class);
        when(modelMetadata.getKnnEngine()).thenReturn(KNNEngine.FAISS);
        when(modelMetadata.getSpaceType()).thenReturn(SpaceType.L2);
        when(modelMetadata.getState()).thenReturn(ModelState.CREATED);
        when(modelMetadata.getMethodComponentContext()).thenReturn(new MethodComponentContext("ivf", emptyMap()));
        when(modelMetadata.getVectorDataType()).thenReturn(VectorDataType.DEFAULT);
        ModelDao modelDao = mock(ModelDao.class);
        when(modelDao.getMetadata(modelId)).thenReturn(modelMetadata);
        KNNQueryBuilder.initialize(modelDao);

        // Settings mocking
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        // Create a query
        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validations
        assertEquals(knnQueryBuilder.getMaxDistance(), query.getRadius(), 0);
        assertEquals(knnQueryBuilder.fieldName(), query.getField());
        assertEquals(knnQueryBuilder.vector(), query.getQueryVector());
    }

    @SneakyThrows
    public void testDoToQuery_whenFromModel_whenDoRadiusSearch_whenScoreThreshold_thenSucceed() {
        // Create a query builder with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(MIN_SCORE).build();

        // Mocking
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        String modelId = "test-model-id";
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForModelMapping(modelId, 4));

        // IVF, L2 and FAISS ModelDao mocking
        ModelMetadata modelMetadata = mock(ModelMetadata.class);
        when(modelMetadata.getKnnEngine()).thenReturn(KNNEngine.FAISS);
        when(modelMetadata.getSpaceType()).thenReturn(SpaceType.L2);
        when(modelMetadata.getState()).thenReturn(ModelState.CREATED);
        when(modelMetadata.getVectorDataType()).thenReturn(VectorDataType.DEFAULT);
        when(modelMetadata.getMethodComponentContext()).thenReturn(new MethodComponentContext("ivf", emptyMap()));
        ModelDao modelDao = mock(ModelDao.class);
        when(modelDao.getMetadata(modelId)).thenReturn(modelMetadata);
        KNNQueryBuilder.initialize(modelDao);

        // Settings mocking
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validations
        assertEquals(1 / knnQueryBuilder.getMinScore() - 1, query.getRadius(), 0);
        assertEquals(knnQueryBuilder.fieldName(), query.getField());
        // We save the given vector in `originalQueryVector`.
        assertEquals(knnQueryBuilder.vector(), query.getOriginalQueryVector());
    }

    public void testDoToQuery_InvalidDimensions() {
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, QUERY_VECTOR, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(getDefaultKNNMethodContext(), 400));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(getDefaultKNNMethodContext(), K));
        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    public void testDoToQuery_InvalidFieldType() throws IOException {
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder("mynumber", QUERY_VECTOR, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        NumberFieldMapper.NumberFieldType mockNumberField = mock(NumberFieldMapper.NumberFieldType.class);
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockNumberField);
        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    public void testDoToQuery_InvalidZeroFloatVector() {
        float[] queryVector = { 0.0f, 0.0f, 0.0f, 0.0f };
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        KNNMethodContext knnMethodContext = mock(KNNMethodContext.class);
        when(knnMethodContext.getSpaceType()).thenReturn(SpaceType.COSINESIMIL);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IllegalArgumentException exception = expectThrows(
            IllegalArgumentException.class,
            () -> knnQueryBuilder.doToQuery(mockQueryShardContext)
        );
        assertEquals(
            String.format(Locale.ROOT, "zero vector is not supported when space type is [%s]", SpaceType.COSINESIMIL.getValue()),
            exception.getMessage()
        );
    }

    public void testDoToQuery_InvalidZeroByteVector() {
        float[] queryVector = { 0.0f, 0.0f, 0.0f, 0.0f };
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.BYTE);
        KNNMethodContext knnMethodContext = mock(KNNMethodContext.class);
        when(knnMethodContext.getSpaceType()).thenReturn(SpaceType.COSINESIMIL);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IllegalArgumentException exception = expectThrows(
            IllegalArgumentException.class,
            () -> knnQueryBuilder.doToQuery(mockQueryShardContext)
        );
        assertEquals(
            String.format(Locale.ROOT, "zero vector is not supported when space type is [%s]", SpaceType.COSINESIMIL.getValue()),
            exception.getMessage()
        );
    }

    // A NaN or infinite float-vector component must be rejected here, the same as it already is for byte and binary
    // vectors. Left unvalidated it reaches native engine code: neither nmslib's HNSW sort nor Faiss's MinimaxHeap is
    // NaN-safe, and such a query vector crashes the node.
    public void testDoToQuery_InvalidNaNFloatVector() {
        float[] queryVector = { 1.0f, Float.NaN, 3.0f, 4.0f };
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        KNNMethodContext knnMethodContext = mock(KNNMethodContext.class);
        when(knnMethodContext.getSpaceType()).thenReturn(SpaceType.L2);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IllegalArgumentException exception = expectThrows(
            IllegalArgumentException.class,
            () -> knnQueryBuilder.doToQuery(mockQueryShardContext)
        );
        assertEquals("KNN vector values cannot be NaN", exception.getMessage());
    }

    public void testDoToQuery_InvalidInfiniteFloatVector() {
        float[] queryVector = { 1.0f, Float.POSITIVE_INFINITY, 3.0f, 4.0f };
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        KNNMethodContext knnMethodContext = mock(KNNMethodContext.class);
        when(knnMethodContext.getSpaceType()).thenReturn(SpaceType.L2);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IllegalArgumentException exception = expectThrows(
            IllegalArgumentException.class,
            () -> knnQueryBuilder.doToQuery(mockQueryShardContext)
        );
        assertEquals("KNN vector values cannot be infinity", exception.getMessage());
    }

    public void testSerialization() throws Exception {
        // For k-NN search
        assertSerialization(Version.CURRENT, Optional.empty(), K, null, null, null, null);
        assertSerialization(Version.CURRENT, Optional.empty(), K, Map.of("ef_search", EF_SEARCH), null, null, null);
        assertSerialization(Version.CURRENT, Optional.of(TERM_QUERY), K, Map.of("ef_search", EF_SEARCH), null, null, null);
        assertSerialization(Version.V_2_3_0, Optional.empty(), K, Map.of("ef_search", EF_SEARCH), null, null, null);
        assertSerialization(Version.V_2_3_0, Optional.empty(), K, null, null, null, null);

        // For distance threshold search
        assertSerialization(Version.CURRENT, Optional.empty(), null, null, null, MAX_DISTANCE, null);
        assertSerialization(Version.CURRENT, Optional.of(TERM_QUERY), null, null, null, MAX_DISTANCE, null);

        // For score threshold search
        assertSerialization(Version.CURRENT, Optional.empty(), null, null, null, MIN_SCORE, null);
        assertSerialization(Version.CURRENT, Optional.of(TERM_QUERY), null, null, null, MIN_SCORE, null);

        // Test rescore
        assertSerialization(Version.V_2_3_0, Optional.empty(), K, null, null, null, RescoreContext.getDefault());
        assertSerialization(Version.CURRENT, Optional.empty(), K, null, null, null, RescoreContext.getDefault());
    }

    /**
     * The request window size is gated on the version of the individual stream, so it round-trips to a
     * current-version node and is silently dropped when written to a node that predates the field. In the
     * dropped case the receiving node sees {@code null} and falls back to the {@code max_result_window}
     * bound, which is the pre-feature behavior.
     */
    public void testSizeSerialization() throws Exception {
        assertSizeSerialization(Version.CURRENT, 42, 42);
        assertSizeSerialization(Version.CURRENT, null, null);
        assertSizeSerialization(Version.V_3_8_0, 42, null);
    }

    private void assertSizeSerialization(final Version version, final Integer size, final Integer expectedSize) throws Exception {
        final KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .size(size)
            .build();
        assertEquals(size, knnQueryBuilder.getSize());

        final KNNClusterUtil knnClusterUtil = KNNClusterUtil.instance();
        knnClusterUtil.initialize(mockClusterService(version), mock(IndexNameExpressionResolver.class));

        try (BytesStreamOutput output = new BytesStreamOutput()) {
            output.setVersion(version);
            output.writeNamedWriteable(knnQueryBuilder);

            try (StreamInput in = new NamedWriteableAwareStreamInput(output.bytes().streamInput(), writableRegistry())) {
                in.setVersion(version);
                final KNNQueryBuilder deserialized = (KNNQueryBuilder) in.readNamedWriteable(QueryBuilder.class);
                assertEquals(expectedSize, deserialized.getSize());
                assertEquals(MAX_DISTANCE.floatValue(), deserialized.getMaxDistance(), 0.0f);
            }
        }
    }

    private void assertSerialization(
        final Version version,
        final Optional<QueryBuilder> queryBuilderOptional,
        Integer k,
        Map<String, ?> methodParameters,
        Float distance,
        Float score,
        RescoreContext rescoreContext
    ) throws Exception {
        final KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(distance)
            .minScore(score)
            .k(k)
            .methodParameters(methodParameters)
            .filter(queryBuilderOptional.orElse(null))
            .rescoreContext(rescoreContext)
            .build();

        final ClusterService clusterService = mockClusterService(version);

        final KNNClusterUtil knnClusterUtil = KNNClusterUtil.instance();
        knnClusterUtil.initialize(clusterService, mock(IndexNameExpressionResolver.class));
        try (BytesStreamOutput output = new BytesStreamOutput()) {
            output.setVersion(version);
            output.writeNamedWriteable(knnQueryBuilder);

            try (StreamInput in = new NamedWriteableAwareStreamInput(output.bytes().streamInput(), writableRegistry())) {
                in.setVersion(version);
                final QueryBuilder deserializedQuery = in.readNamedWriteable(QueryBuilder.class);

                assertNotNull(deserializedQuery);
                assertTrue(deserializedQuery instanceof KNNQueryBuilder);
                final KNNQueryBuilder deserializedKnnQueryBuilder = (KNNQueryBuilder) deserializedQuery;
                assertEquals(FIELD_NAME, deserializedKnnQueryBuilder.fieldName());
                assertArrayEquals(QUERY_VECTOR, (float[]) deserializedKnnQueryBuilder.vector(), 0.0f);
                if (k != null) {
                    assertEquals(k, deserializedKnnQueryBuilder.getK());
                } else if (distance != null) {
                    assertEquals(distance.floatValue(), deserializedKnnQueryBuilder.getMaxDistance(), 0.0f);
                } else {
                    assertEquals(score.floatValue(), deserializedKnnQueryBuilder.getMinScore(), 0.0f);
                }
                if (queryBuilderOptional.isPresent()) {
                    assertNotNull(deserializedKnnQueryBuilder.getFilter());
                    assertEquals(queryBuilderOptional.get(), deserializedKnnQueryBuilder.getFilter());
                } else {
                    assertNull(deserializedKnnQueryBuilder.getFilter());
                }
                assertMethodParameters(version, methodParameters, deserializedKnnQueryBuilder.getMethodParameters());
                assertRescore(version, rescoreContext, deserializedKnnQueryBuilder.getRescoreContext());
            }
        }
    }

    private void assertMethodParameters(Version version, Map<String, ?> expectedMethodParameters, Map<String, ?> actualMethodParameters) {
        if (!version.onOrAfter(Version.V_2_16_0)) {
            assertNull(actualMethodParameters);
        } else if (expectedMethodParameters != null) {
            if (version.onOrAfter(Version.V_2_16_0)) {
                assertEquals(expectedMethodParameters.get("ef_search"), actualMethodParameters.get("ef_search"));
            }
        }
    }

    private void assertRescore(Version version, RescoreContext expectedRescoreContext, RescoreContext actualRescoreContext) {
        if (!version.onOrAfter(Version.V_2_17_0)) {
            assertNull(actualRescoreContext);
            return;
        }

        if (expectedRescoreContext != null) {
            assertNotNull(actualRescoreContext);
            assertEquals(expectedRescoreContext.getOversampleFactor(), actualRescoreContext.getOversampleFactor(), 0.0f);
        }
    }

    public void testIgnoreUnmapped() {
        KNNQueryBuilder.Builder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .ignoreUnmapped(true);
        assertTrue(knnQueryBuilder.build().isIgnoreUnmapped());
        Query query = knnQueryBuilder.build().doToQuery(mock(QueryShardContext.class));
        assertNotNull(query);
        assertThat(query, instanceOf(MatchNoDocsQuery.class));
        knnQueryBuilder.ignoreUnmapped(false);
        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.build().doToQuery(mock(QueryShardContext.class)));
    }

    public void testRadialSearch_whenUnsupportedEngine_thenThrowException() {
        List<KNNEngine> unsupportedEngines = Arrays.stream(KNNEngine.values())
            .filter(knnEngine -> !knnEngine.supportsRadialSearch())
            .filter(knnEngine -> knnEngine != KNNEngine.UNDEFINED)
            .collect(Collectors.toList());
        for (KNNEngine knnEngine : unsupportedEngines) {
            KNNMethodContext knnMethodContext = new KNNMethodContext(
                knnEngine,
                SpaceType.L2,
                new MethodComponentContext(org.opensearch.knn.common.KNNConstants.METHOD_HNSW, ImmutableMap.of())
            );

            KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
                .fieldName(FIELD_NAME)
                .vector(QUERY_VECTOR)
                .maxDistance(MAX_DISTANCE)
                .build();

            KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
            QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
            Index dummyIndex = new Index("dummy", "dummy");
            when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
            when(mockQueryShardContext.index()).thenReturn(dummyIndex);
            when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
            when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
            ResolvedIndexSpec spec = ResolvedIndexSpec.builder()
                .engine(knnEngine)
                .methodName("hnsw")
                .vectorDataType(VectorDataType.FLOAT)
                .dimension(4)
                .build();
            when(mockKNNVectorField.getResolvedSpec()).thenReturn(spec);

            expectThrows(UnsupportedOperationException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
        }
    }

    public void testRadialSearch_whenEfSearchIsSet_whenLuceneEngine_thenThrowException() {
        KNNMethodContext knnMethodContext = new KNNMethodContext(
            KNNEngine.LUCENE,
            SpaceType.L2,
            new MethodComponentContext(org.opensearch.knn.common.KNNConstants.METHOD_HNSW, ImmutableMap.of())
        );

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .methodParameters(Map.of("ef_search", EF_SEARCH))
            .build();

        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        Index dummyIndex = new Index("dummy", "dummy");
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);

        expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
    }

    @SneakyThrows
    public void testRadialSearch_whenEfSearchIsSet_whenFaissEngine_thenSuccess() {
        KNNMethodContext knnMethodContext = new KNNMethodContext(
            KNNEngine.FAISS,
            SpaceType.L2,
            new MethodComponentContext(org.opensearch.knn.common.KNNConstants.METHOD_HNSW, ImmutableMap.of())
        );

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .minScore(MIN_SCORE)
            .methodParameters(Map.of("ef_search", EF_SEARCH))
            .build();

        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        Index dummyIndex = new Index("dummy", "dummy");
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);
        assertEquals(1 / MIN_SCORE - 1, query.getRadius(), 0);
    }

    @SneakyThrows
    public void testRadialSearch_whenByteVectorWithDistanceThreshold_whenLuceneEngine_thenSuccess() {
        KNNMethodContext knnMethodContext = new KNNMethodContext(
            KNNEngine.LUCENE,
            SpaceType.L2,
            new MethodComponentContext(org.opensearch.knn.common.KNNConstants.METHOD_HNSW, ImmutableMap.of())
        );

        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        Index dummyIndex = new Index("dummy", "dummy");
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.BYTE);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);
        assertTrue(knnQueryBuilder.doToQuery(mockQueryShardContext) instanceof ByteVectorSimilarityQuery);
    }

    @SneakyThrows
    public void testRadialSearch_whenByteVectorWithScoreThreshold_whenFaissEngine_thenSuccess() {
        // Create a builder with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(MIN_SCORE).build();

        // Mocking
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        Index dummyIndex = new Index("dummy", "dummy");

        // Use L2, HNSW and FAISS
        KNNMethodContext knnMethodContext = new KNNMethodContext(
            KNNEngine.FAISS,
            SpaceType.L2,
            new MethodComponentContext(org.opensearch.knn.common.KNNConstants.METHOD_HNSW, ImmutableMap.of())
        );
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.BYTE);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        // Create a query
        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validations
        assertEquals(1 / MIN_SCORE - 1, query.getRadius(), 0);
        // We save the given vector in original vector field.
        assertEquals(QUERY_VECTOR, query.getOriginalQueryVector());
        assertNotNull(query.getByteQueryVector());
        byte[] expectedByteVector = new byte[QUERY_VECTOR.length];
        for (int i = 0; i < QUERY_VECTOR.length; i++) {
            expectedByteVector[i] = (byte) QUERY_VECTOR[i];
        }
        assertArrayEquals(expectedByteVector, query.getByteQueryVector());
    }

    public void testDoToQuery_whenBinary_thenValid() throws Exception {
        float[] queryVector = { 1.0f, 2.0f, 3.0f, 4.0f };
        byte[] expectedQueryVector = { 1, 2, 3, 4 };
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.BINARY);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(getDefaultBinaryKNNMethodContext(), 32));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);
        assertArrayEquals(expectedQueryVector, query.getByteQueryVector());
        assertNull(query.getQueryVector());
    }

    public void testDoToQuery_whenBinaryWithInvalidDimension_thenException() throws Exception {
        float[] queryVector = { 1.0f, 2.0f, 3.0f, 4.0f };
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, queryVector, K);
        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.BINARY);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(getDefaultBinaryKNNMethodContext(), 8));
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        Exception ex = expectThrows(IllegalArgumentException.class, () -> knnQueryBuilder.doToQuery(mockQueryShardContext));
        assertTrue(ex.getMessage(), ex.getMessage().contains("invalid dimension"));
    }

    @SneakyThrows
    public void testDoRewrite_whenNoFilter_thenSuccessful() {
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, QUERY_VECTOR, K);
        QueryBuilder rewritten = knnQueryBuilder.rewrite(mock(QueryRewriteContext.class));
        assertEquals(knnQueryBuilder, rewritten);
    }

    @SneakyThrows
    public void testDoRewrite_whenFilterSet_thenSuccessful() {
        // Given
        QueryBuilder filter = mock(QueryBuilder.class);
        QueryBuilder rewrittenFilter = mock(QueryBuilder.class);
        QueryRewriteContext context = mock(QueryRewriteContext.class);
        when(filter.rewrite(context)).thenReturn(rewrittenFilter);
        KNNQueryBuilder expected = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .filter(rewrittenFilter)
            .k(K)
            .build();

        // When
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).filter(filter).k(K).build();

        QueryBuilder actual = knnQueryBuilder.rewrite(context);

        assertEquals(knnQueryBuilder, KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).filter(filter).k(K).build());

        // Then
        assertEquals(expected, actual);
    }

    /**
     * The coordinating-node rewrite is the only place a query builder can see the enclosing search request,
     * so it is where the radial window gets stamped.
     */
    @SneakyThrows
    public void testDoRewrite_whenRadialQueryOnCoordinator_thenStampsSize() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        final KNNQueryBuilder rewritten = (KNNQueryBuilder) radial.rewrite(coordinatorContext(new SearchSourceBuilder().size(25)));

        assertEquals(Integer.valueOf(25), rewritten.getSize());
        assertNull("the original builder must not be mutated", radial.getSize());
    }

    /**
     * Unlike the shard-side {@code ApproximateScoreQuery} hook, which core only applies to the root query,
     * the rewrite recurses through compound queries — this is the case that motivated the whole approach.
     */
    @SneakyThrows
    public void testDoRewrite_whenRadialQueryNestedInBool_thenStampsSize() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(MIN_SCORE).build();
        final BoolQueryBuilder bool = new BoolQueryBuilder().must(new MatchAllQueryBuilder()).must(radial);

        final BoolQueryBuilder rewritten = (BoolQueryBuilder) bool.rewrite(coordinatorContext(new SearchSourceBuilder().size(30)));

        final KNNQueryBuilder rewrittenRadial = (KNNQueryBuilder) rewritten.must().get(1);
        assertEquals(Integer.valueOf(30), rewrittenRadial.getSize());
    }

    /**
     * {@code from} is deliberately excluded from the window, matching how top-k treats it: {@code k}
     * bounds what a shard produces regardless of which page was asked for.
     */
    @SneakyThrows
    public void testDoRewrite_whenFromIsSet_thenFromIsIgnored() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        final KNNQueryBuilder rewritten = (KNNQueryBuilder) radial.rewrite(coordinatorContext(new SearchSourceBuilder().from(90).size(10)));

        assertEquals(Integer.valueOf(10), rewritten.getSize());
    }

    /** An unset size means core will apply its own default, so the window has to match that default. */
    @SneakyThrows
    public void testDoRewrite_whenSizeUnset_thenUsesCoreDefaults() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        final KNNQueryBuilder rewritten = (KNNQueryBuilder) radial.rewrite(coordinatorContext(new SearchSourceBuilder()));

        assertEquals(Integer.valueOf(SearchService.DEFAULT_SIZE), rewritten.getSize());
    }

    /** size: 0 is an aggregation-only request, so there is no top-hits window to bound. */
    @SneakyThrows
    public void testDoRewrite_whenSizeIsZero_thenLeavesSizeUnset() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        final QueryBuilder rewritten = radial.rewrite(coordinatorContext(new SearchSourceBuilder().size(0)));

        assertNull(((KNNQueryBuilder) rewritten).getSize());
    }

    @SneakyThrows
    public void testDoRewrite_whenTopKQuery_thenLeavesSizeUnset() {
        final KNNQueryBuilder topK = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).k(K).build();

        final QueryBuilder rewritten = topK.rewrite(coordinatorContext(new SearchSourceBuilder().size(25)));

        assertNull(((KNNQueryBuilder) rewritten).getSize());
    }

    /**
     * Core rewrites to a fixed point, so a builder that already carries a window must rewrite to itself or
     * the rewrite loop never terminates.
     */
    @SneakyThrows
    public void testDoRewrite_whenSizeAlreadySet_thenIsIdempotent() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .size(42)
            .build();

        final QueryBuilder rewritten = radial.rewrite(coordinatorContext(new SearchSourceBuilder().size(25)));

        assertSame(radial, rewritten);
        assertEquals(Integer.valueOf(42), ((KNNQueryBuilder) rewritten).getSize());
    }

    /** Percolate, delete_by_query and _validate/query rewrite without a coordinator context. */
    @SneakyThrows
    public void testDoRewrite_whenNoCoordinatorContext_thenLeavesSizeUnset() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        final QueryBuilder rewritten = radial.rewrite(mock(QueryRewriteContext.class));

        assertNull(((KNNQueryBuilder) rewritten).getSize());
    }

    @SneakyThrows
    public void testDoRewrite_whenNoSource_thenLeavesSizeUnset() {
        final KNNQueryBuilder radial = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .maxDistance(MAX_DISTANCE)
            .build();

        final QueryBuilder rewritten = radial.rewrite(coordinatorContext(null));

        assertNull(((KNNQueryBuilder) rewritten).getSize());
    }

    private static QueryRewriteContext coordinatorContext(final SearchSourceBuilder source) {
        final QueryCoordinatorContext context = mock(QueryCoordinatorContext.class);
        when(context.convertToCoordinatorContext()).thenReturn(context);
        when(context.getSearchRequest()).thenReturn(source == null ? new SearchRequest() : new SearchRequest().source(source));
        return context;
    }

    @SneakyThrows
    public void testFilter() {
        // Test for Null Case
        KNNQueryBuilder knnQueryBuilder = new KNNQueryBuilder(FIELD_NAME, QUERY_VECTOR, K);
        KNNQueryBuilder updatedKnnQueryBuilder = (KNNQueryBuilder) knnQueryBuilder.filter(null);
        assertEquals(knnQueryBuilder, updatedKnnQueryBuilder);

        // Test for valid case
        /*
                return KNNQueryBuilder.builder()
            .fieldName(fieldName)
            .vector(vector)
            .k(k)
            .maxDistance(maxDistance)
            .minScore(minScore)
            .methodParameters(methodParameters)
            .filter(filterToBeAdded)
            .ignoreUnmapped(ignoreUnmapped)
            .rescoreContext(rescoreContext)
            .expandNested(expandNested)
            .build();
         */
        knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).filter(TERM_QUERY).k(K).build();
        updatedKnnQueryBuilder = (KNNQueryBuilder) knnQueryBuilder.filter(TERM_QUERY);
        BoolQueryBuilder expectedUpdatedQueryFilter = new BoolQueryBuilder();
        expectedUpdatedQueryFilter.must(TERM_QUERY);
        expectedUpdatedQueryFilter.filter(TERM_QUERY);
        assertEquals(knnQueryBuilder.fieldName(), updatedKnnQueryBuilder.fieldName());
        assertEquals(knnQueryBuilder.vector(), updatedKnnQueryBuilder.vector());
        assertEquals(knnQueryBuilder.getK(), updatedKnnQueryBuilder.getK());
        assertEquals(knnQueryBuilder.getMaxDistance(), updatedKnnQueryBuilder.getMaxDistance());
        assertEquals(knnQueryBuilder.getMinScore(), updatedKnnQueryBuilder.getMinScore());
        assertEquals(knnQueryBuilder.getMethodParameters(), updatedKnnQueryBuilder.getMethodParameters());
        assertEquals(knnQueryBuilder.isIgnoreUnmapped(), updatedKnnQueryBuilder.isIgnoreUnmapped());
        assertEquals(knnQueryBuilder.getRescoreContext(), updatedKnnQueryBuilder.getRescoreContext());
        assertEquals(knnQueryBuilder.getExpandNested(), updatedKnnQueryBuilder.getExpandNested());
        assertEquals(expectedUpdatedQueryFilter, updatedKnnQueryBuilder.getFilter());

        // Test for queryBuilder without filter initialized where filter function would
        // simply assign filter to its filter field.
        knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).k(K).build();
        updatedKnnQueryBuilder = (KNNQueryBuilder) knnQueryBuilder.filter(TERM_QUERY);
        assertEquals(knnQueryBuilder.fieldName(), updatedKnnQueryBuilder.fieldName());
        assertEquals(knnQueryBuilder.vector(), updatedKnnQueryBuilder.vector());
        assertEquals(knnQueryBuilder.getK(), updatedKnnQueryBuilder.getK());
        assertEquals(knnQueryBuilder.getMaxDistance(), updatedKnnQueryBuilder.getMaxDistance());
        assertEquals(knnQueryBuilder.getMinScore(), updatedKnnQueryBuilder.getMinScore());
        assertEquals(knnQueryBuilder.getMethodParameters(), updatedKnnQueryBuilder.getMethodParameters());
        assertEquals(knnQueryBuilder.isIgnoreUnmapped(), updatedKnnQueryBuilder.isIgnoreUnmapped());
        assertEquals(knnQueryBuilder.getRescoreContext(), updatedKnnQueryBuilder.getRescoreContext());
        assertEquals(knnQueryBuilder.getExpandNested(), updatedKnnQueryBuilder.getExpandNested());
        assertEquals(TERM_QUERY, updatedKnnQueryBuilder.getFilter());
    }

    public void testVisit_whenNoFilter_thenVisitorAcceptsOnlyQueryBuilder() {
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).k(K).build();
        QueryBuilderVisitor visitor = mock(QueryBuilderVisitor.class);

        knnQueryBuilder.visit(visitor);

        verify(visitor).accept(knnQueryBuilder);
        verify(visitor, never()).getChildVisitor(any());
    }

    public void testVisit_whenFilterPresent_thenVisitorTraversesFilter() {
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .filter(TERM_QUERY)
            .build();
        QueryBuilderVisitor visitor = mock(QueryBuilderVisitor.class);
        QueryBuilderVisitor subVisitor = mock(QueryBuilderVisitor.class);
        when(visitor.getChildVisitor(any())).thenReturn(subVisitor);

        knnQueryBuilder.visit(visitor);

        verify(visitor).accept(knnQueryBuilder);
        verify(visitor).getChildVisitor(org.apache.lucene.search.BooleanClause.Occur.FILTER);
        verify(subVisitor).accept(TERM_QUERY);
    }

    @SneakyThrows
    public void testTransformVectorWhenCosine() {
        // Create a builder with a vector
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(MIN_SCORE).build();

        // Mocking
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        Index dummyIndex = new Index("dummy", "dummy");

        // Use Cosine, HNSW and FAISS
        KNNMethodContext knnMethodContext = new KNNMethodContext(
            KNNEngine.FAISS,
            SpaceType.COSINESIMIL,
            new MethodComponentContext(org.opensearch.knn.common.KNNConstants.METHOD_HNSW, ImmutableMap.of())
        );
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        // Return L2 normalized query vector, since it's cosine similarity.
        final float[] normalizedVector = VectorUtil.l2normalize(Arrays.copyOf(QUERY_VECTOR, QUERY_VECTOR.length));
        when(mockKNNVectorField.transformQueryVector(QUERY_VECTOR)).thenReturn(normalizedVector);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        // Create a query
        final KNNQuery query = (KNNQuery) knnQueryBuilder.doToQuery(mockQueryShardContext);

        // Validate the transformed vector and query vector
        assertEquals(normalizedVector, query.getVector());
        assertEquals(QUERY_VECTOR, query.getOriginalQueryVector());
    }

    // Covers doEquals() and doHashCode() including all fields: fieldName, vector, k, minScore,
    // maxDistance, methodParameters, filter, ignoreUnmapped, rescoreContext, expandNested.
    // Lines 727-753 in KNNQueryBuilder.
    public void testDoEqualsAndDoHashCode() {
        // Given: two identical KNNQueryBuilders with k + filter + rescoreContext + expandNested
        KNNQueryBuilder q1 = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .filter(TERM_QUERY)
            .rescoreContext(RescoreContext.builder().oversampleFactor(2.0f).build())
            .expandNested(true)
            .build();

        KNNQueryBuilder q2 = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .filter(TERM_QUERY)
            .rescoreContext(RescoreContext.builder().oversampleFactor(2.0f).build())
            .expandNested(true)
            .build();

        // When/Then: equal objects produce equal hash codes
        assertEquals(q1, q2);
        assertEquals(q1.hashCode(), q2.hashCode());

        // Given: two builders that differ only in minScore (covers minScore in doHashCode line 750)
        KNNQueryBuilder q3 = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(0.99f).build();

        KNNQueryBuilder q4 = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).minScore(0.01f).build();

        // When/Then: different minScore produces different hash and not-equal
        assertNotEquals(q3, q4);
        assertNotEquals(q3.hashCode(), q4.hashCode());

        // Given: two builders that differ only in maxDistance (covers maxDistance in doHashCode line 749)
        KNNQueryBuilder q3b = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).maxDistance(1.0f).build();

        KNNQueryBuilder q4b = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).maxDistance(99.0f).build();

        // When/Then: different maxDistance produces different hash and not-equal
        assertNotEquals(q3b, q4b);
        assertNotEquals(q3b.hashCode(), q4b.hashCode());

        // Given: two builders that differ only in expandNested (covers expandNested in doHashCode line 752)
        KNNQueryBuilder q5 = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).k(K).expandNested(true).build();

        KNNQueryBuilder q6 = KNNQueryBuilder.builder().fieldName(FIELD_NAME).vector(QUERY_VECTOR).k(K).expandNested(false).build();

        // When/Then: different expandNested produces different hash and not-equal
        assertNotEquals(q5, q6);
        assertNotEquals(q5.hashCode(), q6.hashCode());

        // Given: two builders that differ only in rescoreContext (covers rescoreContext in doHashCode line 751)
        KNNQueryBuilder q7 = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .rescoreContext(RescoreContext.builder().oversampleFactor(2.0f).build())
            .build();

        KNNQueryBuilder q8 = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(QUERY_VECTOR)
            .k(K)
            .rescoreContext(RescoreContext.builder().oversampleFactor(5.0f).build())
            .build();

        // When/Then: different rescoreContext produces not-equal
        assertNotEquals(q7, q8);
    }

    // Covers updateQueryStats() at line 694: vectorQueryType.getQueryStatCounter().increment()
    // and line 696: vectorQueryType.getQueryWithFilterStatCounter().increment() when filter is set.
    // updateQueryStats is called from doToQuery() for every query execution. We verify the stat
    // counters are incremented by running doToQuery() and checking VectorQueryType counters.
    public void testUpdateQueryStats_whenDoToQuery_thenStatsIncremented() {
        // Given: a KNNQueryBuilder with maxDistance (VectorQueryType.MAX_DISTANCE)
        float[] queryVector = { 1.0f, 1.0f, 1.0f, 1.0f };
        KNNQueryBuilder knnQueryBuilder = KNNQueryBuilder.builder()
            .fieldName(FIELD_NAME)
            .vector(queryVector)
            .maxDistance(MAX_DISTANCE)
            .build();

        Index dummyIndex = new Index("dummy", "dummy");
        QueryShardContext mockQueryShardContext = mock(QueryShardContext.class);
        KNNVectorFieldType mockKNNVectorField = mockFieldTypeWithDefaultSpec();
        IndexSettings indexSettings = mock(IndexSettings.class);
        when(mockQueryShardContext.index()).thenReturn(dummyIndex);
        when(mockKNNVectorField.getVectorDataType()).thenReturn(VectorDataType.FLOAT);
        when(mockKNNVectorField.transformQueryVector(queryVector)).thenReturn(queryVector);
        when(mockQueryShardContext.fieldMapper(anyString())).thenReturn(mockKNNVectorField);
        MethodComponentContext methodComponentContext = new MethodComponentContext(
            org.opensearch.knn.common.KNNConstants.METHOD_HNSW,
            ImmutableMap.of()
        );
        KNNMethodContext knnMethodContext = new KNNMethodContext(KNNEngine.LUCENE, SpaceType.L2, methodComponentContext);
        when(mockKNNVectorField.getKnnMappingConfig()).thenReturn(getMappingConfigForMethodMapping(knnMethodContext, 4));
        when(mockQueryShardContext.getIndexSettings()).thenReturn(indexSettings);
        when(indexSettings.getMaxResultWindow()).thenReturn(1000);

        // When: record stat counter before, execute doToQuery, record stat counter after
        long countBefore = VectorQueryType.MAX_DISTANCE.getQueryStatCounter().getCount();
        knnQueryBuilder.doToQuery(mockQueryShardContext);
        long countAfter = VectorQueryType.MAX_DISTANCE.getQueryStatCounter().getCount();

        // Then: stat counter was incremented by 1
        assertEquals(countBefore + 1, countAfter);
    }
}
