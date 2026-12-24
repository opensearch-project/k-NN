/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.query;

import com.google.common.collect.Comparators;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import lombok.SneakyThrows;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.index.memory.MemoryIndex;
import org.apache.lucene.search.Explanation;
import org.apache.lucene.index.BinaryDocValues;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.FilterLeafReader;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.SegmentCommitInfo;
import org.apache.lucene.index.SegmentInfo;
import org.apache.lucene.index.SegmentReader;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.FilteredDocIdSetIterator;
import org.apache.lucene.search.Scorer;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.Weight;
import org.apache.lucene.search.join.BitSetProducer;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.BitSet;
import org.apache.lucene.util.Bits;
import org.apache.lucene.util.BytesRef;
import org.apache.lucene.util.FixedBitSet;
import org.apache.lucene.util.StringHelper;
import org.apache.lucene.util.Version;
import org.mockito.MockedConstruction;
import org.mockito.MockedStatic;
import org.mockito.Mockito;
import org.opensearch.knn.common.FieldInfoExtractor;
import org.opensearch.knn.index.KNNSettings;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.codec.KNN990Codec.QuantizationConfigKNNCollector;
import org.opensearch.knn.index.codec.KNNCodecVersion;
import org.opensearch.knn.index.codec.util.KNNCodecUtil;
import org.opensearch.knn.index.codec.util.KNNVectorAsCollectionOfFloatsSerializer;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.engine.KNNMethodConfigContext;
import org.opensearch.knn.index.engine.KNNMethodContext;
import org.opensearch.knn.index.engine.MethodComponentContext;
import org.opensearch.knn.index.util.IndexHyperParametersUtil;
import org.opensearch.knn.index.quantizationservice.QuantizationService;
import org.opensearch.knn.index.query.exactsearch.ExactSearcher;
import org.opensearch.knn.index.vectorvalues.KNNVectorValues;
import org.opensearch.knn.index.vectorvalues.KNNVectorValuesFactory;
import org.opensearch.knn.index.vectorvalues.TestVectorValues;
import org.opensearch.knn.indices.ModelDao;
import org.opensearch.knn.indices.ModelMetadata;
import org.opensearch.knn.indices.ModelState;
import org.opensearch.knn.jni.JNIService;
import org.opensearch.knn.quantization.enums.ScalarQuantizationType;
import org.opensearch.knn.quantization.models.quantizationParams.QuantizationParams;
import org.opensearch.knn.quantization.models.quantizationParams.ScalarQuantizationParams;
import org.opensearch.knn.quantization.models.quantizationState.OneBitScalarQuantizationState;
import org.opensearch.knn.quantization.models.quantizationState.QuantizationState;

import java.io.IOException;
import java.lang.reflect.Field;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Collectors;

import static java.util.Collections.emptyMap;
import static org.apache.lucene.search.DocIdSetIterator.NO_MORE_DOCS;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyFloat;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyMap;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.ArgumentMatchers.isNull;
import static org.mockito.Mockito.doNothing;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockStatic;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.opensearch.knn.KNNRestTestCase.INDEX_NAME;
import static org.opensearch.knn.common.KNNConstants.INDEX_DESCRIPTION_PARAMETER;
import static org.opensearch.knn.common.KNNConstants.KNN_ENGINE;
import static org.opensearch.knn.common.KNNConstants.MODEL_ID;
import static org.opensearch.knn.common.KNNConstants.METHOD_HNSW;
import static org.opensearch.knn.common.KNNConstants.METHOD_PARAMETER_EF_SEARCH;
import static org.opensearch.knn.common.KNNConstants.PARAMETERS;
import static org.opensearch.knn.common.KNNConstants.SPACE_TYPE;
import static org.opensearch.knn.common.KNNConstants.VECTOR_DATA_TYPE_FIELD;
import static org.opensearch.knn.utils.TopDocsTestUtils.buildTopDocs;

public class KNNWeightTests extends KNNWeightTestCase {
    public void testScaleEfSearchForFilter() {
        final FieldInfo hnswField = mock(FieldInfo.class);
        when(hnswField.attributes()).thenReturn(
            Map.of(PARAMETERS, "{\"name\":\"hnsw\",\"parameters\":{\"ef_search\":256,\"ef_construction\":128,\"m\":16}}")
        );
        final FieldInfo ivfField = mock(FieldInfo.class);
        when(ivfField.attributes()).thenReturn(Map.of(PARAMETERS, "{\"name\":\"ivf\",\"parameters\":{\"nlist\":4,\"nprobes\":2}}"));
        final FieldInfo noParametersField = mock(FieldInfo.class);
        when(noParametersField.attributes()).thenReturn(Map.of());

        // ef_search 100 already covers k / selectivity = 10 / 0.2 = 50: unchanged, other parameters kept
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, 100, "nprobes", 3),
            DefaultKNNWeight.scaleEfSearchForFilter(Map.of(METHOD_PARAMETER_EF_SEARCH, 100, "nprobes", 3), hnswField, 10, 2_000, 10_000)
        );
        // Raised to k / selectivity = 100 / 0.2 = 500
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, 500),
            DefaultKNNWeight.scaleEfSearchForFilter(Map.of(METHOD_PARAMETER_EF_SEARCH, 100), hnswField, 100, 2_000, 10_000)
        );
        // Rounded up: 10 / 0.3 = 33.3 -> 34
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, 34),
            DefaultKNNWeight.scaleEfSearchForFilter(Map.of(METHOD_PARAMETER_EF_SEARCH, 20), hnswField, 10, 3_000, 10_000)
        );
        // No query ef_search: starts from the ef_search the graph was built with (256), raised to 100 / 0.1 = 1000
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, 1_000),
            DefaultKNNWeight.scaleEfSearchForFilter(null, hnswField, 100, 10_000, 100_000)
        );
        // Capped at the filter cardinality: 100 / 0.005 = 20000 -> 500
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, 500),
            DefaultKNNWeight.scaleEfSearchForFilter(Map.of(METHOD_PARAMETER_EF_SEARCH, 100), hnswField, 100, 500, 100_000)
        );
        // Never below ef_search, even when the cardinality is smaller than it
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, 2_000),
            DefaultKNNWeight.scaleEfSearchForFilter(Map.of(METHOD_PARAMETER_EF_SEARCH, 2_000), hnswField, 100, 1_000, 100_000)
        );
        assertEquals(Map.of(METHOD_PARAMETER_EF_SEARCH, 256), DefaultKNNWeight.scaleEfSearchForFilter(null, hnswField, 100, 200, 100_000));
        // k * maxDoc would overflow an int
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, 1_000_000),
            DefaultKNNWeight.scaleEfSearchForFilter(
                Map.of(METHOD_PARAMETER_EF_SEARCH, 100),
                hnswField,
                10_000,
                1_000_000,
                Integer.MAX_VALUE
            )
        );
        // No ef_search to scale: parameters are passed through untouched
        assertNull(DefaultKNNWeight.scaleEfSearchForFilter(null, ivfField, 10, 2_000, 10_000));
        assertNull(DefaultKNNWeight.scaleEfSearchForFilter(null, noParametersField, 10, 2_000, 10_000));
        final Map<String, ?> nprobes = Map.of("nprobes", 3);
        assertSame(nprobes, DefaultKNNWeight.scaleEfSearchForFilter(nprobes, ivfField, 10, 2_000, 10_000));
    }

    @SneakyThrows
    public void testScaleEfSearchForFilter_whenFieldHasDefaultFaissHnswParameters_thenReadsDefaultEfSearch() {
        // The PARAMETERS attribute exactly as FaissFieldStrategy writes it for a mapping without ef_search
        final KNNMethodContext knnMethodContext = new KNNMethodContext(
            KNNEngine.FAISS,
            SpaceType.L2,
            new MethodComponentContext(METHOD_HNSW, Map.of())
        );
        final KNNMethodConfigContext knnMethodConfigContext = KNNMethodConfigContext.builder()
            .versionCreated(org.opensearch.Version.CURRENT)
            .dimension(8)
            .vectorDataType(VectorDataType.FLOAT)
            .build();
        final Map<String, Object> libraryParameters = KNNEngine.FAISS.getKNNLibraryIndexingContext(knnMethodContext, knnMethodConfigContext)
            .getLibraryParameters();
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.attributes()).thenReturn(Map.of(PARAMETERS, XContentFactory.jsonBuilder().map(libraryParameters).toString()));

        // k / selectivity = 10 / 0.5 = 20 is below the default, so the default ef_search is passed as is
        final int defaultEfSearch = IndexHyperParametersUtil.getHNSWEFSearchValue(org.opensearch.Version.CURRENT);
        assertEquals(
            Map.of(METHOD_PARAMETER_EF_SEARCH, defaultEfSearch),
            DefaultKNNWeight.scaleEfSearchForFilter(null, fieldInfo, 10, 50_000, 100_000)
        );
    }

    public void testIsExactSearchCheaperThanFilteredAnn() {
        final FieldInfo hnswField = mock(FieldInfo.class);
        when(hnswField.attributes()).thenReturn(
            Map.of(PARAMETERS, "{\"name\":\"hnsw\",\"parameters\":{\"ef_search\":256,\"ef_construction\":128,\"m\":16}}")
        );
        final FieldInfo ivfField = mock(FieldInfo.class);
        when(ivfField.attributes()).thenReturn(Map.of(PARAMETERS, "{\"name\":\"ivf\",\"parameters\":{\"nlist\":4,\"nprobes\":2}}"));

        // 1% filter: ef_search is raised to 100 / 0.01 = 10000, and 10 * 10000 > 10000 filtered docs
        assertTrue(DefaultKNNWeight.isExactSearchCheaperThanFilteredAnn(null, hnswField, 100, 10_000, 1_000_000));
        // 5% filter: ef_search 2000, and 10 * 2000 < 50000 filtered docs
        assertFalse(DefaultKNNWeight.isExactSearchCheaperThanFilteredAnn(null, hnswField, 100, 50_000, 1_000_000));
        // A query ef_search that is not raised still counts
        assertTrue(
            DefaultKNNWeight.isExactSearchCheaperThanFilteredAnn(Map.of(METHOD_PARAMETER_EF_SEARCH, 2_000), hnswField, 10, 19_999, 20_000)
        );
        // Exactly a tenth of the cardinality stays on ANN, one more doc of ef_search goes exact
        assertFalse(
            DefaultKNNWeight.isExactSearchCheaperThanFilteredAnn(Map.of(METHOD_PARAMETER_EF_SEARCH, 100), hnswField, 10, 1_000, 10_000)
        );
        assertTrue(
            DefaultKNNWeight.isExactSearchCheaperThanFilteredAnn(Map.of(METHOD_PARAMETER_EF_SEARCH, 100), hnswField, 10, 999, 10_000)
        );
        // No ef_search to compare: stays on ANN
        assertFalse(DefaultKNNWeight.isExactSearchCheaperThanFilteredAnn(null, ivfField, 10, 100, 10_000));
    }

    public void testSearchLeaf_whenFilteredEfSearchExceedsTenthOfCardinality_thenExactSearch() throws IOException {
        try (
            MockedStatic<FieldInfoExtractor> fieldInfoExtractorMockedStatic = mockStatic(FieldInfoExtractor.class);
            MockedStatic<BitSet> bitSetMockedStatic = Mockito.mockStatic(BitSet.class)
        ) {
            final ExactSearcher mockedExactSearcher = mock(ExactSearcher.class);
            KNNWeight.initialize(null, mockedExactSearcher);
            final int maxDoc = 1_000_000;
            final int cardinality = 2_000;
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mockSegmentReader();
            when(leafReaderContext.reader()).thenReturn(reader);
            when(reader.maxDoc()).thenReturn(maxDoc);
            when(reader.getLiveDocs()).thenReturn(mock(Bits.class));

            final Weight filterQueryWeight = mock(Weight.class);
            final Scorer filterScorer = mock(Scorer.class);
            when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
            when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(cardinality));
            final BitSet filteredBitSet = mock(BitSet.class);
            when(filteredBitSet.cardinality()).thenReturn(cardinality);
            bitSetMockedStatic.when(() -> BitSet.of(any(FilteredDocIdSetIterator.class), eq(maxDoc))).thenReturn(filteredBitSet);

            // 2000 * 2048 distance computations is above MAX_DISTANCE_COMPUTATIONS, so only the ef_search rule applies
            final KNNQuery mockKnnQuery = mock(KNNQuery.class);
            when(mockKnnQuery.getQueryDimension()).thenReturn(2048);
            when(mockKnnQuery.getField()).thenReturn(FIELD_NAME);
            when(mockKnnQuery.getK()).thenReturn(10);
            when(mockKnnQuery.getRadius()).thenReturn(null);
            when(mockKnnQuery.getIndexName()).thenReturn(INDEX_NAME);
            knnSettingsMockedStatic.when(() -> KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME)).thenReturn(-1);

            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.attributes()).thenReturn(
                Map.of(KNN_ENGINE, KNNEngine.FAISS.getName(), PARAMETERS, "{\"name\":\"hnsw\",\"parameters\":{\"ef_search\":100}}")
            );
            fieldInfoExtractorMockedStatic.when(() -> FieldInfoExtractor.getFieldInfo(reader, FIELD_NAME)).thenReturn(fieldInfo);
            when(mockedExactSearcher.searchLeaf(eq(leafReaderContext), any())).thenReturn(buildTopDocs(DOC_ID_TO_SCORES));

            // ef_search is raised to min(10 / 0.002, 2000) = 2000, and 10 * 2000 > 2000 filtered docs
            final KNNWeight knnWeight = new DefaultKNNWeight(mockKnnQuery, 1, filterQueryWeight);
            final PerLeafResult result = knnWeight.searchLeaf(leafReaderContext, 10);

            assertEquals(PerLeafResult.SearchMode.EXACT_SEARCH, result.getSearchMode());
            verify(mockedExactSearcher).searchLeaf(eq(leafReaderContext), any());
            jniServiceMockedStatic.verifyNoInteractions();
        }
    }

    public void testSearchUsesWrappedFieldView() throws IOException {
        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, null);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, 1.0f, null);
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader segmentReader = mock(SegmentReader.class);
        final FieldInfos underlyingFieldInfos = mock(FieldInfos.class);
        when(segmentReader.getFieldInfos()).thenReturn(underlyingFieldInfos);
        when(underlyingFieldInfos.fieldInfo(FIELD_NAME)).thenReturn(mock(FieldInfo.class));
        final LeafReader filteredReader = new FilterLeafReader(segmentReader) {
            @Override
            public FieldInfos getFieldInfos() {
                return new FieldInfos(new FieldInfo[0]);
            }

            @Override
            public CacheHelper getCoreCacheHelper() {
                return null;
            }

            @Override
            public CacheHelper getReaderCacheHelper() {
                return null;
            }
        };
        when(leafReaderContext.reader()).thenReturn(filteredReader);

        assertEquals(0, knnWeight.searchLeaf(leafReaderContext, K).getResult().scoreDocs.length);
        assertEquals(0, knnWeight.approximateSearch(leafReaderContext, null, 0, K).scoreDocs.length);
        assertEquals(0, knnWeight.exactSearch(leafReaderContext, mock(ExactSearcher.ExactSearcherContext.class)).scoreDocs.length);
        assertFalse(knnWeight.explain(leafReaderContext, 0).isMatch());
        assertFalse(knnWeight.explain(leafReaderContext, 0, 1.0f).isMatch());
    }

    @SneakyThrows
    public void testQueryResultScoreNmslib() {
        for (SpaceType space : List.of(SpaceType.L2, SpaceType.L1, SpaceType.COSINESIMIL, SpaceType.INNER_PRODUCT, SpaceType.LINF)) {
            testQueryScore(
                space::scoreTranslation,
                SEGMENT_FILES_NMSLIB,
                Map.of(SPACE_TYPE, space.getValue(), KNN_ENGINE, KNNEngine.NMSLIB.getName())
            );
        }
    }

    @SneakyThrows
    public void testQueryResultScoreFaiss() {
        testQueryScore(
            SpaceType.L2::scoreTranslation,
            SEGMENT_FILES_FAISS,
            Map.of(
                SPACE_TYPE,
                SpaceType.L2.getValue(),
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
            )
        );
        // score translation for Faiss and inner product is different from default defined in Space enum
        testQueryScore(
            rawScore -> SpaceType.INNER_PRODUCT.scoreTranslation(-1 * rawScore),
            SEGMENT_FILES_FAISS,
            Map.of(
                SPACE_TYPE,
                SpaceType.INNER_PRODUCT.getValue(),
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
            )
        );

        // multi field
        testQueryScore(
            rawScore -> SpaceType.INNER_PRODUCT.scoreTranslation(-1 * rawScore),
            SEGMENT_MULTI_FIELD_FILES_FAISS,
            Map.of(
                SPACE_TYPE,
                SpaceType.INNER_PRODUCT.getValue(),
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
            )
        );
    }

    @SneakyThrows
    public void testQueryScoreForFaissWithModel() {
        SpaceType spaceType = SpaceType.L2;
        final Function<Float, Float> scoreTranslator = spaceType::scoreTranslation;
        final String modelId = "modelId";
        jniServiceMockedStatic.when(() -> JNIService.queryIndex(anyLong(), any(), eq(K), isNull(), any(), any(), anyInt(), any()))
            .thenReturn(getKNNQueryResults());

        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, (BitSetProducer) null);

        ModelDao modelDao = mock(ModelDao.class);
        ModelMetadata modelMetadata = mock(ModelMetadata.class);
        when(modelMetadata.getKnnEngine()).thenReturn(KNNEngine.FAISS);
        when(modelMetadata.getSpaceType()).thenReturn(spaceType);
        when(modelMetadata.getState()).thenReturn(ModelState.CREATED);
        when(modelMetadata.getVectorDataType()).thenReturn(VectorDataType.DEFAULT);
        when(modelMetadata.getMethodComponentContext()).thenReturn(new MethodComponentContext("ivf", emptyMap()));
        when(modelDao.getMetadata(eq("modelId"))).thenReturn(modelMetadata);

        KNNWeight.initialize(modelDao);
        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);
        final SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            true,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(SEGMENT_FILES_FAISS);
        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        final Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(Map.of());
        when(fieldInfo.getAttribute(eq(MODEL_ID))).thenReturn(modelId);

        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());

        final List<Integer> actualDocIds = new ArrayList();
        final Map<Integer, Float> translatedScores = getTranslatedScores(scoreTranslator);
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(translatedScores.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    @SneakyThrows
    public void testQueryScoreForFaissWithNonExistingModel() {
        SpaceType spaceType = SpaceType.L2;
        final String modelId = "modelId";

        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, null);

        ModelDao modelDao = mock(ModelDao.class);
        ModelMetadata modelMetadata = mock(ModelMetadata.class);
        when(modelMetadata.getKnnEngine()).thenReturn(KNNEngine.FAISS);
        when(modelMetadata.getSpaceType()).thenReturn(spaceType);

        KNNWeight.initialize(modelDao);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, 0.0f, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);

        final Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(Map.of());
        when(fieldInfo.getAttribute(eq(MODEL_ID))).thenReturn(modelId);

        RuntimeException ex = expectThrows(RuntimeException.class, () -> knnWeight.scorer(leafReaderContext));
        assertEquals(String.format(Locale.ROOT, "Model \"%s\" is not created.", modelId), ex.getMessage());
    }

    @SneakyThrows
    public void testScorer_whenNoVectorFieldsInDocument_thenEmptyScorerIsReturned() {
        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, null);
        KNNWeight.initialize(null);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, 0.0f, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);

        final SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            false,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(Set.of());
        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        final Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        // When no knn fields are available , field info for vector field will be null
        when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(null);
        final Scorer knnScorer = knnWeight.scorer(leafReaderContext);
        assertEmptyScorer(knnScorer);
    }

    @SneakyThrows
    public void testEmptyQueryResults() {
        final KNNQueryResult[] knnQueryResults = new KNNQueryResult[] {};
        jniServiceMockedStatic.when(() -> JNIService.queryIndex(anyLong(), any(), eq(K), isNull(), any(), any(), anyInt(), any()))
            .thenReturn(knnQueryResults);

        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, null);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, 0.0f, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);
        final SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            true,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(SEGMENT_FILES_DEFAULT);
        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        final Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);

        final Scorer knnScorer = knnWeight.scorer(leafReaderContext);
        assertEmptyScorer(knnScorer);
    }

    @SneakyThrows
    public static void assertEmptyScorer(Scorer knnScorer) {
        final DocIdSetIterator iterator = knnScorer.iterator();
        assertEquals(-1, iterator.docID());
        assertEquals(NO_MORE_DOCS, iterator.nextDoc());
    }

    @SneakyThrows
    public void testScorer_whenNoFilterBinary_thenSuccess() {
        validateScorer_whenNoFilter_thenSuccess(true);
    }

    @SneakyThrows
    public void testScorer_whenNoFilter_thenSuccess() {
        validateScorer_whenNoFilter_thenSuccess(false);
    }

    private void validateScorer_whenNoFilter_thenSuccess(final boolean isBinary) throws IOException {
        // Given
        int k = 3;
        jniServiceMockedStatic.when(
            () -> JNIService.queryIndex(anyLong(), eq(QUERY_VECTOR), eq(k), eq(HNSW_METHOD_PARAMETERS), any(), any(), anyInt(), any())
        ).thenReturn(getFilteredKNNQueryResults());

        jniServiceMockedStatic.when(
            () -> JNIService.queryBinaryIndex(
                anyLong(),
                eq(BYTE_QUERY_VECTOR),
                eq(k),
                eq(HNSW_METHOD_PARAMETERS),
                any(),
                any(),
                anyInt(),
                any()
            )
        ).thenReturn(getFilteredKNNQueryResults());
        final SegmentReader reader = mockSegmentReader();
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final KNNQuery query = isBinary
            ? KNNQuery.builder()
                .field(FIELD_NAME)
                .byteQueryVector(BYTE_QUERY_VECTOR)
                .k(k)
                .indexName(INDEX_NAME)
                .filterQuery(FILTER_QUERY)
                .methodParameters(HNSW_METHOD_PARAMETERS)
                .vectorDataType(VectorDataType.BINARY)
                .build()
            : KNNQuery.builder()
                .field(FIELD_NAME)
                .queryVector(QUERY_VECTOR)
                .k(k)
                .indexName(INDEX_NAME)
                .filterQuery(FILTER_QUERY)
                .methodParameters(HNSW_METHOD_PARAMETERS)
                .vectorDataType(VectorDataType.FLOAT)
                .build();

        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, null);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        final Map<String, String> attributesMap = ImmutableMap.of(
            KNN_ENGINE,
            KNNEngine.FAISS.getName(),
            PARAMETERS,
            String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
        );

        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(attributesMap);

        // When
        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);

        // Then
        assertNotNull(knnScorer);
        if (isBinary) {
            jniServiceMockedStatic.verify(
                () -> JNIService.queryBinaryIndex(
                    anyLong(),
                    eq(BYTE_QUERY_VECTOR),
                    eq(k),
                    eq(HNSW_METHOD_PARAMETERS),
                    any(),
                    any(),
                    anyInt(),
                    any()
                ),
                times(1)
            );
        } else {
            jniServiceMockedStatic.verify(
                () -> JNIService.queryIndex(anyLong(), eq(QUERY_VECTOR), eq(k), eq(HNSW_METHOD_PARAMETERS), any(), any(), anyInt(), any()),
                times(1)
            );
        }
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenDoingANN_thenSuccess() {
        validateANNWithFilterQuery_whenDoingANN_thenSuccess(false, HNSW_METHOD_PARAMETERS, HNSW_METHOD_PARAMETERS);
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenEfSearchBelowKOverSelectivity_thenRaisesEfSearch() {
        // 6 of 7 docs pass with k = 3: ef_search 1 (searched as k = 3) is raised to ceil(3 * 7 / 6) = 4
        validateANNWithFilterQuery_whenDoingANN_thenSuccess(
            false,
            Map.of(METHOD_PARAMETER_EF_SEARCH, 1),
            Map.of(METHOD_PARAMETER_EF_SEARCH, 4)
        );
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenDoingANNBinary_thenSuccess() {
        validateANNWithFilterQuery_whenDoingANN_thenSuccess(true, HNSW_METHOD_PARAMETERS, HNSW_METHOD_PARAMETERS);
    }

    @SneakyThrows
    public void testScorerWithQuantizedVector() {
        // Given
        int k = 3;
        byte[] quantizedVector = new byte[] { 1, 2, 3 }; // Mocked quantized vector
        float[] queryVector = new float[] { 0.1f, 0.3f };

        // Mock the JNI service to return KNNQueryResults
        KNNQueryResult[] knnQueryResults = new KNNQueryResult[] {
            new KNNQueryResult(1, 10.0f), // Mock result with id 1 and score 10
            new KNNQueryResult(2, 20.0f)  // Mock result with id 2 and score 20
        };
        jniServiceMockedStatic.when(
            () -> JNIService.queryBinaryIndex(anyLong(), eq(quantizedVector), eq(k), any(), any(), any(), anyInt(), any())
        ).thenReturn(knnQueryResults);

        KNNEngine knnEngine = mock(KNNEngine.class);
        when(knnEngine.score(anyFloat(), eq(SpaceType.HAMMING))).thenAnswer(invocation -> {
            Float score = invocation.getArgument(0);
            return 1 / (1 + score);
        });

        // Build the KNNQuery object
        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(queryVector)
            .k(k)
            .indexName(INDEX_NAME)
            .vectorDataType(VectorDataType.BINARY) // Simulate binary vector type for quantization
            .build();

        final float boost = 1.0F;
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);

        when(fieldInfo.attributes()).thenReturn(Map.of(KNN_ENGINE, KNNEngine.FAISS.getName(), SPACE_TYPE, SpaceType.HAMMING.getValue()));

        FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);
        Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        when(path.toString()).thenReturn("/fake/directory");

        SegmentInfo segmentInfo = new SegmentInfo(
            directory,  // The directory where the segment is stored
            Version.LATEST,  // Lucene version
            Version.LATEST,  // Version of the segment info
            "0",  // Segment name
            100,  // Max document count for this segment
            false,  // Is this a compound file segment
            false,  // Is this a merged segment
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),  // Diagnostics map
            new byte[StringHelper.ID_LENGTH],  // Segment ID
            Map.of(),  // Attributes
            Sort.RELEVANCE  // Default sort order
        );

        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);

        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        try (MockedStatic<KNNCodecUtil> knnCodecUtilMockedStatic = mockStatic(KNNCodecUtil.class)) {
            List<String> engineFiles = List.of("_0_1_target_field.faiss");
            knnCodecUtilMockedStatic.when(() -> KNNCodecUtil.getEngineFiles(anyString(), anyString(), eq(segmentInfo)))
                .thenReturn(engineFiles);

            try (MockedStatic<SegmentLevelQuantizationUtil> quantizationUtilMockedStatic = mockStatic(SegmentLevelQuantizationUtil.class)) {
                quantizationUtilMockedStatic.when(() -> SegmentLevelQuantizationUtil.quantizeVector(any(), any()))
                    .thenReturn(quantizedVector);

                // When: Call the scorer method
                final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);

                // Then: Ensure scorer is not null
                assertNotNull(knnScorer);

                // Verify that JNIService.queryBinaryIndex is called with the quantized vector
                jniServiceMockedStatic.verify(
                    () -> JNIService.queryBinaryIndex(anyLong(), eq(quantizedVector), eq(k), any(), any(), any(), anyInt(), any()),
                    times(1)
                );

                // Iterate over the results and ensure they are scored with SpaceType.HAMMING
                final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
                assertNotNull(docIdSetIterator);
                while (docIdSetIterator.nextDoc() != DocIdSetIterator.NO_MORE_DOCS) {
                    int docId = docIdSetIterator.docID();
                    float expectedScore = knnEngine.score(knnQueryResults[docId - 1].getScore(), SpaceType.HAMMING);
                    float actualScore = knnScorer.score();
                    // Check if the score is calculated using HAMMING
                    assertEquals(expectedScore, actualScore, 0.01f); // Tolerance for floating-point comparison
                }
            }
        }
    }

    public void validateANNWithFilterQuery_whenDoingANN_thenSuccess(
        final boolean isBinary,
        final Map<String, ?> queryMethodParameters,
        final Map<String, ?> expectedMethodParameters
    ) throws IOException {
        // Given
        int k = 3;
        final int[] filterDocIds = new int[] { 0, 1, 2, 3, 4, 5 };
        FixedBitSet filterBitSet = new FixedBitSet(filterDocIds.length);
        for (int docId : filterDocIds) {
            filterBitSet.set(docId);
        }
        if (isBinary) {
            jniServiceMockedStatic.when(
                () -> JNIService.queryBinaryIndex(
                    anyLong(),
                    eq(BYTE_QUERY_VECTOR),
                    eq(k),
                    eq(expectedMethodParameters),
                    any(),
                    eq(filterBitSet.getBits()),
                    anyInt(),
                    any()
                )
            ).thenReturn(getFilteredKNNQueryResults());
        } else {
            jniServiceMockedStatic.when(
                () -> JNIService.queryIndex(
                    anyLong(),
                    eq(QUERY_VECTOR),
                    eq(k),
                    eq(expectedMethodParameters),
                    any(),
                    eq(filterBitSet.getBits()),
                    anyInt(),
                    any()
                )
            ).thenReturn(getFilteredKNNQueryResults());
        }

        final Bits liveDocsBits = mock(Bits.class);
        for (int filterDocId : filterDocIds) {
            when(liveDocsBits.get(filterDocId)).thenReturn(true);
        }
        when(liveDocsBits.length()).thenReturn(1000);

        final SegmentReader reader = mockSegmentReader();
        when(reader.maxDoc()).thenReturn(filterDocIds.length + 1);
        when(reader.getLiveDocs()).thenReturn(liveDocsBits);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final KNNQuery query = isBinary
            ? KNNQuery.builder()
                .field(FIELD_NAME)
                .byteQueryVector(BYTE_QUERY_VECTOR)
                .vectorDataType(VectorDataType.BINARY)
                .k(k)
                .indexName(INDEX_NAME)
                .filterQuery(FILTER_QUERY)
                .methodParameters(queryMethodParameters)
                .build()
            : KNNQuery.builder()
                .field(FIELD_NAME)
                .queryVector(QUERY_VECTOR)
                .k(k)
                .indexName(INDEX_NAME)
                .filterQuery(FILTER_QUERY)
                .methodParameters(queryMethodParameters)
                .build();

        final Weight filterQueryWeight = mock(Weight.class);
        final Scorer filterScorer = mock(Scorer.class);
        when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
        // Just to make sure that we are not hitting the exact search condition
        when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(filterDocIds.length + 1));

        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        final Map<String, String> attributesMap = ImmutableMap.of(
            KNN_ENGINE,
            KNNEngine.FAISS.getName(),
            SPACE_TYPE,
            isBinary ? SpaceType.HAMMING.getValue() : SpaceType.L2.getValue()
        );

        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(attributesMap);

        // When
        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);

        // Then
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(FILTERED_DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());

        if (isBinary) {
            jniServiceMockedStatic.verify(
                () -> JNIService.queryBinaryIndex(
                    anyLong(),
                    eq(BYTE_QUERY_VECTOR),
                    eq(k),
                    eq(expectedMethodParameters),
                    any(),
                    any(),
                    anyInt(),
                    any()
                ),
                times(1)
            );
        } else {
            jniServiceMockedStatic.verify(
                () -> JNIService.queryIndex(
                    anyLong(),
                    eq(QUERY_VECTOR),
                    eq(k),
                    eq(expectedMethodParameters),
                    any(),
                    any(),
                    anyInt(),
                    any()
                ),
                times(1)
            );
        }

        final List<Integer> actualDocIds = new ArrayList<>();
        final Map<Integer, Float> translatedScores = getTranslatedScores(SpaceType.L2::scoreTranslation);
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(translatedScores.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenFiltersMatchAllDocs_thenSuccess() {
        // Given
        int k = 3;
        final int[] filterDocIds = new int[] { 0, 1, 2, 3, 4, 5 };
        FixedBitSet filterBitSet = new FixedBitSet(filterDocIds.length);
        for (int docId : filterDocIds) {
            filterBitSet.set(docId);
        }

        jniServiceMockedStatic.when(
            () -> JNIService.queryIndex(anyLong(), eq(QUERY_VECTOR), eq(k), eq(HNSW_METHOD_PARAMETERS), any(), eq(null), anyInt(), any())
        ).thenReturn(getFilteredKNNQueryResults());

        final Bits liveDocsBits = mock(Bits.class);
        for (int filterDocId : filterDocIds) {
            when(liveDocsBits.get(filterDocId)).thenReturn(true);
        }
        when(liveDocsBits.length()).thenReturn(1000);

        final SegmentReader reader = mockSegmentReader();
        when(reader.maxDoc()).thenReturn(filterDocIds.length);
        when(reader.getLiveDocs()).thenReturn(liveDocsBits);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(QUERY_VECTOR)
            .k(k)
            .indexName(INDEX_NAME)
            .filterQuery(FILTER_QUERY)
            .methodParameters(HNSW_METHOD_PARAMETERS)
            .build();

        final Weight filterQueryWeight = mock(Weight.class);
        final Scorer filterScorer = mock(Scorer.class);
        when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
        // Just to make sure that we are not hitting the exact search condition
        when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(filterDocIds.length + 1));

        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        final Map<String, String> attributesMap = ImmutableMap.of(
            KNN_ENGINE,
            KNNEngine.FAISS.getName(),
            SPACE_TYPE,
            SpaceType.L2.getValue()
        );

        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(attributesMap);

        // When
        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);

        // Then
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(FILTERED_DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());

        jniServiceMockedStatic.verify(
            () -> JNIService.queryIndex(anyLong(), eq(QUERY_VECTOR), eq(k), eq(HNSW_METHOD_PARAMETERS), any(), any(), anyInt(), any()),
            times(1)
        );

        final List<Integer> actualDocIds = new ArrayList<>();
        final Map<Integer, Float> translatedScores = getTranslatedScores(SpaceType.L2::scoreTranslation);
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(translatedScores.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    protected SegmentReader mockSegmentReader() {
        Path path = mock(Path.class);

        FSDirectory directory = mock(FSDirectory.class);
        when(directory.getDirectory()).thenReturn(path);

        SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            true,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(SEGMENT_FILES_FAISS);
        SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);

        SegmentReader reader = mock(SegmentReader.class);
        when(reader.directory()).thenReturn(directory);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);
        return reader;
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenExactSearch_thenSuccess() {
        validateANNWithFilterQuery_whenExactSearch_thenSuccess(false);
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenExactSearchBinary_thenSuccess() {
        validateANNWithFilterQuery_whenExactSearch_thenSuccess(true);
    }

    public void validateANNWithFilterQuery_whenExactSearch_thenSuccess(final boolean isBinary) throws IOException {
        try (MockedStatic<KNNVectorValuesFactory> valuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            KNNWeight.initialize(null);
            float[] vector = new float[] { 0.1f, 0.3f };
            byte[] byteVector = new byte[] { 1, 3 };
            int filterDocId = 0;
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final KNNQuery query = isBinary
                ? new KNNQuery(FIELD_NAME, BYTE_QUERY_VECTOR, K, INDEX_NAME, FILTER_QUERY, null, VectorDataType.BINARY, null)
                : new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, FILTER_QUERY, null, null);
            final Weight filterQueryWeight = mock(Weight.class);
            final Scorer filterScorer = mock(Scorer.class);
            when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
            // scorer will return 2 documents
            when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(1));
            when(reader.maxDoc()).thenReturn(2);
            final Bits liveDocsBits = mock(Bits.class);
            when(reader.getLiveDocs()).thenReturn(liveDocsBits);
            when(liveDocsBits.get(filterDocId)).thenReturn(true);

            final float boost = (float) randomDoubleBetween(0, 10, true);
            final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);
            final Map<String, String> attributesMap = ImmutableMap.of(
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                VECTOR_DATA_TYPE_FIELD,
                isBinary ? VectorDataType.BINARY.getValue() : VectorDataType.FLOAT.getValue(),
                SPACE_TYPE,
                isBinary ? SpaceType.HAMMING.getValue() : SpaceType.L2.getValue()
            );
            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
            when(fieldInfo.attributes()).thenReturn(attributesMap);

            // mocks to support version-aware quantization parameters
            final SegmentCommitInfo segmentCommitInfo = mock(SegmentCommitInfo.class);
            final SegmentInfo segmentInfo = mock(SegmentInfo.class);
            try {
                Field infoField = SegmentCommitInfo.class.getDeclaredField("info");
                infoField.setAccessible(true);
                infoField.set(segmentCommitInfo, segmentInfo);
            } catch (Exception ignored) {}
            when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);
            when(segmentInfo.getVersion()).thenReturn(Version.LATEST);

            when(fieldInfo.getAttribute(VECTOR_DATA_TYPE_FIELD)).thenReturn(
                isBinary ? VectorDataType.BINARY.getValue() : VectorDataType.FLOAT.getValue()
            );

            if (isBinary) {
                when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.HAMMING.getValue());
            } else {
                when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.L2.getValue());
            }
            when(fieldInfo.getName()).thenReturn(FIELD_NAME);

            if (isBinary) {
                final KNNVectorValues binaryVectorValues = TestVectorValues.createKNNBinaryVectorValues(
                    new TestVectorValues.PredefinedByteVectorBinaryDocValues(List.of(byteVector))
                );
                valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                    .thenReturn(binaryVectorValues);
            } else {
                final KNNVectorValues floatVectorValues = TestVectorValues.createKNNFloatVectorValues(ImmutableList.of(vector));
                valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                    .thenReturn(floatVectorValues);
            }

            final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
            assertNotNull(knnScorer);
            final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
            assertNotNull(docIdSetIterator);
            assertEquals(1, docIdSetIterator.cost());

            final List<Integer> actualDocIds = new ArrayList<>();
            for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
                actualDocIds.add(docId);
                if (isBinary) {
                    assertEquals(BINARY_EXACT_SEARCH_DOC_ID_TO_SCORES.get(docId) * boost, knnScorer.score(), 0.01f);
                } else {
                    assertEquals(EXACT_SEARCH_DOC_ID_TO_SCORES.get(docId) * boost, knnScorer.score(), 0.01f);
                }
            }
            assertEquals(docIdSetIterator.cost(), actualDocIds.size());
            assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
        }
    }

    @SneakyThrows
    public void testRadialSearch_whenNoEngineFiles_thenPerformExactSearch() {
        ExactSearcher mockedExactSearcher = mock(ExactSearcher.class);
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final SpaceType spaceType = randomFrom(SpaceType.L2, SpaceType.INNER_PRODUCT);
        KNNWeight.initialize(null, mockedExactSearcher);
        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(queryVector)
            .indexName(INDEX_NAME)
            .methodParameters(HNSW_METHOD_PARAMETERS)
            .build();
        final KNNWeight knnWeight = new DefaultKNNWeight(query, 1.0f, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);
        when(reader.maxDoc()).thenReturn(1);

        final FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);
        final SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            false,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(Set.of());
        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        final Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(
            Map.of(
                SPACE_TYPE,
                spaceType.getValue(),
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
            )
        );
        final ExactSearcher.ExactSearcherContext exactSearchContext = ExactSearcher.ExactSearcherContext.builder()
            // setting to true, so that if quantization details are present we want to do search on the quantized
            // vectors as this flow is used in first pass of search.
            .useQuantizedVectorsForSearch(true)
            .floatQueryVector(queryVector)
            .field(FIELD_NAME)
            .isMemoryOptimizedSearchEnabled(false)
            .build();
        when(mockedExactSearcher.searchLeaf(leafReaderContext, exactSearchContext)).thenReturn(buildTopDocs(DOC_ID_TO_SCORES));
        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        final List<Integer> actualDocIds = new ArrayList<>();
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(DOC_ID_TO_SCORES.get(docId), knnScorer.score(), 0.00000001f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
        // verify JNI Service is not called
        jniServiceMockedStatic.verifyNoInteractions();
        verify(mockedExactSearcher).searchLeaf(leafReaderContext, exactSearchContext);
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenExactSearchAndThresholdComputations_thenSuccess() {
        ModelDao modelDao = mock(ModelDao.class);
        KNNWeight.initialize(modelDao);
        knnSettingsMockedStatic.when(() -> KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME)).thenReturn(-1);
        float[] vector = new float[] { 0.1f, 0.3f };
        int filterDocId = 0;
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, FILTER_QUERY, null, null);
        final Weight filterQueryWeight = mock(Weight.class);
        final Scorer filterScorer = mock(Scorer.class);
        when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
        // scorer will return 2 documents
        when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(1));
        when(reader.maxDoc()).thenReturn(2);
        final Bits liveDocsBits = mock(Bits.class);
        when(reader.getLiveDocs()).thenReturn(liveDocsBits);
        when(liveDocsBits.get(filterDocId)).thenReturn(true);

        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);
        final Map<String, String> attributesMap = ImmutableMap.of(
            KNN_ENGINE,
            KNNEngine.FAISS.getName(),
            SPACE_TYPE,
            SpaceType.L2.name(),
            PARAMETERS,
            String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
        );
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        final BinaryDocValues binaryDocValues = new TestVectorValues.PredefinedFloatVectorBinaryDocValues(ImmutableList.of(vector));
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(attributesMap);
        when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.L2.name());
        when(fieldInfo.getName()).thenReturn(FIELD_NAME);
        when(reader.getBinaryDocValues(FIELD_NAME)).thenReturn(binaryDocValues);

        // mocks to support version-aware quantization parameters
        final SegmentCommitInfo segmentCommitInfo = mock(SegmentCommitInfo.class);
        final SegmentInfo segmentInfo = mock(SegmentInfo.class);
        try {
            Field infoField = SegmentCommitInfo.class.getDeclaredField("info");
            infoField.setAccessible(true);
            infoField.set(segmentCommitInfo, segmentInfo);
        } catch (Exception ignored) {}
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);
        when(segmentInfo.getVersion()).thenReturn(Version.LATEST);

        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(EXACT_SEARCH_DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());

        final List<Integer> actualDocIds = new ArrayList<>();
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(EXACT_SEARCH_DOC_ID_TO_SCORES.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    /**
     * This test ensure that we do the exact search when threshold settings are correct and not using filteredIds<=K
     * condition to do exact search.
     * FilteredIdThreshold: 10
     * FilteredIdThresholdPct: 10%
     * FilteredIdsCount: 6
     * liveDocs : null, as there is no deleted documents
     * MaxDoc: 100
     * K : 1
     */
    @SneakyThrows
    public void testANNWithFilterQuery_whenExactSearchViaThresholdSetting_thenSuccess() {
        ModelDao modelDao = mock(ModelDao.class);
        KNNWeight.initialize(modelDao);
        knnSettingsMockedStatic.when(() -> KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME)).thenReturn(10);
        float[] vector = new float[] { 0.1f, 0.3f };
        int k = 1;
        final int[] filterDocIds = new int[] { 0, 1, 2, 3, 4, 5 };

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);
        when(reader.maxDoc()).thenReturn(100);
        when(reader.getLiveDocs()).thenReturn(null);
        final Weight filterQueryWeight = mock(Weight.class);
        final Scorer filterScorer = mock(Scorer.class);
        when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);

        when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(filterDocIds.length));

        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, k, INDEX_NAME, FILTER_QUERY, null, null);

        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);
        final Map<String, String> attributesMap = ImmutableMap.of(
            KNN_ENGINE,
            KNNEngine.FAISS.getName(),
            SPACE_TYPE,
            SpaceType.L2.name(),
            PARAMETERS,
            String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
        );
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        final BinaryDocValues binaryDocValues = new TestVectorValues.PredefinedFloatVectorBinaryDocValues(ImmutableList.of(vector));
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(attributesMap);
        when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.L2.name());
        when(fieldInfo.getName()).thenReturn(FIELD_NAME);
        when(reader.getBinaryDocValues(FIELD_NAME)).thenReturn(binaryDocValues);

        // mocks to support version-aware quantization parameters
        final SegmentCommitInfo segmentCommitInfo = mock(SegmentCommitInfo.class);
        final SegmentInfo segmentInfo = mock(SegmentInfo.class);
        try {
            Field infoField = SegmentCommitInfo.class.getDeclaredField("info");
            infoField.setAccessible(true);
            infoField.set(segmentCommitInfo, segmentInfo);
        } catch (Exception ignored) {}
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);
        when(segmentInfo.getVersion()).thenReturn(Version.LATEST);

        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(EXACT_SEARCH_DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());

        final List<Integer> actualDocIds = new ArrayList<>();
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(EXACT_SEARCH_DOC_ID_TO_SCORES.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    public void testANNWithFilterQuery_whenExactSearchAndThresholdComputationsIntOverflow_thenSuccess() throws IOException {

        try (
            MockedStatic<FieldInfoExtractor> fieldInfoExtractorMockedStatic = mockStatic(FieldInfoExtractor.class);
            MockedStatic<BitSet> bitSetMockedStatic = Mockito.mockStatic(BitSet.class);
            MockedStatic<SegmentLevelQuantizationInfo> segmentLevelQuantizationInfoMockedStatic = Mockito.mockStatic(
                SegmentLevelQuantizationInfo.class
            )
        ) {
            // Given
            // Mock segment
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mockSegmentReader();
            when(leafReaderContext.reader()).thenReturn(reader);
            final Bits liveDocsBits = mock(Bits.class);
            when(reader.getLiveDocs()).thenReturn(liveDocsBits);
            when(reader.maxDoc()).thenReturn(Integer.MAX_VALUE);
            when(liveDocsBits.get(anyInt())).thenReturn(true);

            // Mock filter
            final Weight filterQueryWeight = mock(Weight.class);
            final Scorer filterScorer = mock(Scorer.class);
            when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
            when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(Integer.MAX_VALUE));
            BitSet filteredBitSet = mock(BitSet.class);
            // Cardinality at int max makes sure it overflows on multiplication with vector dimension as 2
            when(filteredBitSet.cardinality()).thenReturn(Integer.MAX_VALUE);
            bitSetMockedStatic.when(() -> BitSet.of(any(FilteredDocIdSetIterator.class), eq(Integer.MAX_VALUE))).thenReturn(filteredBitSet);

            // Mock KNNQuery
            final KNNQuery mockKnnQuery = mock(KNNQuery.class);
            int k = 2;
            float[] vector = new float[] { 0.1f, 0.3f };
            when(mockKnnQuery.isExplain()).thenReturn(false);
            when(mockKnnQuery.getQueryDimension()).thenReturn(2);
            when(mockKnnQuery.getQueryVector()).thenReturn(vector);
            when(mockKnnQuery.getField()).thenReturn(FIELD_NAME);
            when(mockKnnQuery.getK()).thenReturn(k);
            when(mockKnnQuery.getIndexName()).thenReturn(INDEX_NAME);

            // Mock Settings
            knnSettingsMockedStatic.when(() -> KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME)).thenReturn(-1);

            // Mock field Info
            final Map<String, String> attributesMap = ImmutableMap.of(
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                SPACE_TYPE,
                SpaceType.L2.name(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
            );
            FieldInfo mockFieldInfo = mock(FieldInfo.class);
            when(mockFieldInfo.attributes()).thenReturn(attributesMap);
            fieldInfoExtractorMockedStatic.when(() -> FieldInfoExtractor.getFieldInfo(reader, FIELD_NAME)).thenReturn(mockFieldInfo);

            // Mock Quantization

            segmentLevelQuantizationInfoMockedStatic.when(() -> SegmentLevelQuantizationInfo.build(any(), any(), anyString()))
                .thenReturn(null);

            jniServiceMockedStatic.when(
                () -> JNIService.queryIndex(anyLong(), eq(vector), anyInt(), anyMap(), any(), any(), anyInt(), any())
            ).thenReturn(getFilteredKNNQueryResults());

            // When
            final KNNWeight knnWeight = new DefaultKNNWeight(mockKnnQuery, 1, filterQueryWeight);
            knnWeight.searchLeaf(leafReaderContext, K);

            // Then
            // Verifies ANN index was called
            jniServiceMockedStatic.verify(
                () -> JNIService.queryIndex(anyLong(), any(float[].class), eq(K), anyMap(), eq(KNNEngine.FAISS), any(), anyInt(), any())
            );
            jniServiceMockedStatic.verifyNoMoreInteractions();
        }
    }

    /**
     * This test ensure that we do the exact search when threshold settings are correct and not using filteredIds<=K
     * condition to do exact search on binary index
     * FilteredIdThreshold: 10
     * FilteredIdThresholdPct: 10%
     * FilteredIdsCount: 6
     * liveDocs : null, as there is no deleted documents
     * MaxDoc: 100
     * K : 1
     */
    @SneakyThrows
    public void testANNWithFilterQuery_whenExactSearchViaThresholdSettingOnBinaryIndex_thenSuccess() {
        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            KNNWeight.initialize(null);
            knnSettingsMockedStatic.when(() -> KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME)).thenReturn(10);
            byte[] vector = new byte[] { 1, 3 };
            int k = 1;
            final int[] filterDocIds = new int[] { 0, 1, 2, 3, 4, 5 };

            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);
            when(reader.maxDoc()).thenReturn(100);
            when(reader.getLiveDocs()).thenReturn(null);
            final Weight filterQueryWeight = mock(Weight.class);
            final Scorer filterScorer = mock(Scorer.class);
            when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);

            when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(filterDocIds.length));

            final KNNQuery query = new KNNQuery(
                FIELD_NAME,
                BYTE_QUERY_VECTOR,
                k,
                INDEX_NAME,
                FILTER_QUERY,
                null,
                VectorDataType.BINARY,
                null
            );

            final float boost = (float) randomDoubleBetween(0, 10, true);
            final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);
            final Map<String, String> attributesMap = ImmutableMap.of(
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                SPACE_TYPE,
                SpaceType.HAMMING.name(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "BHNSW32")
            );
            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
            when(fieldInfo.attributes()).thenReturn(attributesMap);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.HAMMING.getValue());
            when(fieldInfo.getAttribute(VECTOR_DATA_TYPE_FIELD)).thenReturn(VectorDataType.BINARY.getValue());
            when(fieldInfo.getName()).thenReturn(FIELD_NAME);

            KNNVectorValues knnBinaryVectorValues = TestVectorValues.createKNNBinaryVectorValues(
                new TestVectorValues.PredefinedByteVectorBinaryDocValues(List.of(vector))
            );

            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnBinaryVectorValues);

            final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
            assertNotNull(knnScorer);
            final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
            assertNotNull(docIdSetIterator);
            assertEquals(EXACT_SEARCH_DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());

            final List<Integer> actualDocIds = new ArrayList<>();
            for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
                actualDocIds.add(docId);
                assertEquals(BINARY_EXACT_SEARCH_DOC_ID_TO_SCORES.get(docId) * boost, knnScorer.score(), 0.01f);
            }
            assertEquals(docIdSetIterator.cost(), actualDocIds.size());
            assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
        }
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenEmptyFilterIds_thenReturnEarly() {
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);
        when(reader.maxDoc()).thenReturn(1);

        final Weight filterQueryWeight = mock(Weight.class);
        final Scorer filterScorer = mock(Scorer.class);
        when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
        when(filterScorer.iterator()).thenReturn(DocIdSetIterator.empty());

        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, FILTER_QUERY, null, null);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, 0.0f, filterQueryWeight);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);

        final Scorer knnScorer = knnWeight.scorer(leafReaderContext);
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(0, docIdSetIterator.cost());
        assertEquals(0, docIdSetIterator.cost());
    }

    @SneakyThrows
    public void testANNWithParentsFilter_whenExactSearch_thenSuccess() {
        ModelDao modelDao = mock(ModelDao.class);
        KNNWeight.initialize(modelDao);
        SegmentReader reader = getMockedSegmentReader();

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        // We will have 0, 1 for filteredIds and 2 will be the parent id for both of them
        final Scorer filterScorer = mock(Scorer.class);
        when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(2));
        when(reader.maxDoc()).thenReturn(3);

        // Query vector is {1.8f, 2.4f}, therefore, second vector {1.9f, 2.5f} should be returned in a result
        final List<float[]> vectors = Arrays.asList(new float[] { 0.1f, 0.3f }, new float[] { 1.9f, 2.5f });
        final List<BytesRef> byteRefs = vectors.stream()
            .map(vector -> new BytesRef(KNNVectorAsCollectionOfFloatsSerializer.INSTANCE.floatToByteArray(vector)))
            .collect(Collectors.toList());
        final BinaryDocValues binaryDocValues = new TestVectorValues.PredefinedFloatVectorBinaryDocValues(vectors);
        when(reader.getBinaryDocValues(FIELD_NAME)).thenReturn(binaryDocValues);

        // Parent ID 2 in bitset is 100 which is 4
        FixedBitSet parentIds = new FixedBitSet(new long[] { 4 }, 3);
        BitSetProducer parentFilter = mock(BitSetProducer.class);
        when(parentFilter.getBitSet(leafReaderContext)).thenReturn(parentIds);

        final Weight filterQueryWeight = mock(Weight.class);
        when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);

        final KNNQuery query = new KNNQuery(FIELD_NAME, QUERY_VECTOR, K, INDEX_NAME, FILTER_QUERY, parentFilter, null);
        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);

        // Execute
        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);

        // Verify
        final List<Float> expectedScores = vectors.stream()
            .map(vector -> SpaceType.L2.getKnnVectorSimilarityFunction().compare(QUERY_VECTOR, vector))
            .collect(Collectors.toList());
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertEquals(1, docIdSetIterator.nextDoc());
        assertEquals(expectedScores.get(1) * boost, knnScorer.score(), 0.01f);
        assertEquals(NO_MORE_DOCS, docIdSetIterator.nextDoc());
    }

    @SneakyThrows
    public void testANNWithParentsFilter_whenDoingANN_thenBitSetIsPassedToJNI() {
        SegmentReader reader = getMockedSegmentReader();
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        // Prepare parentFilter
        final int[] parentsFilter = { 10, 64 };
        final FixedBitSet bitset = new FixedBitSet(65);
        Arrays.stream(parentsFilter).forEach(i -> bitset.set(i));
        final BitSetProducer bitSetProducer = mock(BitSetProducer.class);

        // Prepare query and weight
        when(bitSetProducer.getBitSet(leafReaderContext)).thenReturn(bitset);

        KNNQueryResult[] knnQueryResults = getKNNQueryResults();

        jniServiceMockedStatic.when(
            () -> JNIService.queryIndex(
                anyLong(),
                eq(QUERY_VECTOR),
                eq(knnQueryResults.length),
                eq(HNSW_METHOD_PARAMETERS),
                any(),
                any(),
                anyInt(),
                eq(parentsFilter)
            )
        ).thenReturn(knnQueryResults);
        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(QUERY_VECTOR)
            .k(knnQueryResults.length)
            .indexName(INDEX_NAME)
            .methodParameters(HNSW_METHOD_PARAMETERS)
            .parentsFilter(bitSetProducer)
            .build();
        final KNNWeight knnWeight = new DefaultKNNWeight(query, 0.0f, null);
        // Execute
        Scorer knnScorer = knnWeight.scorer(leafReaderContext);

        // Verify
        jniServiceMockedStatic.verify(
            () -> JNIService.queryIndex(
                anyLong(),
                eq(QUERY_VECTOR),
                eq(knnQueryResults.length),
                eq(HNSW_METHOD_PARAMETERS),
                any(),
                any(),
                anyInt(),
                eq(parentsFilter)
            )
        );
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());
    }

    @SneakyThrows
    public void testANNWithFilterQuery_whenExactSearchIsDisabled_thenSuccess() {
        ModelDao modelDao = mock(ModelDao.class);
        KNNWeight.initialize(modelDao);
        knnSettingsMockedStatic.when(() -> KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME)).thenReturn(1);
        knnSettingsMockedStatic.when(() -> KNNSettings.isKnnIndexFaissEfficientFilterExactSearchDisabled(INDEX_NAME)).thenReturn(true);

        int k = 4;
        final int[] filterDocIds = new int[] { 0, 1, 2, 3, 4, 5 };
        FixedBitSet filterBitSet = new FixedBitSet(filterDocIds.length);
        for (int docId : filterDocIds) {
            filterBitSet.set(docId);
        }
        jniServiceMockedStatic.when(
            () -> JNIService.queryIndex(
                anyLong(),
                eq(QUERY_VECTOR),
                eq(k),
                eq(HNSW_METHOD_PARAMETERS),
                any(),
                eq(filterBitSet.getBits()),
                anyInt(),
                any()
            )
        ).thenReturn(getFilteredKNNQueryResults());

        final Bits liveDocsBits = mock(Bits.class);
        for (int filterDocId : filterDocIds) {
            when(liveDocsBits.get(filterDocId)).thenReturn(true);
        }
        when(liveDocsBits.length()).thenReturn(1000);

        final SegmentReader reader = mockSegmentReader();
        when(reader.maxDoc()).thenReturn(filterDocIds.length + 1);
        when(reader.getLiveDocs()).thenReturn(liveDocsBits);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(QUERY_VECTOR)
            .k(k)
            .indexName(INDEX_NAME)
            .filterQuery(FILTER_QUERY)
            .methodParameters(HNSW_METHOD_PARAMETERS)
            .build();

        final Weight filterQueryWeight = mock(Weight.class);
        final Scorer filterScorer = mock(Scorer.class);
        when(filterQueryWeight.scorer(leafReaderContext)).thenReturn(filterScorer);
        // Just to make sure that we are not hitting the exact search condition
        when(filterScorer.iterator()).thenReturn(DocIdSetIterator.all(filterDocIds.length + 1));

        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, filterQueryWeight);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        final Map<String, String> attributesMap = ImmutableMap.of(
            KNN_ENGINE,
            KNNEngine.FAISS.getName(),
            SPACE_TYPE,
            SpaceType.L2.getValue()
        );

        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(attributesMap);

        // When
        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);

        // Then
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(FILTERED_DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());
        jniServiceMockedStatic.verify(
            () -> JNIService.queryIndex(anyLong(), eq(QUERY_VECTOR), eq(k), eq(HNSW_METHOD_PARAMETERS), any(), any(), anyInt(), any()),
            times(1)
        );

        final List<Integer> actualDocIds = new ArrayList<>();
        final Map<Integer, Float> translatedScores = getTranslatedScores(SpaceType.L2::scoreTranslation);
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(translatedScores.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    @SneakyThrows
    public void testDoANNSearch_whenRadialIsDefined_thenCallJniRadiusQueryIndex() {
        final float[] queryVector = new float[] { 0.1f, 0.3f };
        final float radius = 0.5f;
        final int maxResults = 1000;
        jniServiceMockedStatic.when(
            () -> JNIService.radiusQueryIndex(
                anyLong(),
                eq(queryVector),
                eq(radius),
                eq(HNSW_METHOD_PARAMETERS),
                any(),
                eq(maxResults),
                any(),
                anyInt(),
                any()
            )
        ).thenReturn(getKNNQueryResults());
        KNNQuery.Context context = mock(KNNQuery.Context.class);
        when(context.getMaxResultWindow()).thenReturn(maxResults);

        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(queryVector)
            .radius(radius)
            .indexName(INDEX_NAME)
            .context(context)
            .methodParameters(HNSW_METHOD_PARAMETERS)
            .build();
        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);
        final SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            true,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(SEGMENT_FILES_FAISS);
        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        final Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(
            Map.of(
                SPACE_TYPE,
                SpaceType.L2.getValue(),
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
            )
        );

        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
        assertNotNull(knnScorer);
        jniServiceMockedStatic.verify(
            () -> JNIService.radiusQueryIndex(
                anyLong(),
                eq(queryVector),
                eq(radius),
                eq(HNSW_METHOD_PARAMETERS),
                any(),
                eq(maxResults),
                any(),
                anyInt(),
                any()
            )
        );

        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();

        final List<Integer> actualDocIds = new ArrayList<>();
        final Map<Integer, Float> translatedScores = getTranslatedScores(SpaceType.L2::scoreTranslation);
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(translatedScores.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    private SegmentReader getMockedSegmentReader() {
        final SegmentReader reader = mock(SegmentReader.class);
        when(reader.maxDoc()).thenReturn(1);

        // Prepare live docs
        when(reader.getLiveDocs()).thenReturn(null);

        // Prepare directory
        final Path path = mock(Path.class);
        final FSDirectory directory = mock(FSDirectory.class);
        when(directory.getDirectory()).thenReturn(path);
        when(reader.directory()).thenReturn(directory);

        // Prepare segment
        final SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            true,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(SEGMENT_FILES_FAISS);
        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        // Prepare fieldInfo
        final Map<String, String> attributesMap = ImmutableMap.of(
            KNN_ENGINE,
            KNNEngine.FAISS.getName(),
            SPACE_TYPE,
            SpaceType.L2.name(),
            PARAMETERS,
            String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
        );
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(fieldInfo.attributes()).thenReturn(attributesMap);
        when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.L2.name());
        when(fieldInfo.getName()).thenReturn(FIELD_NAME);

        // Prepare fieldInfos
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);

        return reader;
    }

    private void testQueryScore(
        final Function<Float, Float> scoreTranslator,
        final Set<String> segmentFiles,
        final Map<String, String> fileAttributes
    ) throws IOException {
        jniServiceMockedStatic.when(
            () -> JNIService.queryIndex(anyLong(), eq(QUERY_VECTOR), eq(K), eq(HNSW_METHOD_PARAMETERS), any(), any(), anyInt(), any())
        ).thenReturn(getKNNQueryResults());

        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(QUERY_VECTOR)
            .k(K)
            .indexName(INDEX_NAME)
            .methodParameters(HNSW_METHOD_PARAMETERS)
            .build();
        final float boost = (float) randomDoubleBetween(0, 10, true);
        final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, null);

        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FSDirectory directory = mock(FSDirectory.class);
        when(reader.directory()).thenReturn(directory);
        final SegmentInfo segmentInfo = new SegmentInfo(
            directory,
            Version.LATEST,
            Version.LATEST,
            SEGMENT_NAME,
            100,
            true,
            false,
            KNNCodecVersion.CURRENT_DEFAULT,
            Map.of(),
            new byte[StringHelper.ID_LENGTH],
            Map.of(),
            Sort.RELEVANCE
        );
        segmentInfo.setFiles(segmentFiles);
        final SegmentCommitInfo segmentCommitInfo = new SegmentCommitInfo(segmentInfo, 0, 0, 0, 0, 0, new byte[StringHelper.ID_LENGTH]);
        when(reader.getSegmentInfo()).thenReturn(segmentCommitInfo);

        final Path path = mock(Path.class);
        when(directory.getDirectory()).thenReturn(path);
        final FieldInfos fieldInfos = mock(FieldInfos.class);
        final FieldInfo fieldInfo = mock(FieldInfo.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
        when(fieldInfo.attributes()).thenReturn(fileAttributes);

        String engineName = fieldInfo.attributes().getOrDefault(KNN_ENGINE, KNNEngine.NMSLIB.getName());
        KNNEngine knnEngine = KNNEngine.getEngine(engineName);
        List<String> engineFiles = KNNCodecUtil.getEngineFiles(knnEngine.getExtension(), query.getField(), reader.getSegmentInfo().info);
        String expectIndexPath = String.format(Locale.ROOT, "%s_%s_%s%s%s", SEGMENT_NAME, 2011, FIELD_NAME, knnEngine.getExtension(), "c");
        assertEquals(engineFiles.get(0), expectIndexPath);

        final KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);
        assertNotNull(knnScorer);
        final DocIdSetIterator docIdSetIterator = knnScorer.iterator();
        assertNotNull(docIdSetIterator);
        assertEquals(DOC_ID_TO_SCORES.size(), docIdSetIterator.cost());

        final List<Integer> actualDocIds = new ArrayList();
        final Map<Integer, Float> translatedScores = getTranslatedScores(scoreTranslator);
        for (int docId = docIdSetIterator.nextDoc(); docId != NO_MORE_DOCS; docId = docIdSetIterator.nextDoc()) {
            actualDocIds.add(docId);
            assertEquals(translatedScores.get(docId) * boost, knnScorer.score(), 0.01f);
        }
        assertEquals(docIdSetIterator.cost(), actualDocIds.size());
        assertTrue(Comparators.isInOrder(actualDocIds, Comparator.naturalOrder()));
    }

    @SneakyThrows
    public void testANNWithQuantizationParams_whenStateNotFound_thenFail() {
        try (MockedStatic<QuantizationService> quantizationServiceMockedStatic = Mockito.mockStatic(QuantizationService.class)) {
            QuantizationService quantizationService = Mockito.mock(QuantizationService.class);
            quantizationServiceMockedStatic.when(QuantizationService::getInstance).thenReturn(quantizationService);
            QuantizationParams quantizationParams = ScalarQuantizationParams.builder().sqType(ScalarQuantizationType.ONE_BIT).build();
            when(quantizationService.getQuantizationParams(any(FieldInfo.class))).thenReturn(quantizationParams);

            // Given
            int k = 3;
            final SegmentReader reader = mockSegmentReader();
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final KNNQuery query = KNNQuery.builder()
                .field(FIELD_NAME)
                .queryVector(QUERY_VECTOR)
                .k(k)
                .indexName(INDEX_NAME)
                .filterQuery(FILTER_QUERY)
                .methodParameters(HNSW_METHOD_PARAMETERS)
                .vectorDataType(VectorDataType.FLOAT)
                .build();

            final float boost = (float) randomDoubleBetween(0, 10, true);
            final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, null);
            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            final Map<String, String> attributesMap = ImmutableMap.of(
                KNN_ENGINE,
                KNNEngine.FAISS.getName(),
                PARAMETERS,
                String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
            );

            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
            when(fieldInfo.attributes()).thenReturn(attributesMap);
            // The segment carries the quantized vector field with live vectors, so SegmentLevelQuantizationInfo.build
            // proceeds past its field-is-vector / non-empty-segment guards to load the quantization state.
            when(fieldInfo.hasVectorValues()).thenReturn(true);
            final FloatVectorValues floatVectorValues = mock(FloatVectorValues.class);
            when(floatVectorValues.size()).thenReturn(1);
            when(reader.getFloatVectorValues(FIELD_NAME)).thenReturn(floatVectorValues);
            // fieldName, new float[0], tempCollector, null)
            doNothing().when(reader).searchNearestVectors(any(), eq(new float[0]), any(), any());

            expectThrows(IllegalStateException.class, () -> knnWeight.scorer(leafReaderContext));
        }
    }

    @SneakyThrows
    public void testANNWithQuantizationParams_thenSuccess() {
        try (MockedStatic<QuantizationService> quantizationServiceMockedStatic = Mockito.mockStatic(QuantizationService.class)) {
            QuantizationService quantizationService = Mockito.mock(QuantizationService.class);
            ScalarQuantizationParams quantizationParams = ScalarQuantizationParams.builder().sqType(ScalarQuantizationType.ONE_BIT).build();
            Mockito.when(quantizationService.getQuantizationParams(any(FieldInfo.class))).thenReturn(quantizationParams);
            quantizationServiceMockedStatic.when(QuantizationService::getInstance).thenReturn(quantizationService);

            float[] meanThresholds = new float[] { 1.2f, 2.3f, 3.4f, 4.5f };
            QuantizationState quantizationState = OneBitScalarQuantizationState.builder()
                .quantizationParams(quantizationParams)
                .meanThresholds(meanThresholds)
                .build();

            try (
                MockedConstruction<QuantizationConfigKNNCollector> quantizationCollectorMockedConstruction = Mockito.mockConstruction(
                    QuantizationConfigKNNCollector.class,
                    (mock, context) -> Mockito.when(mock.getQuantizationState()).thenReturn(quantizationState)
                )
            ) {

                // Given
                int k = 3;
                jniServiceMockedStatic.when(
                    () -> JNIService.queryIndex(
                        anyLong(),
                        eq(QUERY_VECTOR),
                        eq(k),
                        eq(HNSW_METHOD_PARAMETERS),
                        any(),
                        any(),
                        anyInt(),
                        any()
                    )
                ).thenReturn(getFilteredKNNQueryResults());

                jniServiceMockedStatic.when(
                    () -> JNIService.queryBinaryIndex(
                        anyLong(),
                        eq(BYTE_QUERY_VECTOR),
                        eq(k),
                        eq(HNSW_METHOD_PARAMETERS),
                        any(),
                        any(),
                        anyInt(),
                        any()
                    )
                ).thenReturn(getFilteredKNNQueryResults());
                final SegmentReader reader = mockSegmentReader();
                final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
                when(leafReaderContext.reader()).thenReturn(reader);

                final KNNQuery query = KNNQuery.builder()
                    .field(FIELD_NAME)
                    .queryVector(QUERY_VECTOR)
                    .k(k)
                    .indexName(INDEX_NAME)
                    .filterQuery(FILTER_QUERY)
                    .methodParameters(HNSW_METHOD_PARAMETERS)
                    .vectorDataType(VectorDataType.FLOAT)
                    .build();

                final float boost = (float) randomDoubleBetween(0, 10, true);
                final KNNWeight knnWeight = new DefaultKNNWeight(query, boost, null);
                final FieldInfos fieldInfos = mock(FieldInfos.class);
                final FieldInfo fieldInfo = mock(FieldInfo.class);
                final Map<String, String> attributesMap = ImmutableMap.of(
                    KNN_ENGINE,
                    KNNEngine.FAISS.getName(),
                    PARAMETERS,
                    String.format(Locale.ROOT, "{\"%s\":\"%s\"}", INDEX_DESCRIPTION_PARAMETER, "HNSW32")
                );

                when(reader.getFieldInfos()).thenReturn(fieldInfos);
                when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
                when(fieldInfo.attributes()).thenReturn(attributesMap);

                KNNScorer knnScorer = (KNNScorer) knnWeight.scorer(leafReaderContext);

                assertNotNull(knnScorer);
                jniServiceMockedStatic.verify(
                    () -> JNIService.queryIndex(
                        anyLong(),
                        eq(QUERY_VECTOR),
                        eq(k),
                        eq(HNSW_METHOD_PARAMETERS),
                        any(),
                        any(),
                        anyInt(),
                        any()
                    ),
                    times(1)
                );
            }
        }
    }

    /**
     * Percolation evaluates stored queries against a Lucene {@code MemoryIndex}, which has no segment behind
     * it. Such a leaf carries no native engine files, so the only thing that can score it is exact search.
     */
    @SneakyThrows
    public void testSearchLeaf_whenLeafHasNoSegment_thenExactSearch() {
        KNNWeight.initialize(null);
        final LeafReaderContext leafReaderContext = memoryIndexLeaf(new float[] { 1.0f, 2.0f });
        final KNNQuery query = segmentLessQuery(SpaceType.L2);

        final PerLeafResult result = new DefaultKNNWeight(query, 1.0f, null).searchLeaf(leafReaderContext, 3);

        assertEquals(PerLeafResult.SearchMode.EXACT_SEARCH, result.getSearchMode());
        assertEquals(1, result.getResult().scoreDocs.length);
        // Squared L2 distance between [1, 2] and [3, 4] is 8, so 1 / (1 + 8).
        assertEquals(0.111111f, result.getResult().scoreDocs[0].score, 1e-5f);
    }

    /**
     * A {@code MemoryIndex} leaf exposes no field attributes, so the space type can only be recovered from the
     * Lucene similarity function recorded on the field. That disagrees with the mapping for any space type
     * Lucene has no equivalent for, so the query carries the mapped value and it has to win.
     */
    @SneakyThrows
    public void testSearchLeaf_whenLeafHasNoSegment_thenQuerySpaceTypeWinsOverFieldInfo() {
        KNNWeight.initialize(null);
        final LeafReaderContext leafReaderContext = memoryIndexLeaf(new float[] { 1.0f, 2.0f });

        final PerLeafResult withSpaceType = new DefaultKNNWeight(segmentLessQuery(SpaceType.INNER_PRODUCT), 1.0f, null).searchLeaf(
            leafReaderContext,
            3
        );
        // Inner product of [1, 2] and [3, 4] is 11, so 11 + 1.
        assertEquals(12.0f, withSpaceType.getResult().scoreDocs[0].score, 1e-5f);

        // Without one, the field is scored with the EUCLIDEAN function it was indexed with.
        final PerLeafResult withoutSpaceType = new DefaultKNNWeight(segmentLessQuery(null), 1.0f, null).searchLeaf(leafReaderContext, 3);
        assertEquals(0.111111f, withoutSpaceType.getResult().scoreDocs[0].score, 1e-5f);
    }

    /**
     * Explain resolves the space type the same way scoring does, so a leaf with no field attributes has to
     * report the mapped space type and not the L2 the recorded similarity function would give.
     */
    @SneakyThrows
    public void testExplain_whenLeafHasNoSegment_thenReportsQuerySpaceType() {
        KNNWeight.initialize(null);
        final LeafReaderContext leafReaderContext = memoryIndexLeaf(new float[] { 1.0f, 2.0f });
        final KNNWeight knnWeight = new DefaultKNNWeight(segmentLessQuery(SpaceType.INNER_PRODUCT), 1.0f, null);

        final Explanation explanation = knnWeight.explain(leafReaderContext, 0, 12.0f);

        final String rendered = explanation.toString();
        assertTrue(rendered, rendered.contains("spaceType = " + SpaceType.INNER_PRODUCT.getValue()));
        assertFalse(rendered, rendered.contains("spaceType = " + SpaceType.L2.getValue()));
    }

    private LeafReaderContext memoryIndexLeaf(final float[] vector) {
        final MemoryIndex memoryIndex = new MemoryIndex(true, true);
        memoryIndex.addField(new KnnFloatVectorField(FIELD_NAME, vector, VectorSimilarityFunction.EUCLIDEAN), null);
        return memoryIndex.createSearcher().getIndexReader().leaves().get(0);
    }

    private KNNQuery segmentLessQuery(final SpaceType spaceType) {
        return KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(new float[] { 3.0f, 4.0f })
            .k(3)
            .indexName(INDEX_NAME)
            .vectorDataType(VectorDataType.FLOAT)
            .spaceType(spaceType)
            .build();
    }
}
