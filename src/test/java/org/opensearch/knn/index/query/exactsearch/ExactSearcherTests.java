/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.query.exactsearch;

import lombok.SneakyThrows;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.FilterLeafReader;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.QueryTimeout;
import org.apache.lucene.index.SegmentCommitInfo;
import org.apache.lucene.index.SegmentInfo;
import org.apache.lucene.index.SegmentReader;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.Scorer;
import org.apache.lucene.search.Sort;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.StringHelper;
import org.apache.lucene.util.Version;
import org.mockito.MockedStatic;
import org.mockito.Mockito;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.plugin.stats.KNNCounter;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.codec.KNNCodecVersion;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.query.KNNQuery;
import org.opensearch.knn.index.query.KNNWeight;
import org.opensearch.knn.index.query.scorers.VectorScorers;
import org.opensearch.knn.index.vectorvalues.KNNVectorValues;
import org.opensearch.knn.index.vectorvalues.KNNVectorValuesFactory;
import org.opensearch.knn.index.vectorvalues.TestVectorValues;
import org.opensearch.knn.plugin.script.KNNScoringUtil;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.opensearch.knn.KNNRestTestCase.FIELD_NAME;
import static org.opensearch.knn.KNNRestTestCase.INDEX_NAME;
import static org.opensearch.knn.common.KNNConstants.INDEX_DESCRIPTION_PARAMETER;
import static org.opensearch.knn.common.KNNConstants.KNN_ENGINE;
import static org.opensearch.knn.common.KNNConstants.PARAMETERS;
import static org.opensearch.knn.common.KNNConstants.QFRAMEWORK_CONFIG;
import static org.opensearch.knn.common.KNNConstants.SPACE_TYPE;
import static org.opensearch.knn.common.KNNConstants.VECTOR_DATA_TYPE_FIELD;

public class ExactSearcherTests extends KNNTestCase {

    private static final String SEGMENT_NAME = "0";

    @SneakyThrows
    public void testSearchUsesWrappedFieldView() {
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
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        when(leafReaderContext.reader()).thenReturn(filteredReader);
        final ExactSearcher.ExactSearcherContext context = ExactSearcher.ExactSearcherContext.builder().field(FIELD_NAME).build();

        final ExactSearcher exactSearcher = new ExactSearcher(null);
        assertEquals(0, exactSearcher.searchLeaf(leafReaderContext, context).scoreDocs.length);
        assertNull(exactSearcher.exactSearchScorer(leafReaderContext, context));
    }

    @SneakyThrows
    public void testExactSearch_whenSegmentHasNoVectorField_thenNoDocsReturned() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final KNNQuery query = KNNQuery.builder().field(FIELD_NAME).queryVector(queryVector).k(10).indexName(INDEX_NAME).build();

        final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder exactSearcherContextBuilder =
            ExactSearcher.ExactSearcherContext.builder().field(FIELD_NAME).floatQueryVector(queryVector);

        ExactSearcher exactSearcher = new ExactSearcher(null);
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(query.getField())).thenReturn(null);
        TopDocs docs = exactSearcher.searchLeaf(leafReaderContext, exactSearcherContextBuilder.build());
        Mockito.verify(fieldInfos).fieldInfo(query.getField());
        Mockito.verify(reader).getFieldInfos();
        Mockito.verify(leafReaderContext).reader();
        assertEquals(0, docs.scoreDocs.length);
    }

    @SneakyThrows
    public void testExactSearch_whenMatchedDocsAndVectorValuesHasDifferentDocs_thenSuccess() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final float[] vector = new float[] { 0.3f, 4.0f, 1.0f };
        final SpaceType spaceType = SpaceType.L2;
        final KNNQuery query = KNNQuery.builder().field(FIELD_NAME).queryVector(queryVector).k(10).indexName(INDEX_NAME).build();

        DocIdSetIterator matchedDocIdSetIterator = DocIdSetIterator.all(10);

        final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder exactSearcherContextBuilder =
            ExactSearcher.ExactSearcherContext.builder()
                .field(FIELD_NAME)
                .floatQueryVector(queryVector)
                .matchedDocsIterator(matchedDocIdSetIterator);
        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(query.getField())).thenReturn(fieldInfo);
            final KNNVectorValues knnFloatVectorValues = TestVectorValues.createKNNFloatVectorValues(List.of(vector));
            when(leafReaderContext.reader()).thenReturn(reader);
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);

            TopDocs docs = exactSearcher.searchLeaf(leafReaderContext, exactSearcherContextBuilder.build());
            Mockito.verify(fieldInfos).fieldInfo(query.getField());
            Mockito.verify(reader).getFieldInfos();
            Mockito.verify(leafReaderContext).reader();
            assertEquals(1, docs.scoreDocs.length);
            assertEquals(spaceType.getKnnVectorSimilarityFunction().compare(queryVector, vector), docs.scoreDocs[0].score, 1e-6f);
        }
    }

    @SneakyThrows
    public void testExactSearch_whenMemoryOptimizedFirstPass_thenScoresNativeIndexVectors() {
        // The native index holds a different vector than the flat vectors, so the score shows which one was scored.
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final float[] flatVector = new float[] { 0.3f, 4.0f, 1.0f };
        final float[] nativeIndexVector = new float[] { 0.2f, 2.5f, 2.0f };

        final TopDocs docs = searchWithNativeIndexVectors(queryVector, flatVector, nativeIndexVector, true, true);

        assertEquals(1, docs.scoreDocs.length);
        assertEquals(SpaceType.L2.getKnnVectorSimilarityFunction().compare(queryVector, nativeIndexVector), docs.scoreDocs[0].score, 1e-6f);
    }

    @SneakyThrows
    public void testExactSearch_whenNotMemoryOptimized_thenScoresFlatVectors() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final float[] flatVector = new float[] { 0.3f, 4.0f, 1.0f };
        final float[] nativeIndexVector = new float[] { 0.2f, 2.5f, 2.0f };

        final TopDocs docs = searchWithNativeIndexVectors(queryVector, flatVector, nativeIndexVector, false, true);

        assertEquals(1, docs.scoreDocs.length);
        assertEquals(SpaceType.L2.getKnnVectorSimilarityFunction().compare(queryVector, flatVector), docs.scoreDocs[0].score, 1e-6f);
    }

    @SneakyThrows
    public void testExactSearch_whenRescoring_thenScoresFlatVectors() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final float[] flatVector = new float[] { 0.3f, 4.0f, 1.0f };
        final float[] nativeIndexVector = new float[] { 0.2f, 2.5f, 2.0f };

        final TopDocs docs = searchWithNativeIndexVectors(queryVector, flatVector, nativeIndexVector, true, false);

        assertEquals(1, docs.scoreDocs.length);
        assertEquals(SpaceType.L2.getKnnVectorSimilarityFunction().compare(queryVector, flatVector), docs.scoreDocs[0].score, 1e-6f);
    }

    @SneakyThrows
    public void testExactSearch_whenNativeIndexVectorsUnavailable_thenScoresFlatVectors() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final float[] flatVector = new float[] { 0.3f, 4.0f, 1.0f };

        final TopDocs docs = searchWithNativeIndexVectors(queryVector, flatVector, null, true, true);

        assertEquals(1, docs.scoreDocs.length);
        assertEquals(SpaceType.L2.getKnnVectorSimilarityFunction().compare(queryVector, flatVector), docs.scoreDocs[0].score, 1e-6f);
    }

    /**
     * Runs an exact search over one document whose flat vector is {@code flatVector} and whose vector in the native engine
     * index is {@code nativeIndexVector} ({@code null} when the segment can't provide native index vectors).
     */
    @SneakyThrows
    private TopDocs searchWithNativeIndexVectors(
        final float[] queryVector,
        final float[] flatVector,
        final float[] nativeIndexVector,
        final boolean isMemoryOptimizedSearchEnabled,
        final boolean useQuantizedVectorsForSearch
    ) {
        final ExactSearcher.ExactSearcherContext context = ExactSearcher.ExactSearcherContext.builder()
            .field(FIELD_NAME)
            .floatQueryVector(queryVector)
            .matchedDocsIterator(DocIdSetIterator.all(1))
            .numberOfMatchedDocs(1)
            .k(10)
            .isMemoryOptimizedSearchEnabled(isMemoryOptimizedSearchEnabled)
            .useQuantizedVectorsForSearch(useQuantizedVectorsForSearch)
            .build();
        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.L2.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);
            when(leafReaderContext.reader()).thenReturn(reader);
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(TestVectorValues.createKNNFloatVectorValues(List.of(flatVector)));
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getNativeIndexVectorValues(fieldInfo, reader))
                .thenReturn(nativeIndexVector == null ? null : TestVectorValues.createKNNFloatVectorValues(List.of(nativeIndexVector)));

            return new ExactSearcher(null).searchLeaf(leafReaderContext, context);
        }
    }

    @SneakyThrows
    public void testExactSearchScorer_whenByteVectorDataType_thenUsesByteQueryVectorDirectly() {
        final byte[] queryVector = new byte[] { 1, 2, 3 };
        final byte[] vector = new byte[] { 4, 5, 6 };
        final SpaceType spaceType = SpaceType.L2;

        DocIdSetIterator matchedDocIdSetIterator = DocIdSetIterator.all(10);

        final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder exactSearcherContextBuilder =
            ExactSearcher.ExactSearcherContext.builder()
                .field(FIELD_NAME)
                .byteQueryVector(queryVector)
                .matchedDocsIterator(matchedDocIdSetIterator);

        final KNNVectorValues knnByteVectorValues = KNNVectorValuesFactory.getVectorValues(
            VectorDataType.BYTE,
            new TestVectorValues.PreDefinedByteVectorValues(
                List.of(vector),
                spaceType.getKnnVectorSimilarityFunction().getVectorSimilarityFunction()
            )
        );

        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(fieldInfo.getAttribute(VECTOR_DATA_TYPE_FIELD)).thenReturn(VectorDataType.BYTE.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);
            when(leafReaderContext.reader()).thenReturn(reader);
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnByteVectorValues);

            final Scorer scorer = exactSearcher.exactSearchScorer(leafReaderContext, exactSearcherContextBuilder.build());
            assertNotNull(scorer);
            final DocIdSetIterator iterator = scorer.iterator();
            int docId = iterator.nextDoc();
            assertNotEquals(DocIdSetIterator.NO_MORE_DOCS, docId);
            float expectedScore = spaceType.getKnnVectorSimilarityFunction().getVectorSimilarityFunction().compare(queryVector, vector);
            assertEquals(expectedScore, scorer.score(), 1e-6f);
        }
    }

    @SneakyThrows
    public void testExactSearch_whenMatchedDocsIsNull_thenSuccess() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final float[] vector = new float[] { 0.3f, 4.0f, 1.0f };
        final SpaceType spaceType = SpaceType.L2;
        int k = 10;
        final KNNQuery query = KNNQuery.builder().field(FIELD_NAME).queryVector(queryVector).k(k).indexName(INDEX_NAME).build();

        final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder exactSearcherContextBuilder =
            ExactSearcher.ExactSearcherContext.builder().field(FIELD_NAME).floatQueryVector(queryVector).k(k);
        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(query.getField())).thenReturn(fieldInfo);
            final KNNVectorValues knnFloatVectorValues = TestVectorValues.createKNNFloatVectorValues(List.of(vector));
            when(leafReaderContext.reader()).thenReturn(reader);
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);

            TopDocs docs = exactSearcher.searchLeaf(leafReaderContext, exactSearcherContextBuilder.build());
            Mockito.verify(fieldInfos).fieldInfo(query.getField());
            Mockito.verify(reader).getFieldInfos();
            Mockito.verify(leafReaderContext).reader();
            assertEquals(1, docs.scoreDocs.length);
            assertEquals(spaceType.getKnnVectorSimilarityFunction().compare(queryVector, vector), docs.scoreDocs[0].score, 1e-6f);
        }
    }

    /**
     * With no filter there is no cardinality to read at the call site, so the distance computations have to be
     * counted from the scoring loop itself. Every vector in the segment is scored, so the counter must advance
     * even though the matched-docs iterator is null.
     */
    @SneakyThrows
    public void testExactSearch_whenMatchedDocsIsNull_thenCountsDistanceComputations() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final List<float[]> vectors = List.of(
            new float[] { 0.3f, 4.0f, 1.0f },
            new float[] { 1.3f, 2.0f, 5.0f },
            new float[] { 0.9f, 1.0f, 0.5f }
        );
        final SpaceType spaceType = SpaceType.L2;
        final int k = 10;

        final long before = KNNCounter.EXACT_DISTANCE_COMPUTATIONS.getCount();

        final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder exactSearcherContextBuilder =
            ExactSearcher.ExactSearcherContext.builder().field(FIELD_NAME).floatQueryVector(queryVector).k(k);
        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);
            final KNNVectorValues knnFloatVectorValues = TestVectorValues.createKNNFloatVectorValues(vectors);
            when(leafReaderContext.reader()).thenReturn(reader);
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);

            exactSearcher.searchLeaf(leafReaderContext, exactSearcherContextBuilder.build());

            assertEquals(before + vectors.size(), (long) KNNCounter.EXACT_DISTANCE_COMPUTATIONS.getCount());
        }
    }

    @SneakyThrows
    public void testRadialSearchExactSearch_whenSegmentHasNoVectorField_thenNoDocsReturned() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        KNNQuery.Context context = new KNNQuery.Context(10);
        final KNNQuery query = KNNQuery.builder()
            .field(FIELD_NAME)
            .queryVector(queryVector)
            .context(context)
            .radius(1.0f)
            .indexName(INDEX_NAME)
            .build();

        final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder exactSearcherContextBuilder =
            ExactSearcher.ExactSearcherContext.builder().field(FIELD_NAME).floatQueryVector(queryVector);

        ExactSearcher exactSearcher = new ExactSearcher(null);
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(query.getField())).thenReturn(null);
        TopDocs docs = exactSearcher.searchLeaf(leafReaderContext, exactSearcherContextBuilder.build());
        Mockito.verify(fieldInfos).fieldInfo(query.getField());
        Mockito.verify(reader).getFieldInfos();
        Mockito.verify(leafReaderContext).reader();
        assertEquals(0, docs.scoreDocs.length);
    }

    @SneakyThrows
    public void testRadialSearch_whenNoEngineFiles_thenSuccess() {
        doTestRadialSearch_whenNoEngineFiles_thenSuccess(false);
        doTestRadialSearch_whenNoEngineFiles_thenSuccess(true);
    }

    @SneakyThrows
    public void testExactSearch_whenQuantizationWithoutADC_thenSuccess() {
        try (
            MockedStatic<KNNVectorValuesFactory> valuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class);
            MockedStatic<org.opensearch.knn.index.query.SegmentLevelQuantizationInfo> quantizationInfoMockedStatic = Mockito.mockStatic(
                org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.class
            );
            MockedStatic<org.opensearch.knn.index.query.SegmentLevelQuantizationUtil> quantizationUtilMockedStatic = Mockito.mockStatic(
                org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.class
            )
        ) {
            final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
            final byte[] quantizedQueryVector = new byte[] { 1, 0, 1 };
            final List<float[]> floatVectors = List.of(
                new float[] { 1, 2, 3 },
                new float[] { 4, 5, 6 },
                new float[] { 2, 3, 4 },
                new float[] { 7, 8, 9 },
                new float[] { 0, 1, 2 }
            );
            final List<byte[]> quantizedDataVectors = List.of(
                new byte[] { 1, 0, 1 },
                new byte[] { 0, 1, 0 },
                new byte[] { 1, 1, 0 },
                new byte[] { 0, 0, 1 },
                new byte[] { 1, 1, 1 }
            );
            final SpaceType spaceType = SpaceType.L2;
            final int k = 10;

            final ExactSearcher.ExactSearcherContext exactSearcherContext = ExactSearcher.ExactSearcherContext.builder()
                .field(FIELD_NAME)
                .floatQueryVector(queryVector)
                .useQuantizedVectorsForSearch(true)
                .k(k)
                .build();

            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);

            final org.opensearch.knn.index.query.SegmentLevelQuantizationInfo quantizationInfo = mock(
                org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.class
            );
            quantizationInfoMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.build(reader, fieldInfo, FIELD_NAME)
            ).thenReturn(quantizationInfo);
            quantizationUtilMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.isAdcEnabled(quantizationInfo)
            ).thenReturn(false);
            quantizationUtilMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.quantizeVector(queryVector, quantizationInfo)
            ).thenReturn(quantizedQueryVector);

            final KNNVectorValues knnFloatVectorValues = TestVectorValues.createKNNFloatVectorValues(floatVectors);
            final KNNVectorValues knnByteVectorValues = TestVectorValues.createKNNBinaryVectorValues(quantizedDataVectors);
            valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);
            valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader, true))
                .thenReturn(knnByteVectorValues);

            TopDocs docs = exactSearcher.searchLeaf(leafReaderContext, exactSearcherContext);
            assertEquals(quantizedDataVectors.size(), docs.scoreDocs.length);

            final List<Float> expectedScores = quantizedDataVectors.stream()
                .map(quantizedVector -> SpaceType.HAMMING.getKnnVectorSimilarityFunction().compare(quantizedQueryVector, quantizedVector))
                .sorted(Comparator.reverseOrder())
                .toList();
            final List<Float> actualScores = Arrays.stream(docs.scoreDocs).map(scoreDoc -> scoreDoc.score).toList();
            assertEquals(expectedScores, actualScores);
        }
    }

    @SneakyThrows
    public void testExactSearch_whenQuantizationWithADC_thenSuccess() {
        try (
            MockedStatic<KNNVectorValuesFactory> valuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class);
            MockedStatic<org.opensearch.knn.index.query.SegmentLevelQuantizationInfo> quantizationInfoMockedStatic = Mockito.mockStatic(
                org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.class
            );
            MockedStatic<org.opensearch.knn.index.query.SegmentLevelQuantizationUtil> quantizationUtilMockedStatic = Mockito.mockStatic(
                org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.class
            )
        ) {
            final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
            final List<float[]> floatVectors = List.of(
                new float[] { 1, 2, 3 },
                new float[] { 4, 5, 6 },
                new float[] { 2, 3, 4 },
                new float[] { 7, 8, 9 },
                new float[] { 0, 1, 2 }
            );
            final List<byte[]> quantizedDataVectors = List.of(
                new byte[] { 1, 0, 1 },
                new byte[] { 0, 1, 0 },
                new byte[] { 1, 1, 0 },
                new byte[] { 0, 0, 1 },
                new byte[] { 1, 1, 1 }
            );
            final SpaceType spaceType = SpaceType.L2;
            final int k = 10;

            final ExactSearcher.ExactSearcherContext exactSearcherContext = ExactSearcher.ExactSearcherContext.builder()
                .field(FIELD_NAME)
                .floatQueryVector(queryVector)
                .useQuantizedVectorsForSearch(true)
                .k(k)
                .build();

            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(fieldInfo.getAttribute(QFRAMEWORK_CONFIG)).thenReturn("type=binary,bits=2,random_rotation=false,enable_adc=true");
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);

            final org.opensearch.knn.index.query.SegmentLevelQuantizationInfo quantizationInfo = mock(
                org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.class
            );
            quantizationInfoMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.build(reader, fieldInfo, FIELD_NAME)
            ).thenReturn(quantizationInfo);
            quantizationUtilMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.isAdcEnabled(quantizationInfo)
            ).thenReturn(true);
            quantizationUtilMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.transformVectorWithADC(
                    queryVector,
                    quantizationInfo,
                    spaceType
                )
            ).thenAnswer(invocation -> null);

            final KNNVectorValues knnFloatVectorValues = TestVectorValues.createKNNFloatVectorValues(floatVectors);
            final KNNVectorValues knnByteVectorValues = TestVectorValues.createKNNBinaryVectorValues(quantizedDataVectors);
            valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);
            valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader, true))
                .thenReturn(knnByteVectorValues);

            TopDocs docs = exactSearcher.searchLeaf(leafReaderContext, exactSearcherContext);
            assertEquals(quantizedDataVectors.size(), docs.scoreDocs.length);

            quantizationUtilMockedStatic.verify(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.transformVectorWithADC(
                    queryVector,
                    quantizationInfo,
                    spaceType
                )
            );

            final List<Float> expectedScores = quantizedDataVectors.stream()
                .map(quantizedVector -> KNNScoringUtil.scoreWithADC(queryVector, quantizedVector, spaceType))
                .sorted(Comparator.reverseOrder())
                .toList();
            final List<Float> actualScores = Arrays.stream(docs.scoreDocs).map(scoreDoc -> scoreDoc.score).toList();
            assertEquals(expectedScores, actualScores);
        }
    }

    @SneakyThrows
    public void testExactSearch_whenQuantizationWithADC_thenQueryVectorNotMutated() {
        try (
            MockedStatic<KNNVectorValuesFactory> valuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class);
            MockedStatic<org.opensearch.knn.index.query.SegmentLevelQuantizationInfo> quantizationInfoMockedStatic = Mockito.mockStatic(
                org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.class
            );
            MockedStatic<org.opensearch.knn.index.query.SegmentLevelQuantizationUtil> quantizationUtilMockedStatic = Mockito.mockStatic(
                org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.class
            )
        ) {
            final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
            final float[] queryVectorSnapshot = queryVector.clone();
            final List<byte[]> quantizedDataVectors = List.of(new byte[] { 1, 0, 1 }, new byte[] { 0, 1, 0 }, new byte[] { 1, 1, 1 });
            final SpaceType spaceType = SpaceType.L2;

            final ExactSearcher.ExactSearcherContext exactSearcherContext = ExactSearcher.ExactSearcherContext.builder()
                .field(FIELD_NAME)
                .floatQueryVector(queryVector)
                .useQuantizedVectorsForSearch(true)
                .k(10)
                .build();

            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(fieldInfo.getAttribute(QFRAMEWORK_CONFIG)).thenReturn("type=binary,bits=1,random_rotation=false,enable_adc=true");
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);

            final org.opensearch.knn.index.query.SegmentLevelQuantizationInfo quantizationInfo = mock(
                org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.class
            );
            quantizationInfoMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationInfo.build(reader, fieldInfo, FIELD_NAME)
            ).thenReturn(quantizationInfo);
            quantizationUtilMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.isAdcEnabled(quantizationInfo)
            ).thenReturn(true);
            quantizationUtilMockedStatic.when(
                () -> org.opensearch.knn.index.query.SegmentLevelQuantizationUtil.transformVectorWithADC(any(float[].class), any(), any())
            ).thenAnswer(invocation -> {
                float[] vec = invocation.getArgument(0);
                for (int i = 0; i < vec.length; i++) {
                    vec[i] = 999.0f;
                }
                return null;
            });

            final KNNVectorValues knnFloatVectorValues = TestVectorValues.createKNNFloatVectorValues(
                List.of(new float[] { 1, 2, 3 }, new float[] { 4, 5, 6 }, new float[] { 2, 3, 4 })
            );
            final KNNVectorValues knnByteVectorValues = TestVectorValues.createKNNBinaryVectorValues(quantizedDataVectors);
            valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);
            valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader, true))
                .thenReturn(knnByteVectorValues);

            exactSearcher.searchLeaf(leafReaderContext, exactSearcherContext);

            assertArrayEquals("ADC transformation must not mutate the shared query vector", queryVectorSnapshot, queryVector, 0.0f);
        }
    }

    @SneakyThrows
    private void doTestRadialSearch_whenNoEngineFiles_thenSuccess(final boolean memoryOptimizedSearchEnabled) {
        // Prepare data before mocking static factory
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final SpaceType spaceType = randomFrom(SpaceType.L2, SpaceType.INNER_PRODUCT);
        final List<float[]> dataVectors = Arrays.asList(
            new float[] { 11.0f, 12.0f, 13.0f },
            new float[] { 14.0f, 15.0f, 16.0f },
            new float[] { 17.0f, 18.0f, 19.0f }
        );
        final List<Float> expectedScores = dataVectors.stream()
            .map(vector -> spaceType.getKnnVectorSimilarityFunction().compare(queryVector, vector))
            .sorted(Comparator.reverseOrder())
            .collect(Collectors.toList());
        final Float score = Collections.min(expectedScores);
        final TestVectorValues.PreDefinedFloatVectorValues preDefinedFloatVectorValues = new TestVectorValues.PreDefinedFloatVectorValues(
            dataVectors,
            spaceType.getKnnVectorSimilarityFunction().getVectorSimilarityFunction()
        );
        final KNNVectorValues<float[]> knnFloatVectorValues = KNNVectorValuesFactory.getVectorValues(
            VectorDataType.FLOAT,
            preDefinedFloatVectorValues
        );

        try (MockedStatic<KNNVectorValuesFactory> valuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            // Since memory optimized searching relies on Lucene's score framework, we can use minScore as a radius without having to
            // convert it. We should not convert it as it treats minScore as a distance.
            final float radius = memoryOptimizedSearchEnabled ? score : KNNEngine.FAISS.scoreToRadialThreshold(score, spaceType);
            final int maxResults = 1000;
            final KNNQuery.Context context = mock(KNNQuery.Context.class);
            when(context.getMaxResultWindow()).thenReturn(maxResults);
            KNNWeight.initialize(null);

            // Create exact search context
            final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder exactSearcherContextBuilder =
                ExactSearcher.ExactSearcherContext.builder()
                    // setting to true, so that if quantization details are present we want to do search on the quantized
                    // vectors as this flow is used in first pass of search.
                    .useQuantizedVectorsForSearch(false)
                    .floatQueryVector(queryVector)
                    .radius(radius)
                    .isMemoryOptimizedSearchEnabled(memoryOptimizedSearchEnabled)
                    .maxResultWindow(maxResults)
                    .field(FIELD_NAME);

            // Create exact searcher
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            // Set up segment + Lucene Directory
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

            // Mocking field infos
            final Path path = mock(Path.class);
            when(directory.getDirectory()).thenReturn(path);
            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(any())).thenReturn(fieldInfo);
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
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());

            valuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);

            // Now, perform exact search and do a validation
            final TopDocs topDocs = exactSearcher.searchLeaf(leafReaderContext, exactSearcherContextBuilder.build());
            assertEquals(topDocs.scoreDocs.length, dataVectors.size());
            List<Float> actualScores = Arrays.stream(topDocs.scoreDocs).map(scoreDoc -> scoreDoc.score).toList();
            assertEquals(expectedScores, actualScores);
        }
    }

    @SneakyThrows
    public void testExactSearchScorer_whenSegmentHasNoVectorField_thenReturnsNull() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };

        final ExactSearcher.ExactSearcherContext exactSearcherContext = ExactSearcher.ExactSearcherContext.builder()
            .field(FIELD_NAME)
            .floatQueryVector(queryVector)
            .k(10)
            .build();

        ExactSearcher exactSearcher = new ExactSearcher(null);
        final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
        final SegmentReader reader = mock(SegmentReader.class);
        when(leafReaderContext.reader()).thenReturn(reader);

        final FieldInfos fieldInfos = mock(FieldInfos.class);
        when(reader.getFieldInfos()).thenReturn(fieldInfos);
        when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(null);

        Scorer scorer = exactSearcher.exactSearchScorer(leafReaderContext, exactSearcherContext);
        assertNull(scorer);
    }

    @SneakyThrows
    public void testExactSearchScorer_kSearch_returnsFullPrecisionScorer() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final SpaceType spaceType = SpaceType.L2;
        final List<float[]> dataVectors = List.of(
            new float[] { 1.0f, 2.0f, 3.0f },
            new float[] { 4.0f, 5.0f, 6.0f },
            new float[] { 0.0f, 1.0f, 2.0f }
        );
        final VectorSimilarityFunction similarityFunction = spaceType.getKnnVectorSimilarityFunction().getVectorSimilarityFunction();

        final TestVectorValues.PreDefinedFloatVectorValues floatVectorValues = new TestVectorValues.PreDefinedFloatVectorValues(
            dataVectors,
            similarityFunction
        );
        final KNNVectorValues knnFloatVectorValues = KNNVectorValuesFactory.getVectorValues(VectorDataType.FLOAT, floatVectorValues);

        DocIdSetIterator matchedDocsIterator = DocIdSetIterator.all(dataVectors.size());

        final ExactSearcher.ExactSearcherContext exactSearcherContext = ExactSearcher.ExactSearcherContext.builder()
            .field(FIELD_NAME)
            .floatQueryVector(queryVector)
            .matchedDocsIterator(matchedDocsIterator)
            .k(10)
            .build();

        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);

            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);

            Scorer scorer = exactSearcher.exactSearchScorer(leafReaderContext, exactSearcherContext);
            assertNotNull(scorer);
            assertTrue(scorer instanceof BulkVectorScorer);

            // Verify the scorer returns all docs with correct scores
            List<Float> actualScores = new ArrayList<>();
            DocIdSetIterator iter = scorer.iterator();
            while (iter.nextDoc() != DocIdSetIterator.NO_MORE_DOCS) {
                actualScores.add(scorer.score());
            }

            assertEquals(dataVectors.size(), actualScores.size());
            for (int i = 0; i < dataVectors.size(); i++) {
                float expected = similarityFunction.compare(queryVector, dataVectors.get(i));
                assertEquals(expected, actualScores.get(i), 1e-5f);
            }
        }
    }

    @SneakyThrows
    public void testExactSearchScorer_whenVectorScorerIsNull_thenThrowsIllegalStateException() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final SpaceType spaceType = SpaceType.L2;

        final ExactSearcher.ExactSearcherContext exactSearcherContext = ExactSearcher.ExactSearcherContext.builder()
            .field(FIELD_NAME)
            .floatQueryVector(queryVector)
            .k(10)
            .build();

        try (
            MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class);
            MockedStatic<VectorScorers> vectorScorersMockedStatic = Mockito.mockStatic(VectorScorers.class)
        ) {
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);

            final List<float[]> dataVectors = List.of(new float[] { 1.0f, 2.0f, 3.0f });
            final KNNVectorValues knnFloatVectorValues = TestVectorValues.createKNNFloatVectorValues(dataVectors);
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);

            vectorScorersMockedStatic.when(() -> VectorScorers.createScorer(any(), any(float[].class), any(), any(), any(), any(), any()))
                .thenReturn(null);

            IllegalStateException exception = expectThrows(
                IllegalStateException.class,
                () -> exactSearcher.exactSearchScorer(leafReaderContext, exactSearcherContext)
            );
            assertTrue(exception.getMessage().contains("VectorScorer is null"));
        }
    }

    @SneakyThrows
    public void testExactSearchScorer_radialSearch_returnsMinScoreScorer() {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final SpaceType spaceType = SpaceType.L2;
        final List<float[]> dataVectors = List.of(
            new float[] { 0.1f, 2.0f, 3.0f },
            new float[] { 100.0f, 100.0f, 100.0f },
            new float[] { 0.2f, 2.1f, 3.1f }
        );
        final VectorSimilarityFunction similarityFunction = spaceType.getKnnVectorSimilarityFunction().getVectorSimilarityFunction();

        // Compute scores to set a threshold
        float score0 = similarityFunction.compare(queryVector, dataVectors.get(0));
        float score1 = similarityFunction.compare(queryVector, dataVectors.get(1));
        float score2 = similarityFunction.compare(queryVector, dataVectors.get(2));

        // score0 and score2 should be high (close vectors), score1 should be low (far vector)
        float minScore = (score1 + Math.min(score0, score2)) / 2.0f;

        final TestVectorValues.PreDefinedFloatVectorValues floatVectorValues = new TestVectorValues.PreDefinedFloatVectorValues(
            dataVectors,
            similarityFunction
        );
        final KNNVectorValues knnFloatVectorValues = KNNVectorValuesFactory.getVectorValues(VectorDataType.FLOAT, floatVectorValues);

        DocIdSetIterator matchedDocsIterator = DocIdSetIterator.all(dataVectors.size());

        final ExactSearcher.ExactSearcherContext exactSearcherContext = ExactSearcher.ExactSearcherContext.builder()
            .field(FIELD_NAME)
            .floatQueryVector(queryVector)
            .matchedDocsIterator(matchedDocsIterator)
            .radius(minScore)
            .isMemoryOptimizedSearchEnabled(true)
            .k(10)
            .build();

        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            when(leafReaderContext.reader()).thenReturn(reader);

            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(spaceType.getValue());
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
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);

            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader))
                .thenReturn(knnFloatVectorValues);

            Scorer scorer = exactSearcher.exactSearchScorer(leafReaderContext, exactSearcherContext);
            assertNotNull(scorer);
            assertTrue(scorer instanceof BulkVectorScorer);

            // Verify the scorer only returns docs passing the minScore threshold
            List<Integer> matchedDocIds = new ArrayList<>();
            List<Float> actualScores = new ArrayList<>();
            DocIdSetIterator iter = scorer.iterator();
            while (iter.nextDoc() != DocIdSetIterator.NO_MORE_DOCS) {
                matchedDocIds.add(iter.docID());
                actualScores.add(scorer.score());
            }

            // doc 1 (far vector) should be filtered out
            for (int docId : matchedDocIds) {
                float docScore = similarityFunction.compare(queryVector, dataVectors.get(docId));
                assertTrue("doc " + docId + " should meet min score threshold", docScore >= minScore);
            }
            assertFalse("doc 1 should be filtered out", matchedDocIds.contains(1));
        }
    }

    public void testExactSearch_whenTimeoutAlreadyFired_thenNoDocsReturned() {
        final TopDocs docs = exactSearchWithTimeout(randomVectors(1000), 10, false, () -> true);

        assertEquals(0, docs.scoreDocs.length);
    }

    public void testExactSearch_whenTimeoutNeverFires_thenTopKReturned() {
        final TopDocs docs = exactSearchWithTimeout(randomVectors(1000), 10, false, () -> false);

        assertEquals(10, docs.scoreDocs.length);
    }

    public void testExactSearch_whenTimeoutFiresWhileCollectingTopK_thenStopsScanning() {
        // Without the timeout the top-k loop visits every batch; most are skipped as non-competitive once the heap
        // is full, and the check must still run for those.
        final List<float[]> vectors = randomVectors(5000);
        final AtomicInteger checksWithoutTimeout = new AtomicInteger();
        exactSearchWithTimeout(vectors, 10, false, () -> {
            checksWithoutTimeout.incrementAndGet();
            return false;
        });
        final AtomicInteger checksWithTimeout = new AtomicInteger();
        exactSearchWithTimeout(vectors, 10, false, () -> checksWithTimeout.incrementAndGet() > 3);

        assertTrue("expected the full scan to span more than 4 batches", checksWithoutTimeout.get() > 4);
        assertTrue(
            "the scan must stop soon after the timeout fires, got " + checksWithTimeout.get() + " checks",
            checksWithTimeout.get() < checksWithoutTimeout.get()
        );
    }

    public void testExactSearch_whenTimeoutFiresWhileScoringAllDocs_thenReturnsPartialResults() {
        final List<float[]> vectors = randomVectors(5000);
        final AtomicInteger checks = new AtomicInteger();
        // k >= matched docs routes to scoreAllDocs, which keeps every scored doc.
        final TopDocs docs = exactSearchWithTimeout(vectors, vectors.size(), true, () -> checks.incrementAndGet() > 1);

        assertTrue("expected at least one batch before the timeout", docs.scoreDocs.length > 0);
        assertTrue(
            "expected fewer than all " + vectors.size() + " docs, got " + docs.scoreDocs.length,
            docs.scoreDocs.length < vectors.size()
        );
    }

    @SneakyThrows
    private TopDocs exactSearchWithTimeout(
        final List<float[]> vectors,
        final int k,
        final boolean withMatchedDocs,
        final QueryTimeout queryTimeout
    ) {
        final float[] queryVector = new float[] { 0.1f, 2.0f, 3.0f };
        final ExactSearcher.ExactSearcherContext.ExactSearcherContextBuilder contextBuilder = ExactSearcher.ExactSearcherContext.builder()
            .field(FIELD_NAME)
            .floatQueryVector(queryVector)
            .k(k)
            .queryTimeout(queryTimeout);
        if (withMatchedDocs) {
            contextBuilder.matchedDocsIterator(DocIdSetIterator.all(vectors.size())).numberOfMatchedDocs(vectors.size());
        }

        try (MockedStatic<KNNVectorValuesFactory> vectorValuesFactoryMockedStatic = Mockito.mockStatic(KNNVectorValuesFactory.class)) {
            final ExactSearcher exactSearcher = new ExactSearcher(null);
            final LeafReaderContext leafReaderContext = mock(LeafReaderContext.class);
            final SegmentReader reader = mock(SegmentReader.class);
            final FieldInfos fieldInfos = mock(FieldInfos.class);
            final FieldInfo fieldInfo = mock(FieldInfo.class);
            when(fieldInfo.getAttribute(SPACE_TYPE)).thenReturn(SpaceType.L2.getValue());
            when(reader.getFieldInfos()).thenReturn(fieldInfos);
            when(fieldInfos.fieldInfo(FIELD_NAME)).thenReturn(fieldInfo);
            when(leafReaderContext.reader()).thenReturn(reader);
            final KNNVectorValues<float[]> vectorValues = TestVectorValues.createKNNFloatVectorValues(vectors);
            vectorValuesFactoryMockedStatic.when(() -> KNNVectorValuesFactory.getVectorValues(fieldInfo, reader)).thenReturn(vectorValues);

            return exactSearcher.searchLeaf(leafReaderContext, contextBuilder.build());
        }
    }

    private static List<float[]> randomVectors(final int count) {
        final List<float[]> vectors = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            vectors.add(new float[] { randomFloat(), randomFloat(), randomFloat() });
        }
        return vectors;
    }
}
