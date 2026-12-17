/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN990Codec;

import java.nio.charset.StandardCharsets;

import com.google.common.collect.ImmutableSet;
import lombok.SneakyThrows;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorScorerUtil;
import org.apache.lucene.codecs.hnsw.FlatVectorsFormat;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.SegmentInfo;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.junit.Assert;
import org.mockito.MockedStatic;
import org.mockito.Mockito;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.common.KNNConstants;
import org.opensearch.knn.index.codec.nativeindex.AbstractNativeEnginesKnnVectorsReader;
import org.opensearch.knn.index.codec.KNNCodecTestUtil;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.mapper.KNNVectorFieldMapper;
import org.opensearch.knn.memoryoptsearch.VectorSearcher;
import org.opensearch.knn.memoryoptsearch.VectorSearcherFactory;

import java.io.IOException;
import java.lang.reflect.Field;
import java.util.Collections;
import java.util.Set;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.argThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockStatic;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.opensearch.knn.common.KNNConstants.KNN_ENGINE;
import static org.opensearch.knn.common.KNNConstants.QFRAMEWORK_CONFIG;

public class NativeEngines990KnnVectorsReaderTests extends KNNTestCase {
    @SneakyThrows
    public void testWhenMemoryOptimizedSearchIsEnabled_emptyCase() {
        // Prepare field infos
        final FieldInfo[] fieldInfoArray = new FieldInfo[] {};
        final FieldInfos fieldInfos = new FieldInfos(fieldInfoArray);

        // Load vector searchers
        final NativeEngines990KnnVectorsReader reader = createReader(fieldInfos, Collections.emptySet(), null);

        final AbstractNativeEnginesKnnVectorsReader.VectorSearcherHolder vectorSearchers = getVectorSearcherHolders(reader);
        assertFalse(vectorSearchers.isSet());
    }

    public void testFlatVectorReaderIsCalled_whenNoQuantization() throws IOException {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("field1")
            .fieldNumber(0)
            .addAttribute(KNN_ENGINE, KNNEngine.FAISS.getName())
            .addAttribute(KNNVectorFieldMapper.KNN_FIELD, "true")
            .vectorEncoding(VectorEncoding.FLOAT32)
            .build();

        FieldInfo[] fieldInfoArray = new FieldInfo[] { fieldInfo };
        final FieldInfos fieldInfos = new FieldInfos(fieldInfoArray);

        final FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
        NativeEngines990KnnVectorsReader reader = createReader(fieldInfos, Set.of(), flatVectorsReader);
        reader.getByteVectorValues("field1");
        verify(flatVectorsReader).getByteVectorValues("field1");
    }

    public void testBinaryVectorValuesIsCalled_whenQuantizationIsAvailable_thenSuccess() throws IOException {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("field1")
            .fieldNumber(0)
            .addAttribute(KNN_ENGINE, KNNEngine.FAISS.getName())
            .addAttribute(QFRAMEWORK_CONFIG, "type=binary,bits=2")
            .addAttribute(KNNVectorFieldMapper.KNN_FIELD, "true")
            .build();

        FieldInfo[] fieldInfoArray = new FieldInfo[] { fieldInfo };
        final FieldInfos fieldInfos = new FieldInfos(fieldInfoArray);

        KNNEngine mockFaiss = spy(KNNEngine.FAISS);
        VectorSearcherFactory mockFactory = mock(VectorSearcherFactory.class);
        VectorSearcher mockSearcher = mock(VectorSearcher.class);
        when(mockSearcher.getByteVectorValues(any())).thenReturn(mock(ByteVectorValues.class));
        when(mockFaiss.getVectorSearcherFactory()).thenReturn(mockFactory);
        when(mockFactory.createVectorSearcher(any(), any(), any(), any(), any())).thenReturn(mockSearcher);

        final FloatVectorValues mockFloatValues = mock(FloatVectorValues.class);
        when(mockFloatValues.iterator()).thenReturn(mock(KnnVectorValues.DocIndexIterator.class));
        final FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
        when(flatVectorsReader.getFloatVectorValues("field1")).thenReturn(mockFloatValues);
        try (MockedStatic<KNNEngine> mockedStatic = mockStatic(KNNEngine.class)) {
            mockedStatic.when(() -> KNNEngine.getEngine(any())).thenReturn(mockFaiss);
            final Set<String> filesInSegment = Set.of("_0_165_field1.faiss");
            mockedStatic.when(KNNEngine::getEnginesThatCreateCustomSegmentFiles).thenReturn(ImmutableSet.of(mockFaiss));
            NativeEngines990KnnVectorsReader reader = createReader(fieldInfos, filesInSegment, flatVectorsReader);
            reader.getByteVectorValues("field1");
            verify(mockSearcher).getByteVectorValues(any());
            verify(flatVectorsReader, Mockito.never()).getByteVectorValues("field1");
        }
    }

    public void testFlatVectorReaderIsCalled_whenEncodingIsByte_thenSuccess() throws IOException {
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("field1")
            .fieldNumber(0)
            .addAttribute(KNN_ENGINE, KNNEngine.FAISS.getName())
            .addAttribute(KNNVectorFieldMapper.KNN_FIELD, "true")
            .vectorEncoding(VectorEncoding.BYTE)
            .build();

        FieldInfo[] fieldInfoArray = new FieldInfo[] { fieldInfo };
        final FieldInfos fieldInfos = new FieldInfos(fieldInfoArray);

        final FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
        NativeEngines990KnnVectorsReader reader = createReader(fieldInfos, Set.of(), flatVectorsReader);
        reader.getByteVectorValues("field1");
        verify(flatVectorsReader).getByteVectorValues("field1");
    }

    @SneakyThrows
    public void testWhenMemoryOptimizedSearchIsEnabled_mixedCase() {
        KNNEngine mockFaiss = spy(KNNEngine.FAISS);
        VectorSearcherFactory mockFactory = mock(VectorSearcherFactory.class);
        when(mockFactory.createVectorSearcher(any(), any(), any(), any(), any())).thenReturn(mock(VectorSearcher.class));
        when(mockFaiss.getVectorSearcherFactory()).thenReturn(mockFactory);
        try (MockedStatic<KNNEngine> mockedStatic = mockStatic(KNNEngine.class)) {
            // Prepare field infos
            // - field1: Non KNN field
            // - field2: KNN field, but using Lucene engine
            // - field3: KNN field, FAISS
            // - field4: KNN field, FAISS
            // - field5: KNN field, FAISS, but it does not have file for some reason.
            final FieldInfo[] fieldInfoArray = new FieldInfo[] {
                createFieldInfo("field1", null, 0),
                createFieldInfo("field2", KNNEngine.LUCENE, 1),
                createFieldInfo("field3", mockFaiss, 2),
                createFieldInfo("field4", mockFaiss, 3),
                createFieldInfo("field5", mockFaiss, 4) };
            final FieldInfos fieldInfos = new FieldInfos(fieldInfoArray);
            final Set<String> filesInSegment = Set.of("_0_165_field3.faiss", "_0_165_field4.faiss");

            mockedStatic.when(() -> KNNEngine.getEngine(any())).thenAnswer(invocation -> {
                final String strArg = invocation.getArgument(0);
                // Intercept FAISS engine to return mock
                if (strArg.equals(KNNEngine.FAISS.getName())) {
                    return mockFaiss;
                }

                // Otherwise return Lucene, as field2 is using Lucene.
                return KNNEngine.LUCENE;
            });

            mockedStatic.when(KNNEngine::getEnginesThatCreateCustomSegmentFiles).thenReturn(ImmutableSet.of(mockFaiss));
            FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
            when(flatVectorsReader.getFlatVectorScorer("test_field")).thenReturn(FlatVectorScorerUtil.getLucene99FlatVectorsScorer());
            final NativeEngines990KnnVectorsReader reader_field_2 = createReader(fieldInfos, filesInSegment, flatVectorsReader);
            final NativeEngines990KnnVectorsReader reader_field_3 = createReader(fieldInfos, filesInSegment, flatVectorsReader);
            final NativeEngines990KnnVectorsReader reader_field_4 = createReader(fieldInfos, filesInSegment, flatVectorsReader);

            assertFalse(getVectorSearcherHolders(reader_field_2).isSet());
            assertFalse(getVectorSearcherHolders(reader_field_3).isSet());
            assertFalse(getVectorSearcherHolders(reader_field_4).isSet());

            // Try search for supported field types
            reader_field_2.search("field3", new float[] { 1, 2, 3, 4 }, null, null);
            reader_field_3.search("field4", new float[] { 1, 2, 3, 4 }, null, null);
            Assert.assertThrows(
                UnsupportedOperationException.class,
                () -> { reader_field_4.search("field5", new float[] { 1, 2, 3, 4 }, null, null); }
            );

            // Check holders are set now
            assertTrue(getVectorSearcherHolders(reader_field_2).isSet());
            assertTrue(getVectorSearcherHolders(reader_field_3).isSet());
        }
    }

    @SneakyThrows
    public void testGetMergeInstance_whenFlatReaderReturnsNewInstance_thenDelegatesToMergeFlatReader() {
        final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { createFieldInfo("field1", KNNEngine.FAISS, 0) });
        final FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
        final FlatVectorsReader mergeFlatVectorsReader = mock(FlatVectorsReader.class);
        final FloatVectorValues expectedValues = mock(FloatVectorValues.class);
        when(flatVectorsReader.getMergeInstance()).thenReturn(mergeFlatVectorsReader);
        when(mergeFlatVectorsReader.getFloatVectorValues("field1")).thenReturn(expectedValues);

        final NativeEngines990KnnVectorsReader reader = createReader(fieldInfos, Collections.emptySet(), flatVectorsReader);
        final KnnVectorsReader mergeInstance = reader.getMergeInstance();

        assertNotSame(reader, mergeInstance);
        assertTrue(mergeInstance instanceof NativeEngines990KnnVectorsReader);
        assertSame(expectedValues, mergeInstance.getFloatVectorValues("field1"));
        mergeInstance.checkIntegrity();
        mergeInstance.finishMerge();
        mergeInstance.close();

        verify(mergeFlatVectorsReader).checkIntegrity();
        verify(mergeFlatVectorsReader).finishMerge();
        verify(mergeFlatVectorsReader, never()).close();
        verify(flatVectorsReader, never()).close();
    }

    @SneakyThrows
    public void testGetMergeInstance_whenFlatReaderReturnsSelf_thenRejectsSearchAndPreservesSearchReader() {
        final FieldInfos fieldInfos = new FieldInfos(new FieldInfo[] { createFieldInfo("field1", KNNEngine.FAISS, 0) });
        final FlatVectorsReader flatVectorsReader = mock(FlatVectorsReader.class);
        when(flatVectorsReader.getMergeInstance()).thenReturn(flatVectorsReader);

        final VectorSearcher searcher = mock(VectorSearcher.class);
        final float[] query = { 1, 2, 3 };
        try (NativeEngines990KnnVectorsReader reader = createReader(fieldInfos, Collections.emptySet(), flatVectorsReader)) {
            getVectorSearcherHolders(reader).setVectorSearcher(searcher);
            final KnnVectorsReader merge = reader.getMergeInstance();
            assertNotSame(reader, merge);
            expectThrows(IllegalStateException.class, () -> merge.search("field1", query, null, null));
            verify(searcher, never()).search(query, null, null);

            merge.close();
            merge.finishMerge();
            verify(flatVectorsReader).finishMerge();
            verify(flatVectorsReader, never()).close();
            verify(searcher, never()).close();
            reader.search("field1", query, null, null);
            verify(searcher).search(query, null, null);
        }
        verify(searcher).close();
        verify(flatVectorsReader).close();
    }

    public void testQFrameWarmupUsesPrivateReaderAndClosesItOnFailure() throws IOException {
        final FieldInfo field = KNNCodecTestUtil.FieldInfoBuilder.builder("field1")
            .fieldNumber(0)
            .addAttribute(QFRAMEWORK_CONFIG, "type=binary,bits=2")
            .build();
        final FieldInfos infos = new FieldInfos(new FieldInfo[] { field });
        final SegmentReadState state = new SegmentReadState(
            mock(Directory.class),
            mock(SegmentInfo.class),
            infos,
            IOContext.DEFAULT,
            "sq_0"
        );
        final FlatVectorsReader search = mock(FlatVectorsReader.class);
        final FlatVectorsReader warmup = mock(FlatVectorsReader.class);
        final FlatVectorsReader retry = mock(FlatVectorsReader.class);
        final FlatVectorsFormat format = mock(FlatVectorsFormat.class);
        when(format.fieldsReader(any())).thenReturn(warmup, retry);
        final FloatVectorValues values = mock(FloatVectorValues.class);
        when(values.size()).thenReturn(1);
        final IOException failure = new IOException("failed to read vector");
        when(values.vectorValue(0)).thenThrow(failure).thenReturn(new float[] { 1 });
        when(warmup.getFloatVectorValues("field1")).thenReturn(values);
        when(retry.getFloatVectorValues("field1")).thenReturn(values);
        final VectorSearcher searcher = mock(VectorSearcher.class);
        try (NativeEngines990KnnVectorsReader reader = new NativeEngines990KnnVectorsReader(state, search, format)) {
            getVectorSearcherHolders(reader).setVectorSearcher(searcher);
            assertSame(failure, expectThrows(IOException.class, () -> reader.warmUp("field1")));
            verify(warmup).close();
            reader.warmUp("field1");
            verify(retry).close();
            verify(searcher).warmUp();
            verify(format, Mockito.times(2)).fieldsReader(argThat(s -> s.context == IOContext.READONCE && s.segmentSuffix.equals("sq_0")));
            Mockito.verifyNoInteractions(search);
        }
        verify(search).close();
        verify(searcher).close();
    }

    private static FieldInfo createFieldInfo(final String fieldName, final KNNEngine engine, final int fieldNo) {
        final KNNCodecTestUtil.FieldInfoBuilder builder = KNNCodecTestUtil.FieldInfoBuilder.builder(fieldName);
        builder.fieldNumber(fieldNo);
        if (engine != null) {
            builder.addAttribute(KNNVectorFieldMapper.KNN_FIELD, "true");
            builder.addAttribute(KNNConstants.KNN_ENGINE, engine.getName());
        }
        return builder.build();
    }

    @SneakyThrows
    private static NativeEngines990KnnVectorsReader createReader(
        final FieldInfos fieldInfos,
        final Set<String> filesInSegment,
        final FlatVectorsReader flatVectorsReader
    ) {
        // Prepare infra
        final IndexInput mockIndexInput = mock(IndexInput.class);
        final Directory mockDirectory = mock(Directory.class);
        when(mockDirectory.openInput(any(), any())).thenReturn(mockIndexInput);
        final SegmentInfo segmentInfo = mock(SegmentInfo.class);
        when(segmentInfo.files()).thenReturn(filesInSegment);
        when(segmentInfo.getId()).thenReturn((segmentInfo.hashCode() + "").getBytes(StandardCharsets.UTF_8));
        final SegmentReadState readState = new SegmentReadState(mockDirectory, segmentInfo, fieldInfos, IOContext.DEFAULT);

        // Create reader
        final NativeEngines990KnnVectorsReader reader = new NativeEngines990KnnVectorsReader(readState, flatVectorsReader);
        return reader;
    }

    @SneakyThrows
    private static AbstractNativeEnginesKnnVectorsReader.VectorSearcherHolder getVectorSearcherHolders(
        final NativeEngines990KnnVectorsReader reader
    ) {
        final Field tableField = AbstractNativeEnginesKnnVectorsReader.class.getDeclaredField("vectorSearcherHolder");
        tableField.setAccessible(true);
        return (AbstractNativeEnginesKnnVectorsReader.VectorSearcherHolder) tableField.get(reader);
    }
}
