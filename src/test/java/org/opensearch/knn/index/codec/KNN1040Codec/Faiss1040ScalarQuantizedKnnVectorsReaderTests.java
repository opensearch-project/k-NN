/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import java.nio.charset.StandardCharsets;

import com.google.common.collect.ImmutableSet;
import lombok.SneakyThrows;
import org.apache.logging.log4j.Level;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.core.LogEvent;
import org.apache.logging.log4j.core.Logger;
import org.apache.logging.log4j.core.appender.AbstractAppender;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorsReader;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.SegmentInfo;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.store.DataAccessHint;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues;
import org.mockito.MockedStatic;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.common.KNNConstants;
import org.opensearch.knn.index.codec.KNNCodecTestUtil;
import org.opensearch.knn.index.codec.nativeindex.AbstractNativeEnginesKnnVectorsReader;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.mapper.KNNVectorFieldMapper;
import org.opensearch.knn.memoryoptsearch.VectorSearcher;
import org.opensearch.knn.memoryoptsearch.VectorSearcherFactory;

import java.lang.reflect.Field;
import java.nio.file.NoSuchFileException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Set;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockStatic;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

public class Faiss1040ScalarQuantizedKnnVectorsReaderTests extends KNNTestCase {

    @SneakyThrows
    public void testCheckIntegrity_thenDelegatesToFlatReader() {
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        createReader(new FieldInfos(new FieldInfo[0]), Collections.emptySet(), fvr).checkIntegrity();
        verify(fvr).checkIntegrity();
    }

    @SneakyThrows
    public void testGetFloatVectorValues_thenDelegatesToFlatReader() {
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        final FloatVectorValues mockValues = mock(FloatVectorValues.class);
        when(fvr.getFloatVectorValues("f")).thenReturn(mockValues);
        assertSame(mockValues, createReader(new FieldInfos(new FieldInfo[0]), Collections.emptySet(), fvr).getFloatVectorValues("f"));
    }

    @SneakyThrows
    public void testGetByteVectorValues_thenThrowsUnsupported() {
        expectThrows(
            UnsupportedOperationException.class,
            () -> createReader(new FieldInfos(new FieldInfo[0]), Collections.emptySet(), mock(FlatVectorsReader.class)).getByteVectorValues(
                "f"
            )
        );
    }

    @SneakyThrows
    public void testSearchFloat_whenSearcherAvailable_thenDelegates() {
        final FieldInfo fi = createFieldInfo("field1", KNNEngine.FAISS, 0);
        KNNEngine mockFaiss = spy(KNNEngine.FAISS);
        VectorSearcherFactory mockFactory = mock(VectorSearcherFactory.class);
        VectorSearcher mockSearcher = mock(VectorSearcher.class);
        when(mockFaiss.getVectorSearcherFactory()).thenReturn(mockFactory);
        when(
            mockFactory.createVectorSearcher(
                any(Directory.class),
                anyString(),
                any(FieldInfo.class),
                any(IOContext.class),
                any(FlatVectorsReader.class)
            )
        ).thenReturn(mockSearcher);
        try (MockedStatic<KNNEngine> ms = mockStatic(KNNEngine.class)) {
            ms.when(() -> KNNEngine.getEngine(any())).thenReturn(mockFaiss);
            ms.when(KNNEngine::getEnginesThatCreateCustomSegmentFiles).thenReturn(ImmutableSet.of(mockFaiss));
            final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(
                new FieldInfos(new FieldInfo[] { fi }),
                Set.of("_0_165_field1.faiss"),
                mock(FlatVectorsReader.class)
            );
            float[] target = { 1, 2, 3 };
            reader.search("field1", target, null, null);
            verify(mockSearcher).search(target, null, null);
        }
    }

    @SneakyThrows
    public void testSearchFloat_whenNoSearcher_thenThrowsIllegalState() {
        final FieldInfo fi = createFieldInfo("field1", KNNEngine.FAISS, 0);
        KNNEngine mockFaiss = spy(KNNEngine.FAISS);
        when(mockFaiss.getVectorSearcherFactory()).thenReturn(null);

        try (MockedStatic<KNNEngine> ms = mockStatic(KNNEngine.class)) {
            ms.when(() -> KNNEngine.getEngine(any())).thenReturn(mockFaiss);
            ms.when(KNNEngine::getEnginesThatCreateCustomSegmentFiles).thenReturn(ImmutableSet.of(mockFaiss));
            final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(
                new FieldInfos(new FieldInfo[] { fi }),
                Collections.emptySet(),
                mock(FlatVectorsReader.class)
            );
            expectThrows(IllegalStateException.class, () -> reader.search("field1", new float[] { 1, 2, 3 }, null, null));
        }
    }

    @SneakyThrows
    public void testSearchByte_thenThrowsUnsupported() {
        expectThrows(
            UnsupportedOperationException.class,
            () -> createReader(new FieldInfos(new FieldInfo[0]), Collections.emptySet(), mock(FlatVectorsReader.class)).search(
                "f",
                new byte[] { 1 },
                null,
                null
            )
        );
    }

    @SneakyThrows
    public void testClose_thenClosesFlatReaderAndSearcher() {
        final FieldInfo fi = createFieldInfo("field1", KNNEngine.FAISS, 0);
        KNNEngine mockFaiss = spy(KNNEngine.FAISS);
        VectorSearcherFactory mockFactory = mock(VectorSearcherFactory.class);
        VectorSearcher mockSearcher = mock(VectorSearcher.class);
        when(mockFaiss.getVectorSearcherFactory()).thenReturn(mockFactory);
        when(
            mockFactory.createVectorSearcher(
                any(Directory.class),
                anyString(),
                any(FieldInfo.class),
                any(IOContext.class),
                any(FlatVectorsReader.class)
            )
        ).thenReturn(mockSearcher);
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);

        try (MockedStatic<KNNEngine> ms = mockStatic(KNNEngine.class)) {
            ms.when(() -> KNNEngine.getEngine(any())).thenReturn(mockFaiss);
            ms.when(KNNEngine::getEnginesThatCreateCustomSegmentFiles).thenReturn(ImmutableSet.of(mockFaiss));
            final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(
                new FieldInfos(new FieldInfo[] { fi }),
                Set.of("_0_165_field1.faiss"),
                fvr
            );
            reader.search("field1", new float[] { 1, 2, 3 }, null, null);
            reader.close();
            verify(fvr).close();
            verify(mockSearcher).close();
        }
    }

    @SneakyThrows
    public void testClose_whenNoSearcher_thenClosesFlatReaderOnly() {
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        createReader(new FieldInfos(new FieldInfo[0]), Collections.emptySet(), fvr).close();
        verify(fvr).close();
    }

    @SneakyThrows
    public void testGetMergeInstance_whenFlatReaderReturnsNewInstance_thenDelegatesToMergeFlatReader() {
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        final FlatVectorsReader mergeFvr = mock(FlatVectorsReader.class);
        final FloatVectorValues expectedValues = mock(FloatVectorValues.class);
        when(fvr.getMergeInstance()).thenReturn(mergeFvr);
        when(mergeFvr.getFloatVectorValues("f")).thenReturn(expectedValues);

        final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(new FieldInfos(new FieldInfo[0]), Collections.emptySet(), fvr);
        final KnnVectorsReader mergeInstance = reader.getMergeInstance();

        assertNotSame(reader, mergeInstance);
        assertTrue(mergeInstance instanceof Faiss1040ScalarQuantizedKnnVectorsReader);
        assertSame(expectedValues, mergeInstance.getFloatVectorValues("f"));
        mergeInstance.checkIntegrity();
        mergeInstance.finishMerge();
        mergeInstance.close();

        verify(mergeFvr).checkIntegrity();
        verify(mergeFvr).finishMerge();
        verify(mergeFvr, never()).close();
        verify(fvr, never()).close();
    }

    @SneakyThrows
    public void testGetMergeInstance_whenFlatReaderReturnsSelf_thenBorrowsOnlyFlatReader() {
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        when(fvr.getMergeInstance()).thenReturn(fvr);

        final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(new FieldInfos(new FieldInfo[0]), Collections.emptySet(), fvr);
        final KnnVectorsReader merge = reader.getMergeInstance();
        assertNotSame(reader, merge);
        assertSame(fvr, ((Faiss1040ScalarQuantizedKnnVectorsReader) merge).getFlatVectorsReader());
        merge.finishMerge();
        verify(fvr).finishMerge();
        verify(fvr, never()).close();
        reader.close();
        verify(fvr).close();
    }

    @SneakyThrows
    public void testVectorSearcherHolder_initiallyNotSet() {
        final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(
            new FieldInfos(new FieldInfo[0]),
            Collections.emptySet(),
            mock(FlatVectorsReader.class)
        );
        final Field f = AbstractNativeEnginesKnnVectorsReader.class.getDeclaredField("vectorSearcherHolder");
        f.setAccessible(true);
        assertFalse(((AbstractNativeEnginesKnnVectorsReader.VectorSearcherHolder) f.get(reader)).isSet());
    }

    @SneakyThrows
    public void testWarmUp_whenGraphSkippedAndFilesGone_thenWarmsOpenVeqAndVecWithoutError() {
        // No native engine (.faiss) file (the approximate threshold skipped the graph). Search is served by
        // exact search over the quantized .veq codes, so warmUp should warm both the .veq codes (via the
        // quantized delegate) and the .vec fp32 floats (via the fp32 delegate), and NOT attempt to load a
        // memory-optimized searcher, so no error/warn is logged.
        final FieldInfo fi = createFieldInfo("field1", KNNEngine.FAISS, 0);

        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        final var quantized = mock(Lucene104ScalarQuantizedVectorsReader.class);
        final FlatVectorsReader raw = mock(FlatVectorsReader.class);
        final FloatVectorValues mockFloatDelegate = mock(FloatVectorValues.class);
        final var mockQuantizedDelegate = mock(QuantizedByteVectorValues.class);
        when(mockQuantizedDelegate.size()).thenReturn(3);
        when(quantized.getQuantizedVectorValues("field1")).thenReturn(mockQuantizedDelegate);
        when(raw.getFloatVectorValues("field1")).thenReturn(mockFloatDelegate);
        final KNN1040ScalarQuantizedVectorsFormat format = mock(KNN1040ScalarQuantizedVectorsFormat.class);
        when(format.warmUp(any(), anyString())).thenThrow(new NoSuchFileException("segment removed"));

        final List<LogEvent> logEvents = new ArrayList<>();
        final Logger logger = (Logger) LogManager.getLogger(Faiss1040ScalarQuantizedKnnVectorsReader.class);
        final Logger baseLogger = (Logger) LogManager.getLogger(AbstractNativeEnginesKnnVectorsReader.class);
        final AbstractAppender appender = new AbstractAppender("test-appender", null, null, true, null) {
            @Override
            public void append(LogEvent event) {
                logEvents.add(event.toImmutable());
            }
        };
        appender.start();
        logger.addAppender(appender);
        baseLogger.addAppender(appender);
        final Level originalLevel = logger.getLevel();
        final Level baseOriginalLevel = baseLogger.getLevel();
        logger.setLevel(Level.INFO);
        baseLogger.setLevel(Level.INFO);

        try (
            MockedStatic<org.opensearch.knn.index.util.WarmupUtil> mockedWarmup = mockStatic(org.opensearch.knn.index.util.WarmupUtil.class)
        ) {
            final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(
                new FieldInfos(new FieldInfo[] { fi }),
                Collections.emptySet(),
                fvr,
                format,
                new KNN1040ScalarQuantizedVectorsFormat.Readers(quantized, raw)
            );

            reader.warmUp("field1");
            verify(raw, never()).getFloatVectorValues("field1", DataAccessHint.SEQUENTIAL);

            // Both the .veq codes (via the quantized delegate) and the .vec fp32 floats (via the fp32 delegate)
            // must be warmed.
            mockedWarmup.verify(() -> org.opensearch.knn.index.util.WarmupUtil.readAll(mockQuantizedDelegate));
            mockedWarmup.verify(() -> org.opensearch.knn.index.util.WarmupUtil.readAll(mockFloatDelegate));
            // No misleading error/warn should be logged for a legitimately graph-less segment.
            final boolean sawErrorOrWarn = logEvents.stream().anyMatch(e -> e.getLevel() == Level.ERROR || e.getLevel() == Level.WARN);
            assertFalse("Graph-less warmup must not log error/warn: " + logEvents, sawErrorOrWarn);
        } finally {
            logger.removeAppender(appender);
            baseLogger.removeAppender(appender);
            logger.setLevel(originalLevel);
            baseLogger.setLevel(baseOriginalLevel);
            appender.stop();
        }
    }

    @SneakyThrows
    public void testWarmUp_whenFilesGoneAndQuantizedValuesMissing_thenReturnsEarly() {
        final FieldInfo fi = createFieldInfo("field1", KNNEngine.FAISS, 0);
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        final var quantized = mock(Lucene104ScalarQuantizedVectorsReader.class);
        final KNN1040ScalarQuantizedVectorsFormat format = mock(KNN1040ScalarQuantizedVectorsFormat.class);
        when(format.warmUp(any(), anyString())).thenThrow(new NoSuchFileException("segment removed"));

        final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(
            new FieldInfos(new FieldInfo[] { fi }),
            Collections.emptySet(),
            fvr,
            format,
            new KNN1040ScalarQuantizedVectorsFormat.Readers(quantized, fvr)
        );

        // Should not throw — returns early
        reader.warmUp("field1");
        verify(quantized).getQuantizedVectorValues("field1");
        verify(fvr, never()).getFloatVectorValues("field1");
    }

    @SneakyThrows
    public void testWarmUp_whenVectorValuesIsEmpty_thenReturnsEarly() {
        final FieldInfo fi = createFieldInfo("field1", KNNEngine.FAISS, 0);
        final FlatVectorsReader fvr = mock(FlatVectorsReader.class);
        final KNN1040ScalarQuantizedVectorsFormat format = mock(KNN1040ScalarQuantizedVectorsFormat.class);
        when(format.warmUp(any(), anyString())).thenReturn(false);

        final List<LogEvent> logEvents = new ArrayList<>();
        final Logger logger = (Logger) LogManager.getLogger(Faiss1040ScalarQuantizedKnnVectorsReader.class);
        final AbstractAppender appender = new AbstractAppender("test-appender", null, null, true, null) {
            @Override
            public void append(LogEvent event) {
                logEvents.add(event.toImmutable());
            }
        };
        appender.start();
        logger.addAppender(appender);
        final Level originalLevel = logger.getLevel();
        logger.setLevel(Level.INFO);

        try {
            final Faiss1040ScalarQuantizedKnnVectorsReader reader = createReader(
                new FieldInfos(new FieldInfo[] { fi }),
                Collections.emptySet(),
                fvr,
                format
            );

            // Should not throw — returns early with info log
            reader.warmUp("field1");

            boolean foundInfoLog = logEvents.stream()
                .anyMatch(
                    e -> e.getLevel() == Level.INFO && e.getMessage().getFormattedMessage().contains("No vectors present in the segment")
                );
            assertTrue("Expected INFO log about no vectors present", foundInfoLog);

            verify(fvr, never()).getFloatVectorValues(anyString());
        } finally {
            logger.removeAppender(appender);
            logger.setLevel(originalLevel);
            appender.stop();
        }
    }

    // --- helpers ---

    private static FieldInfo createFieldInfo(String name, KNNEngine engine, int fieldNo) {
        KNNCodecTestUtil.FieldInfoBuilder b = KNNCodecTestUtil.FieldInfoBuilder.builder(name).fieldNumber(fieldNo);
        if (engine != null) {
            b.addAttribute(KNNVectorFieldMapper.KNN_FIELD, "true").addAttribute(KNNConstants.KNN_ENGINE, engine.getName());
        }
        return b.build();
    }

    private static Faiss1040ScalarQuantizedKnnVectorsReader createReader(FieldInfos fieldInfos, Set<String> files, FlatVectorsReader fvr) {
        return createReader(fieldInfos, files, fvr, mock(KNN1040ScalarQuantizedVectorsFormat.class));
    }

    private static Faiss1040ScalarQuantizedKnnVectorsReader createReader(
        FieldInfos fieldInfos,
        Set<String> files,
        FlatVectorsReader fvr,
        KNN1040ScalarQuantizedVectorsFormat format
    ) {
        return createReader(
            fieldInfos,
            files,
            fvr,
            format,
            new KNN1040ScalarQuantizedVectorsFormat.Readers(mock(Lucene104ScalarQuantizedVectorsReader.class), fvr)
        );
    }

    @SneakyThrows
    private static Faiss1040ScalarQuantizedKnnVectorsReader createReader(
        FieldInfos fieldInfos,
        Set<String> files,
        FlatVectorsReader fvr,
        KNN1040ScalarQuantizedVectorsFormat format,
        KNN1040ScalarQuantizedVectorsFormat.Readers searchReaders
    ) {
        Directory dir = mock(Directory.class);
        when(dir.openInput(any(), any())).thenReturn(mock(IndexInput.class));
        SegmentInfo si = mock(SegmentInfo.class);
        when(si.files()).thenReturn(files);
        when(si.getId()).thenReturn((si.hashCode() + "").getBytes(StandardCharsets.UTF_8));
        return new Faiss1040ScalarQuantizedKnnVectorsReader(
            new SegmentReadState(dir, si, fieldInfos, IOContext.DEFAULT),
            fvr,
            format,
            searchReaders
        );
    }
}
