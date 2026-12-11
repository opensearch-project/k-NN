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

package org.opensearch.knn.index.codec.KNN990Codec;

import lombok.SneakyThrows;
import lombok.extern.log4j.Log4j2;
import org.apache.lucene.codecs.Codec;
import org.apache.lucene.codecs.CodecUtil;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.FieldType;
import org.apache.lucene.document.KnnByteVectorField;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.CodecReader;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FieldInfos;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexOptions;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.NoMergePolicy;
import org.apache.lucene.index.SegmentInfo;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.index.SegmentReader;
import org.apache.lucene.index.SegmentWriteState;
import org.apache.lucene.index.SerialMergeScheduler;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.Sort;
import org.apache.lucene.store.DataAccessHint;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FilterDirectory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.tests.index.RandomIndexWriter;
import org.apache.lucene.tests.store.BaseDirectoryWrapper;
import org.apache.lucene.util.InfoStream;
import org.apache.lucene.util.Version;
import org.junit.After;
import org.junit.Assert;
import org.mockito.MockedStatic;
import org.mockito.Mockito;
import org.mockito.stubbing.Answer;
import org.opensearch.common.lucene.Lucene;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.common.KNNConstants;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.codec.nativeindex.NativeIndexBuildStrategyFactory;
import org.opensearch.knn.index.codec.util.UnitTestCodec;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.engine.qframe.QuantizationConfig;
import org.opensearch.knn.index.engine.qframe.QuantizationConfigParser;
import org.opensearch.knn.index.mapper.KNNVectorFieldMapper;
import org.opensearch.knn.quantization.enums.ScalarQuantizationType;

import java.io.IOException;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Collectors;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyString;

@Log4j2
public class NativeEngines990KnnVectorsFormatTests extends KNNTestCase {
    private static final Codec TESTING_CODEC = new UnitTestCodec(() -> new NativeEngines990KnnVectorsFormat(0));
    private static final String FLAT_VECTOR_FILE_EXT = ".vec";
    private static final String FAISS_ENGINE_FILE_EXT = ".faiss";
    private static final String FLOAT_VECTOR_FIELD = "float_field";
    private static final String FLOAT_VECTOR_FIELD_BINARY = "float_binary_field";
    private static final String BYTE_VECTOR_FIELD = "byte_field";
    private Directory dir;
    private RandomIndexWriter indexWriter;

    @After
    public void tearDown() throws Exception {
        if (dir != null) {
            dir.close();
        }
        super.tearDown();
    }

    @SneakyThrows
    public void testReaderAndWriter_whenValidInput_thenSuccess() {
        final String segmentName = "test-segment-name";

        final SegmentInfo mockedSegmentInfo = new SegmentInfo(
            Mockito.mock(Directory.class),
            Mockito.mock(Version.class),
            Mockito.mock(Version.class),
            segmentName,
            0,
            false,
            false,
            Mockito.mock(Codec.class),
            Mockito.mock(Map.class),
            new byte[16],
            Mockito.mock(Map.class),
            Mockito.mock(Sort.class)
        );

        final String segmentSuffix = "test-segment-suffix";

        Directory directory = Mockito.mock(Directory.class);
        IndexInput input = Mockito.mock(IndexInput.class);
        Mockito.when(directory.openInput(any(), any())).thenReturn(input);

        String fieldName = "test-field";
        FieldInfos fieldInfos = Mockito.mock(FieldInfos.class);
        FieldInfo fieldInfo = Mockito.mock(FieldInfo.class);
        Mockito.when(fieldInfo.getName()).thenReturn(fieldName);
        Mockito.when(fieldInfos.fieldInfo(anyInt())).thenReturn(fieldInfo);
        Mockito.when(fieldInfos.iterator()).thenReturn(new Iterator<FieldInfo>() {
            @Override
            public boolean hasNext() {
                return false;
            }

            @Override
            public FieldInfo next() {
                return null;
            }
        });

        final SegmentReadState mockedSegmentReadState = new SegmentReadState(
            directory,
            mockedSegmentInfo,
            fieldInfos,
            IOContext.DEFAULT,
            segmentSuffix
        );

        final SegmentWriteState mockedSegmentWriteState = new SegmentWriteState(
            Mockito.mock(InfoStream.class),
            Mockito.mock(Directory.class),
            mockedSegmentInfo,
            Mockito.mock(FieldInfos.class),
            null,
            Mockito.mock(IOContext.class)
        );

        final NativeEngines990KnnVectorsFormat nativeEngines990KnnVectorsFormat = new NativeEngines990KnnVectorsFormat();
        try (MockedStatic<CodecUtil> mockedStaticCodecUtil = Mockito.mockStatic(CodecUtil.class)) {
            mockedStaticCodecUtil.when(
                () -> CodecUtil.writeIndexHeader(any(IndexOutput.class), anyString(), anyInt(), any(byte[].class), anyString())
            ).thenAnswer((Answer<Void>) invocation -> null);
            mockedStaticCodecUtil.when(() -> CodecUtil.retrieveChecksum(any(IndexInput.class)))
                .thenAnswer((Answer<Void>) invocation -> null);
            Assert.assertTrue(
                nativeEngines990KnnVectorsFormat.fieldsReader(mockedSegmentReadState) instanceof NativeEngines990KnnVectorsReader
            );

            Assert.assertTrue(
                nativeEngines990KnnVectorsFormat.fieldsWriter(mockedSegmentWriteState) instanceof NativeEngines990KnnVectorsWriter
            );
        }
    }

    @SneakyThrows
    public void testNativeEngineVectorFormat_whenMultipleVectorFieldIndexed_thenSuccess() {
        setup();
        float[] floatVector = { 1.0f, 3.0f, 4.0f };
        byte[] byteVector = { 6, 14 };

        FieldType fieldTypeForFloat = createVectorField(3, VectorEncoding.FLOAT32, VectorDataType.FLOAT);
        fieldTypeForFloat.putAttribute(KNNConstants.PARAMETERS, "{ \"index_description\":\"HNSW16,Flat\", \"spaceType\": \"l2\"}");
        fieldTypeForFloat.freeze();
        addFieldToIndex(new KnnFloatVectorField(FLOAT_VECTOR_FIELD, floatVector, fieldTypeForFloat), indexWriter);
        FieldType fieldTypeForByte = createVectorField(2, VectorEncoding.BYTE, VectorDataType.BINARY);
        fieldTypeForByte.putAttribute(KNNConstants.PARAMETERS, "{ \"index_description\":\"HNSW16,Flat\", \"spaceType\": \"l2\"}");
        fieldTypeForByte.freeze();
        addFieldToIndex(new KnnByteVectorField(BYTE_VECTOR_FIELD, byteVector, fieldTypeForByte), indexWriter);

        float[] floatVectorForBinaryQuantization_1 = { 1.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f };
        float[] floatVectorForBinaryQuantization_2 = { 1.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f };
        FieldType fieldTypeForBinaryQuantization = createVectorField(8, VectorEncoding.FLOAT32, VectorDataType.FLOAT);
        fieldTypeForBinaryQuantization.putAttribute(KNNConstants.PARAMETERS, "{ \"index_description\":\"BHNSW32\", \"spaceType\": \"l2\"}");
        QuantizationConfig quantizationConfig = QuantizationConfig.builder().quantizationType(ScalarQuantizationType.ONE_BIT).build();
        fieldTypeForBinaryQuantization.putAttribute(KNNConstants.QFRAMEWORK_CONFIG, QuantizationConfigParser.toCsv(quantizationConfig));
        fieldTypeForBinaryQuantization.freeze();

        addFieldToIndex(
            new KnnFloatVectorField(FLOAT_VECTOR_FIELD_BINARY, floatVectorForBinaryQuantization_1, fieldTypeForBinaryQuantization),
            indexWriter
        );
        addFieldToIndex(
            new KnnFloatVectorField(FLOAT_VECTOR_FIELD_BINARY, floatVectorForBinaryQuantization_2, fieldTypeForBinaryQuantization),
            indexWriter
        );

        final IndexReader indexReader = indexWriter.getReader();
        // ensuring segments are created
        indexWriter.flush();
        indexWriter.commit();
        indexWriter.close();

        // Validate to see if correct values are returned, assumption here is only 1 segment is getting created
        IndexSearcher searcher = new IndexSearcher(indexReader);
        final LeafReader leafReader = searcher.getLeafContexts().get(0).reader();
        SegmentReader segmentReader = Lucene.segmentReader(leafReader);
        final List<String> hnswfiles = getFilesFromSegment(dir, FAISS_ENGINE_FILE_EXT);
        assertEquals(3, hnswfiles.size());
        assertEquals(hnswfiles.stream().filter(x -> x.contains(FLOAT_VECTOR_FIELD)).count(), 1);
        assertEquals(hnswfiles.stream().filter(x -> x.contains(BYTE_VECTOR_FIELD)).count(), 1);
        assertEquals(hnswfiles.stream().filter(x -> x.contains(FLOAT_VECTOR_FIELD_BINARY)).count(), 1);

        // Even setting IWC to not use compound file it still uses compound file, hence ensuring we don't check .vec
        // file in case segment uses compound format. use this seed once we fix this to validate everything is
        // working or not. -Dtests.seed=CAAE1B8D573EEB7E
        if (segmentReader.getSegmentInfo().info.getUseCompoundFile() == false) {
            final List<String> vecfiles = getFilesFromSegment(dir, FLAT_VECTOR_FILE_EXT);
            // 2 .vec files will be created as we are using per field vectors format.
            assertEquals(3, vecfiles.size());
        }

        final FloatVectorValues floatVectorValues = leafReader.getFloatVectorValues(FLOAT_VECTOR_FIELD);
        floatVectorValues.iterator().nextDoc();
        assertArrayEquals(floatVector, floatVectorValues.vectorValue(floatVectorValues.iterator().index()), 0.0f);
        assertEquals(1, floatVectorValues.size());
        assertEquals(3, floatVectorValues.dimension());

        final ByteVectorValues byteVectorValues = leafReader.getByteVectorValues(BYTE_VECTOR_FIELD);
        byteVectorValues.iterator().nextDoc();
        assertArrayEquals(byteVector, byteVectorValues.vectorValue(byteVectorValues.iterator().index()));
        assertEquals(1, byteVectorValues.size());
        assertEquals(2, byteVectorValues.dimension());

        final FloatVectorValues floatVectorValuesForBinaryQuantization = leafReader.getFloatVectorValues(FLOAT_VECTOR_FIELD_BINARY);
        floatVectorValuesForBinaryQuantization.iterator().nextDoc();
        assertArrayEquals(
            floatVectorForBinaryQuantization_1,
            floatVectorValuesForBinaryQuantization.vectorValue(floatVectorValuesForBinaryQuantization.iterator().index()),
            0.0f
        );
        assertEquals(2, floatVectorValuesForBinaryQuantization.size());
        assertEquals(8, floatVectorValuesForBinaryQuantization.dimension());

        // do it at the end so that all search is completed
        indexReader.close();
    }

    @SneakyThrows
    public void testNativeEngineVectorFormat_whenBinaryQuantizationApplied_thenSuccess() {
        setup();
        float[] floatVectorForBinaryQuantization = { 1.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f };
        FieldType fieldTypeForBinaryQuantization = createVectorField(8, VectorEncoding.FLOAT32, VectorDataType.FLOAT);
        fieldTypeForBinaryQuantization.putAttribute(KNNConstants.PARAMETERS, "{ \"index_description\":\"BHNSW32\", \"spaceType\": \"l2\"}");
        QuantizationConfig quantizationConfig = QuantizationConfig.builder().quantizationType(ScalarQuantizationType.ONE_BIT).build();
        fieldTypeForBinaryQuantization.putAttribute(KNNConstants.QFRAMEWORK_CONFIG, QuantizationConfigParser.toCsv(quantizationConfig));

        addFieldToIndex(
            new KnnFloatVectorField(FLOAT_VECTOR_FIELD_BINARY, floatVectorForBinaryQuantization, fieldTypeForBinaryQuantization),
            indexWriter
        );

        final IndexReader indexReader = indexWriter.getReader();
        // ensuring segments are created
        indexWriter.flush();
        indexWriter.commit();
        indexWriter.close();

        IndexSearcher searcher = new IndexSearcher(indexReader);
        final LeafReader leafReader = searcher.getLeafContexts().get(0).reader();
        SegmentReader segmentReader = Lucene.segmentReader(leafReader);
        if (segmentReader.getSegmentInfo().info.getUseCompoundFile() == false) {
            final List<String> vecfiles = getFilesFromSegment(dir, FLAT_VECTOR_FILE_EXT);
            // 2 .vec files will be created as we are using per field vectors format.
            assertEquals(1, vecfiles.size());
        }

        final FloatVectorValues floatVectorValues = leafReader.getFloatVectorValues(FLOAT_VECTOR_FIELD_BINARY);
        KnnVectorValues.DocIndexIterator docIndexIterator = floatVectorValues.iterator();
        docIndexIterator.nextDoc();
        assertArrayEquals(floatVectorForBinaryQuantization, floatVectorValues.vectorValue(docIndexIterator.index()), 0.0f);
        assertEquals(1, floatVectorValues.size());
        assertEquals(8, floatVectorValues.dimension());
        indexReader.close();
    }

    public void testFormatName_withValidInput_thenSuccess() {
        final String validFormatName = "NativeEngines990KnnVectorsFormat";
        Assert.assertEquals(validFormatName, new NativeEngines990KnnVectorsFormat().getName());
        Assert.assertEquals(validFormatName, new NativeEngines990KnnVectorsFormat().getName());
    }

    public void testGetMaxDimensions_whenCalled_thenUseFaissEngine() {
        try (MockedStatic<KNNEngine> mockedKNNEngine = Mockito.mockStatic(KNNEngine.class)) {
            mockedKNNEngine.when(() -> KNNEngine.getMaxDimensionByEngine(KNNEngine.FAISS)).thenReturn(16000);

            NativeEngines990KnnVectorsFormat format = new NativeEngines990KnnVectorsFormat();
            int result = format.getMaxDimensions("test-field");

            assertEquals(16000, result);
            mockedKNNEngine.verify(() -> KNNEngine.getMaxDimensionByEngine(KNNEngine.FAISS));
        }
    }

    public void testApproximateThreshold_whenMultipleInstances_thenIndependent() {
        NativeEngines990KnnVectorsFormat format1 = new NativeEngines990KnnVectorsFormat(100);
        NativeEngines990KnnVectorsFormat format2 = new NativeEngines990KnnVectorsFormat(200);
        NativeEngines990KnnVectorsFormat format3 = new NativeEngines990KnnVectorsFormat(300);

        assertTrue(format1.toString().contains("approximateThreshold=100"));
        assertTrue(format2.toString().contains("approximateThreshold=200"));
        assertTrue(format3.toString().contains("approximateThreshold=300"));
    }

    public void testFlatVectorsFormat_whenUseHalfFloatVectorFormatTrue_thenUsesFp16Delegate() {
        NativeEngines990KnnVectorsFormat format = new NativeEngines990HalfFloatKnnVectorsFormat(100, new NativeIndexBuildStrategyFactory());
        assertTrue(format.toString().contains("KNN1040HalfFloatFlatVectorsFormat"));
    }

    public void testFlatVectorsFormat_whenUseHalfFloatVectorFormatFalse_thenUsesFp32Delegate() {
        NativeEngines990KnnVectorsFormat format = new NativeEngines990KnnVectorsFormat(100, new NativeIndexBuildStrategyFactory());
        assertFalse(format.toString().contains("KNN1040HalfFloatFlatVectorsFormat"));
    }

    public void testFlatVectorsFormat_whenLegacyConstructors_thenDefaultToFp32Delegate() {
        assertFalse(new NativeEngines990KnnVectorsFormat().toString().contains("KNN1040HalfFloatFlatVectorsFormat"));
        assertFalse(new NativeEngines990KnnVectorsFormat(100).toString().contains("KNN1040HalfFloatFlatVectorsFormat"));
        assertFalse(
            new NativeEngines990KnnVectorsFormat(100, new NativeIndexBuildStrategyFactory()).toString()
                .contains("KNN1040HalfFloatFlatVectorsFormat")
        );
    }

    @SneakyThrows
    public void testFieldsReader_thenVectorsAdvisedRandomForSearchAndSequentialForMerge() {
        assertReadAdviceForSearchAndMerge(new NativeEngines990KnnVectorsFormat(Integer.MAX_VALUE), VectorDataType.FLOAT);
    }

    @SneakyThrows
    public void testFieldsReader_whenHalfFloat_thenVectorsAdvisedRandomForSearchAndSequentialForMerge() {
        assertReadAdviceForSearchAndMerge(
            new NativeEngines990HalfFloatKnnVectorsFormat(Integer.MAX_VALUE, new NativeIndexBuildStrategyFactory()),
            VectorDataType.HALF_FLOAT
        );
    }

    private void assertReadAdviceForSearchAndMerge(final NativeEngines990KnnVectorsFormat format, final VectorDataType vectorDataType)
        throws Exception {
        try (MMapDirectory mmapDir = new MMapDirectory(createTempDir())) {
            mmapDir.setReadAdvice(MMapDirectory.ADVISE_BY_CONTEXT);
            final int dim = 128;
            final int numDocs = 128; // >= 32 KiB (fp16) / 64 KiB (fp32), exceeds both 4 KiB and 16 KiB OS page sizes
            try (
                IndexWriter writer = new IndexWriter(
                    mmapDir,
                    newIndexWriterConfig().setCodec(new UnitTestCodec(() -> format))
                        .setUseCompoundFile(false)
                        .setMergePolicy(NoMergePolicy.INSTANCE)
                )
            ) {
                final FieldType fieldType = createVectorField(dim, VectorEncoding.FLOAT32, vectorDataType);
                fieldType.freeze();
                for (int i = 0; i < numDocs; i++) {
                    final float[] vec = new float[dim];
                    Arrays.fill(vec, i + 0.5f);
                    final Document doc = new Document();
                    doc.add(new KnnFloatVectorField(FLOAT_VECTOR_FIELD, vec, fieldType));
                    writer.addDocument(doc);
                }
                writer.commit();
            }

            final Set<String> randomOpens = ConcurrentHashMap.newKeySet();
            final Set<String> sequentialMergeOpens = ConcurrentHashMap.newKeySet();
            final Directory trackingDir = new FilterDirectory(mmapDir) {
                @Override
                public IndexInput openInput(final String name, final IOContext context) throws IOException {
                    if (context.context() == IOContext.Context.MERGE && context.hints().contains(DataAccessHint.SEQUENTIAL)) {
                        sequentialMergeOpens.add(name);
                    } else if (context.hints().contains(DataAccessHint.RANDOM)) {
                        randomOpens.add(name);
                    }
                    return super.openInput(name, context);
                }
            };

            try (DirectoryReader reader = DirectoryReader.open(trackingDir)) {
                assertTrue(randomOpens.toString(), randomOpens.stream().anyMatch(name -> name.endsWith(FLAT_VECTOR_FILE_EXT)));
                assertTrue("Search open should not open sequential merge inputs", sequentialMergeOpens.isEmpty());

                final CodecReader leaf = (CodecReader) reader.leaves().get(0).reader();
                final KnnVectorsReader searchReader = leaf.getVectorReader();
                final KnnVectorsReader mergeReader = searchReader.getMergeInstance();
                if (MMapDirectory.supportsMadvise()) {
                    assertTrue(
                        "Merge instance must reopen .vec with MERGE+SEQUENTIAL: " + sequentialMergeOpens,
                        sequentialMergeOpens.stream().anyMatch(name -> name.endsWith(FLAT_VECTOR_FILE_EXT))
                    );
                }
                mergeReader.checkIntegrity();
                assertEquals(numDocs, mergeReader.getFloatVectorValues(FLOAT_VECTOR_FIELD).size());
                mergeReader.finishMerge();
                assertEquals(numDocs, searchReader.getFloatVectorValues(FLOAT_VECTOR_FIELD).size());
            }
        }
    }

    private List<String> getFilesFromSegment(Directory dir, String fileFormat) throws IOException {
        return Arrays.stream(dir.listAll()).filter(x -> x.contains(fileFormat)).collect(Collectors.toList());
    }

    /**
     * This should have been annotated with @Before, but somehow when I annotate with @Before apart from running
     * before tests, it is also running independently and failing. Need to figure this out.
     * @throws IOException
     */
    private void setup() throws IOException {
        dir = newFSDirectory(createTempDir());
        // on the mock directory Lucene goes ahead and does a search on different fields. We want to avoid that as of
        // now. Given we have not implemented search for the native engine format using codec, the dir.close fails
        // with exception. Hence, marking this as false.
        ((BaseDirectoryWrapper) dir).setCheckIndexOnClose(false);
        indexWriter = createIndexWriter(dir);
    }

    private RandomIndexWriter createIndexWriter(final Directory dir) throws IOException {
        final IndexWriterConfig iwc = newIndexWriterConfig();
        iwc.setMergeScheduler(new SerialMergeScheduler());
        iwc.setCodec(TESTING_CODEC);
        iwc.setUseCompoundFile(false);
        // Set merge policy to no merges so that we create a predictable number of segments.
        iwc.setMergePolicy(NoMergePolicy.INSTANCE);
        // newIndexWriterConfig() randomizes maxBufferedDocs (as low as 2) and the RAM buffer, which can flush the documents
        // into more than one segment. The tests expect a single segment, so only flush when the tests do.
        iwc.setMaxBufferedDocs(IndexWriterConfig.DISABLE_AUTO_FLUSH);
        iwc.setRAMBufferSizeMB(IndexWriterConfig.DEFAULT_RAM_BUFFER_SIZE_MB);
        return new RandomIndexWriter(random(), dir, iwc);
    }

    private void addFieldToIndex(final Field vectorField, final RandomIndexWriter indexWriter) throws IOException {
        final Document doc1 = new Document();
        doc1.add(vectorField);
        indexWriter.addDocument(doc1);
    }

    private FieldType createVectorField(int dimension, VectorEncoding vectorEncoding, VectorDataType vectorDataType) {
        FieldType nativeVectorField = new FieldType();
        // TODO: Replace this with the default field which will be created in mapper for Native Engines with KNNVectorsFormat
        nativeVectorField.setTokenized(false);
        nativeVectorField.setIndexOptions(IndexOptions.NONE);
        nativeVectorField.putAttribute(KNNVectorFieldMapper.KNN_FIELD, "true");
        nativeVectorField.putAttribute(KNNConstants.KNN_METHOD, KNNConstants.METHOD_HNSW);
        nativeVectorField.putAttribute(KNNConstants.KNN_ENGINE, KNNEngine.FAISS.getName());
        nativeVectorField.putAttribute(KNNConstants.SPACE_TYPE, SpaceType.L2.getValue());
        nativeVectorField.putAttribute(KNNConstants.HNSW_ALGO_M, "32");
        nativeVectorField.putAttribute(KNNConstants.HNSW_ALGO_EF_CONSTRUCTION, "512");
        nativeVectorField.putAttribute(KNNConstants.VECTOR_DATA_TYPE_FIELD, vectorDataType.getValue());
        nativeVectorField.setVectorAttributes(
            dimension,
            vectorEncoding,
            SpaceType.L2.getKnnVectorSimilarityFunction().getVectorSimilarityFunction()
        );
        return nativeVectorField;
    }
}
