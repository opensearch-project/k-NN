/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import lombok.SneakyThrows;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues.ScalarEncoding;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.codec.scorer.PrefetchableFlatVectorScorer.PrefetchableRandomVectorScorer;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.memoryoptsearch.MemorySegmentAddressExtractorUtil;

import java.io.IOException;
import java.nio.file.Path;

import static org.apache.lucene.util.quantization.QuantizedByteVectorValues.ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE;

public class KNN1040ScalarQuantizedVectorsFormatTests extends KNNTestCase {

    public void testToString_containsEncodingAndScorerInfo() {
        KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat(SINGLE_BIT_QUERY_NIBBLE);
        String str = format.toString();
        assertTrue("toString should contain class name", str.contains("KNN1040ScalarQuantizedVectorsFormat"));
        assertTrue("toString should contain encoding", str.contains(SINGLE_BIT_QUERY_NIBBLE.name()));
        assertTrue("toString should contain scorer", str.contains("ScalarQuantizedVectorScorer"));
    }

    public void testDefaultConstructor_usesSingleBitQueryNibble() {
        KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat();
        assertTrue(format.toString().contains(SINGLE_BIT_QUERY_NIBBLE.name()));
    }

    public void testGetMaxDimensions_returnsLuceneMax() {
        KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat();
        assertEquals(KNNEngine.getMaxDimensionByEngine(KNNEngine.LUCENE), format.getMaxDimensions("any_field"));
    }

    public void testGetName_returnsClassName() {
        KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat();
        assertEquals("KNN1040ScalarQuantizedVectorsFormat", format.getName());
    }

    @SneakyThrows
    public void testGetRandomVectorScorer_returnsPrefetchableScorer() {
        final KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat(SINGLE_BIT_QUERY_NIBBLE);

        try (MMapDirectory dir = new MMapDirectory(createTempDir())) {
            SegmentReadState readState = KNN1040ScalarQuantizedTestUtils.writeQuantizedVectors(dir, format, random());

            try (FlatVectorsReader reader = format.fieldsReader(readState)) {
                RandomVectorScorer scorer = reader.getRandomVectorScorer(
                    KNN1040ScalarQuantizedTestUtils.FIELD_NAME,
                    KNN1040ScalarQuantizedTestUtils.randomVector(KNN1040ScalarQuantizedTestUtils.DIMENSION, random())
                );

                assertNotNull("RandomVectorScorer should not be null", scorer);
                assertTrue(
                    "Scorer should be PrefetchableRandomVectorScorer (backed by KNN1040ScalarQuantizedVectorScorer), "
                        + "but was: "
                        + scorer.getClass().getSimpleName(),
                    scorer instanceof PrefetchableRandomVectorScorer
                );
                assertEquals("maxOrd should match number of vectors", KNN1040ScalarQuantizedTestUtils.NUM_VECTORS, scorer.maxOrd());
            }
        }
    }

    @SneakyThrows
    public void testGetRandomVectorScorer_whenQuantizedSliceSpansChunks_thenScoresMatchOneChunk() {
        // Reads one segment's .veq through the default mmap chunk, where the field's slice lies in one chunk, and through
        // 512-byte chunks, where it starts inside the first chunk and spans several. Native scores must be the same.
        final KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat(SINGLE_BIT_QUERY_NIBBLE);
        final Path path = createTempDir();

        try (MMapDirectory dir = new MMapDirectory(path); MMapDirectory chunkedDir = new MMapDirectory(path, 1 << 9)) {
            final SegmentReadState readState = KNN1040ScalarQuantizedTestUtils.writeQuantizedVectors(dir, format, random());
            final SegmentReadState chunkedState = new SegmentReadState(
                chunkedDir,
                readState.segmentInfo,
                readState.fieldInfos,
                IOContext.DEFAULT
            );

            try (
                FlatVectorsReader reader = format.fieldsReader(readState);
                FlatVectorsReader chunkedReader = format.fieldsReader(chunkedState)
            ) {
                final IndexInput chunkedSlice = quantizedValues(chunkedReader).getSlice();
                assertEquals("MultiSegmentImpl", chunkedSlice.getClass().getSimpleName());
                assertNotNull(MemorySegmentAddressExtractorUtil.tryExtractAddressAndSize(chunkedSlice, 0, chunkedSlice.length()));

                final float[] query = KNN1040ScalarQuantizedTestUtils.randomVector(KNN1040ScalarQuantizedTestUtils.DIMENSION, random());
                // The native scorer keeps one search context per thread, so score each reader before making the next scorer
                final float[] expected = scoreAll(reader, query);
                final float[] actual = scoreAll(chunkedReader, query);
                assertArrayEquals(expected, actual, 0f);
            }
        }
    }

    private static float[] scoreAll(final FlatVectorsReader reader, final float[] query) throws IOException {
        final RandomVectorScorer scorer = reader.getRandomVectorScorer(KNN1040ScalarQuantizedTestUtils.FIELD_NAME, query);
        final float[] scores = new float[KNN1040ScalarQuantizedTestUtils.NUM_VECTORS];
        for (int ord = 0; ord < scores.length; ord++) {
            scores[ord] = scorer.score(ord);
        }
        return scores;
    }

    private static QuantizedByteVectorValues quantizedValues(final FlatVectorsReader reader) throws IOException {
        final FloatVectorValues values = reader.getFloatVectorValues(KNN1040ScalarQuantizedTestUtils.FIELD_NAME);
        if (values instanceof ScalarQuantizedFloatVectorValues scalarQuantizedValues) {
            return scalarQuantizedValues.getQuantizedVectorValues();
        }
        return KNN1040ScalarQuantizedUtils.extractQuantizedByteVectorValues(values);
    }

    public void testConstructor_allEncodings() {
        for (ScalarEncoding encoding : ScalarEncoding.values()) {
            KNN1040ScalarQuantizedVectorsFormat format = new KNN1040ScalarQuantizedVectorsFormat(encoding);
            assertNotNull(format);
            assertTrue(format.toString().contains(encoding.name()));
        }
    }
}
