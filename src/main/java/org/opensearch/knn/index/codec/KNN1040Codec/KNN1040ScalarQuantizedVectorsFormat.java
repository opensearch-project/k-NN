/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import java.util.Locale;

import org.apache.lucene.codecs.hnsw.FlatVectorsFormat;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorsWriter;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorsFormat;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues.ScalarEncoding;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorsReader;
import org.apache.lucene.codecs.lucene104.Lucene104ScalarQuantizedVectorsWriter;
import org.apache.lucene.codecs.lucene99.Lucene99FlatVectorsFormat;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.index.SegmentWriteState;
import org.apache.lucene.util.quantization.QuantizedByteVectorValues;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.util.WarmupUtil;
import org.opensearch.knn.memoryoptsearch.faiss.FlatVectorsScorerProvider;

import java.io.IOException;

/**
 * A {@link Lucene104ScalarQuantizedVectorsFormat} that uses a {@link KNN1040ScalarQuantizedVectorScorer}
 * to take advantage of SIMD-accelerated scoring during search.
 */
public class KNN1040ScalarQuantizedVectorsFormat extends Lucene104ScalarQuantizedVectorsFormat {

    private static final String FORMAT_NAME = "KNN1040ScalarQuantizedVectorsFormat";

    private static final KNN1040ScalarQuantizedVectorScorer KNN_1040_SCALAR_QUANTIZED_VECTOR_SCORER = FlatVectorsScorerProvider
        .getKNN1040ScalarQuantizedVectorScorer(FlatVectorsScorerProvider.getLucene99FlatVectorsScorer());

    // Must use the default Lucene scorer here, not KNN_1040_SCALAR_QUANTIZED_VECTOR_SCORER.
    // KNN1040ScalarQuantizedVectorScorer.getRandomVectorScorer(float[]) always assumes quantized
    // vectors and will fail (NPE/exception) when called with raw OffHeapFloatVectorValues.
    private static final Lucene99FlatVectorsFormat RAW_VECTOR_FORMAT_FLOAT = new Lucene99FlatVectorsFormat(
        FlatVectorsScorerProvider.getLucene99FlatVectorsScorer()
    );

    private static final KNN1040HalfFloatFlatVectorsFormat RAW_VECTOR_FORMAT_HALF_FLOAT = new KNN1040HalfFloatFlatVectorsFormat();

    private final ScalarEncoding encoding;
    private final FlatVectorsFormat rawVectorFormat;

    public KNN1040ScalarQuantizedVectorsFormat() {
        this(ScalarEncoding.SINGLE_BIT_QUERY_NIBBLE);
    }

    public KNN1040ScalarQuantizedVectorsFormat(final ScalarEncoding encoding) {
        this(encoding, VectorDataType.FLOAT);
    }

    KNN1040ScalarQuantizedVectorsFormat(final ScalarEncoding encoding, final VectorDataType rawVectorDataType) {
        super(encoding);
        this.encoding = encoding;
        this.rawVectorFormat = VectorDataType.HALF_FLOAT == rawVectorDataType ? RAW_VECTOR_FORMAT_HALF_FLOAT : RAW_VECTOR_FORMAT_FLOAT;
    }

    @Override
    public FlatVectorsWriter fieldsWriter(SegmentWriteState state) throws IOException {
        return new Lucene104ScalarQuantizedVectorsWriter(
            state,
            encoding,
            rawVectorFormat.fieldsWriter(state),
            KNN_1040_SCALAR_QUANTIZED_VECTOR_SCORER
        );
    }

    @Override
    public String toString() {
        return String.format(
            Locale.ROOT,
            "%s(encoding=%s, scorer=%s, rawVectorFormat=%s)",
            getClass().getSimpleName(),
            encoding,
            KNN_1040_SCALAR_QUANTIZED_VECTOR_SCORER,
            rawVectorFormat
        );
    }

    @Override
    public FlatVectorsReader fieldsReader(SegmentReadState state) throws IOException {
        return openReaders(state).quantized();
    }

    Readers openReaders(SegmentReadState state) throws IOException {
        final FlatVectorsReader raw = rawVectorFormat.fieldsReader(state);
        final var quantized = new Lucene104ScalarQuantizedVectorsReader(state, raw, KNN_1040_SCALAR_QUANTIZED_VECTOR_SCORER);
        return new Readers(quantized, raw);
    }

    boolean warmUp(SegmentReadState state, String field) throws IOException {
        final Readers readers = openReaders(state);
        final var quantized = readers.quantized();
        try (quantized) {
            return readers.warmUp(field);
        }
    }

    /** The quantized reader owns the raw reader, including on construction failure. */
    record Readers(Lucene104ScalarQuantizedVectorsReader quantized, FlatVectorsReader raw) {
        /** Read each field slice once, keeping the raw slice visible so warmup can skip Direct I/O. */
        boolean warmUp(String field) throws IOException {
            final QuantizedByteVectorValues codes = quantized.getQuantizedVectorValues(field);
            if (codes == null || codes.size() == 0) {
                return false;
            }
            WarmupUtil.readAll(codes);
            WarmupUtil.readAll(raw.getFloatVectorValues(field));
            return true;
        }
    }

    @Override
    public int getMaxDimensions(String fieldName) {
        return KNNEngine.getMaxDimensionByEngine(KNNEngine.LUCENE);
    }

    @Override
    public String getName() {
        return FORMAT_NAME;
    }
}
