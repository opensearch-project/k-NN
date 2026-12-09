/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import com.google.common.annotations.VisibleForTesting;
import lombok.extern.log4j.Log4j2;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.search.AcceptDocs;
import org.apache.lucene.search.KnnCollector;
import org.opensearch.knn.index.codec.KNN990Codec.NativeEngines990KnnVectorsReader;
import org.opensearch.knn.index.codec.nativeindex.AbstractNativeEnginesKnnVectorsReader;
import org.opensearch.knn.index.codec.util.KNNCodecUtil;
import org.opensearch.knn.memoryoptsearch.VectorSearcher;

import java.io.IOException;

/**
 * Reader for Faiss 1040 scalar quantized vector fields. Extends {@link AbstractNativeEnginesKnnVectorsReader}
 * and always forces memory-optimized search regardless of the index-level setting.
 *
 * <p>Key differences from {@link NativeEngines990KnnVectorsReader}:
 * <ul>
 *   <li>Always forces memory-optimized search — not gated by index setting</li>
 *   <li>No quantization state cache (quantization is handled by Lucene, not k-NN's framework)</li>
 *   <li>No NativeMemoryCacheManager invalidation on close</li>
 *   <li>Byte vector search is not supported</li>
 * </ul>
 *
 * <p>{@link #getFloatVectorValues(String)} delegates to Lucene's
 * {@code Lucene104ScalarQuantizedVectorsReader}, which returns a {@link FloatVectorValues}
 * with both {@code scorer()} (quantized) and {@code rescorer()} (full-precision) support.
 */
@Log4j2
public class Faiss1040ScalarQuantizedKnnVectorsReader extends AbstractNativeEnginesKnnVectorsReader {
    private final KNN1040ScalarQuantizedVectorsFormat flatVectorsFormat;
    private final KNN1040ScalarQuantizedVectorsFormat.Readers searchReaders;

    Faiss1040ScalarQuantizedKnnVectorsReader(
        SegmentReadState state,
        FlatVectorsReader flatVectorsReader,
        KNN1040ScalarQuantizedVectorsFormat flatVectorsFormat,
        KNN1040ScalarQuantizedVectorsFormat.Readers searchReaders
    ) {
        super(state, flatVectorsReader);
        this.flatVectorsFormat = flatVectorsFormat;
        this.searchReaders = searchReaders;
    }

    private Faiss1040ScalarQuantizedKnnVectorsReader(
        final Faiss1040ScalarQuantizedKnnVectorsReader reader,
        final FlatVectorsReader flatVectorsReader
    ) {
        super(reader, flatVectorsReader);
        this.flatVectorsFormat = reader.flatVectorsFormat;
        this.searchReaders = reader.searchReaders;
    }

    @Override
    public KnnVectorsReader getMergeInstance() throws IOException {
        return new Faiss1040ScalarQuantizedKnnVectorsReader(this, flatVectorsReader == null ? null : flatVectorsReader.getMergeInstance());
    }

    @VisibleForTesting
    FlatVectorsReader getFlatVectorsReader() {
        return flatVectorsReader;
    }

    @Override
    public ByteVectorValues getByteVectorValues(String field) throws IOException {
        throw new UnsupportedOperationException("Byte vector search is not supported for Faiss scalar quantized format");
    }

    /**
     * Always uses memory-optimized search — not gated by the index-level memory_optimized_search
     * setting. A null target triggers warmup initialization.
     * Throws IllegalStateException if the searcher cannot be loaded (e.g., no native file).
     */
    @Override
    public void search(String field, float[] target, KnnCollector knnCollector, AcceptDocs acceptDocs) throws IOException {
        final VectorSearcher memoryOptimizedSearcher = loadMemoryOptimizedSearcherIfRequired(fieldInfos.fieldInfo(field));

        if (memoryOptimizedSearcher == null) {
            throw new IllegalStateException(
                "Faiss scalar quantized format requires memory optimized search but searcher could not be loaded for field [" + field + "]"
            );
        }

        memoryOptimizedSearcher.search(target, knnCollector, acceptDocs);
    }

    @Override
    public void search(String field, byte[] target, KnnCollector knnCollector, AcceptDocs acceptDocs) throws IOException {
        throw new UnsupportedOperationException("Byte vector search is not supported for Faiss scalar quantized format");
    }

    /** Warm the field's .veq and .vec slices, then the .faiss graph if the segment has one. */
    @Override
    public void warmUp(final String fieldName) throws IOException {
        final boolean hasVectors = warmUpFlatVectors(
            state -> flatVectorsFormat.warmUp(state, fieldName),
            () -> searchReaders.warmUp(fieldName)
        );
        if (hasVectors == false) {
            log.info("No vectors present in the segment {} for field {}", this.segmentReadState.segmentInfo.name, fieldName);
            return;
        }

        // The approximate threshold can skip the graph build.
        final FieldInfo fieldInfo = fieldInfos.fieldInfo(fieldName);
        if (KNNCodecUtil.getNativeEngineFileFromFieldInfo(fieldInfo, segmentReadState.segmentInfo) == null) {
            return;
        }

        final VectorSearcher memoryOptimizedSearcher = loadMemoryOptimizedSearcherIfRequired(fieldInfo);
        if (memoryOptimizedSearcher != null) {
            memoryOptimizedSearcher.warmUp();
        } else {
            log.warn("Memory optimized search is not supported for {}", fieldName);
        }
    }
}
