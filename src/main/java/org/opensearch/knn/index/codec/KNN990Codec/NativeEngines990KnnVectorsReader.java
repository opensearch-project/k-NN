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

import lombok.NonNull;
import lombok.extern.log4j.Log4j2;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.hnsw.FlatVectorsFormat;
import org.apache.lucene.codecs.hnsw.FlatVectorsReader;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.SegmentReadState;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.search.AcceptDocs;
import org.apache.lucene.search.KnnCollector;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.search.TotalHits;
import org.apache.lucene.util.Bits;
import org.opensearch.common.Nullable;
import org.opensearch.common.UUIDs;
import org.opensearch.knn.index.codec.nativeindex.AbstractNativeEnginesKnnVectorsReader;
import org.opensearch.knn.index.codec.util.KNNCodecUtil;
import org.opensearch.knn.index.codec.util.NativeMemoryCacheKeyHelper;
import org.opensearch.knn.index.memory.NativeMemoryCacheManager;
import org.opensearch.knn.index.quantizationservice.QuantizationService;
import org.opensearch.knn.index.util.WarmupUtil;
import org.opensearch.knn.memoryoptsearch.VectorSearcher;
import org.opensearch.knn.quantization.models.quantizationState.QuantizationState;
import org.opensearch.knn.quantization.models.quantizationState.QuantizationStateCacheManager;
import org.opensearch.knn.quantization.models.quantizationState.QuantizationStateReadConfig;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.opensearch.knn.common.FieldInfoExtractor.hasQuantizationConfig;

/**
 * Vectors reader class for reading the flat vectors for native engines. The class provides methods for iterating
 * over the vectors and retrieving their values.
 */
@Log4j2
public class NativeEngines990KnnVectorsReader extends AbstractNativeEnginesKnnVectorsReader {

    private Map<String, String> quantizationStateCacheKeyPerField;
    private final List<String> cacheKeys;
    @Nullable
    private final FlatVectorsFormat flatVectorsFormat;

    public NativeEngines990KnnVectorsReader(final SegmentReadState state, final FlatVectorsReader flatVectorsReader) {
        this(state, flatVectorsReader, null);
    }

    NativeEngines990KnnVectorsReader(
        final SegmentReadState state,
        final FlatVectorsReader flatVectorsReader,
        @Nullable final FlatVectorsFormat flatVectorsFormat
    ) {
        super(state, flatVectorsReader);
        this.flatVectorsFormat = flatVectorsFormat;
        this.cacheKeys = getVectorCacheKeysFromSegmentReaderState(state);
        loadCacheKeyMap();
    }

    private NativeEngines990KnnVectorsReader(final NativeEngines990KnnVectorsReader reader, final FlatVectorsReader flatVectorsReader) {
        super(reader, flatVectorsReader);
        this.flatVectorsFormat = reader.flatVectorsFormat;
        this.cacheKeys = reader.cacheKeys;
        this.quantizationStateCacheKeyPerField = reader.quantizationStateCacheKeyPerField;
    }

    @Override
    public KnnVectorsReader getMergeInstance() throws IOException {
        return new NativeEngines990KnnVectorsReader(this, flatVectorsReader == null ? null : flatVectorsReader.getMergeInstance());
    }

    /**
     * Returns the {@link ByteVectorValues} for the given field.
     * Attempts flat vectors reader first, then falls back to quantized vectors if available.
     *
     * @param field the vector field name
     * @return {@link ByteVectorValues} for the field, never {@code null}
     * @throws IOException if an I/O error occurs or no byte vectors are available for the field
     */
    @Override
    public ByteVectorValues getByteVectorValues(final String field) throws IOException {
        final FieldInfo fieldInfo = fieldInfos.fieldInfo(field);
        if (fieldInfo.getVectorEncoding() == VectorEncoding.FLOAT32) {
            final ByteVectorValues quantizedVectorValues = getQuantizedVectorValues(fieldInfo);
            if (quantizedVectorValues != null) {
                return quantizedVectorValues;
            }
            log.warn("No quantized vectors found for field [{}]", field);
        }
        return flatVectorsReader.getByteVectorValues(field);
    }

    /**
     * Return the k nearest neighbor documents as determined by comparison of their vector values for
     * this field, to the given vector, by the field's similarity function. The score of each document
     * is derived from the vector similarity in a way that ensures scores are positive and that a
     * larger score corresponds to a higher ranking.
     *
     * <p>The search is allowed to be approximate, meaning the results are not guaranteed to be the
     * true k closest neighbors. For large values of k (for example when k is close to the total
     * number of documents), the search may also retrieve fewer than k documents.
     *
     * <p>The returned {@link TopDocs} will contain a {@link ScoreDoc} for each nearest neighbor, in
     * order of their similarity to the query vector (decreasing scores). The {@link TotalHits}
     * contains the number of documents visited during the search. If the search stopped early because
     * it hit {@code visitedLimit}, it is indicated through the relation {@code
     * TotalHits.Relation.GREATER_THAN_OR_EQUAL_TO}.
     *
     * <p>The behavior is undefined if the given field doesn't have KNN vectors enabled on its {@link
     * FieldInfo}. The return value is never {@code null}.
     *
     * @param field        the vector field to search
     * @param target       the vector-valued query
     * @param knnCollector a KnnResults collector and relevant settings for gathering vector results
     * @param acceptDocs   {@link Bits} that represents the allowed documents to match, or {@code null}
     *                     if they are all allowed to match.
     */
    @Override
    public void search(String field, float[] target, KnnCollector knnCollector, AcceptDocs acceptDocs) throws IOException {
        // TODO: This is a temporary hack where we are using KNNCollector to initialize the quantization state.
        if (knnCollector instanceof QuantizationConfigKNNCollector) {
            String cacheKey = quantizationStateCacheKeyPerField.get(field);
            FieldInfo fieldInfo = fieldInfos.fieldInfo(field);
            QuantizationState quantizationState = QuantizationStateCacheManager.getInstance()
                .getQuantizationState(
                    new QuantizationStateReadConfig(
                        segmentReadState,
                        QuantizationService.getInstance().getQuantizationParams(fieldInfo),
                        field,
                        cacheKey
                    )
                );
            ((QuantizationConfigKNNCollector) knnCollector).setQuantizationState(quantizationState);
            return;
        }

        final FieldInfo fieldInfo = fieldInfos.fieldInfo(field);
        if (trySearchWithMemoryOptimizedSearch(fieldInfo, target, knnCollector, acceptDocs, true)) {
            return;
        }

        throw new UnsupportedOperationException("Search functionality using codec is not supported with Native Engine Reader");
    }

    /**
     * Return the k nearest neighbor documents as determined by comparison of their vector values for
     * this field, to the given vector, by the field's similarity function. The score of each document
     * is derived from the vector similarity in a way that ensures scores are positive and that a
     * larger score corresponds to a higher ranking.
     *
     * <p>The search is allowed to be approximate, meaning the results are not guaranteed to be the
     * true k closest neighbors. For large values of k (for example when k is close to the total
     * number of documents), the search may also retrieve fewer than k documents.
     *
     * <p>The returned {@link TopDocs} will contain a {@link ScoreDoc} for each nearest neighbor, in
     * order of their similarity to the query vector (decreasing scores). The {@link TotalHits}
     * contains the number of documents visited during the search. If the search stopped early because
     * it hit {@code visitedLimit}, it is indicated through the relation {@code
     * TotalHits.Relation.GREATER_THAN_OR_EQUAL_TO}.
     *
     * <p>The behavior is undefined if the given field doesn't have KNN vectors enabled on its {@link
     * FieldInfo}. The return value is never {@code null}.
     *
     * @param field        the vector field to search
     * @param target       the vector-valued query
     * @param knnCollector a KnnResults collector and relevant settings for gathering vector results
     * @param acceptDocs   {@link Bits} that represents the allowed documents to match, or {@code null}
     *                     if they are all allowed to match.
     */
    @Override
    public void search(String field, byte[] target, KnnCollector knnCollector, AcceptDocs acceptDocs) throws IOException {
        final FieldInfo fieldInfo = fieldInfos.fieldInfo(field);
        // searching with byte vector is not supported by ADC.
        if (trySearchWithMemoryOptimizedSearch(fieldInfo, target, knnCollector, acceptDocs, false)) {
            return;
        }

        throw new UnsupportedOperationException("Search functionality using codec is not supported with Native Engine Reader");
    }

    /**
     * Closes this stream and releases any system resources associated
     * with it. If the stream is already closed then invoking this
     * method has no effect.
     *
     * <p> As noted in {@link AutoCloseable#close()}, cases where the
     * close may fail require careful attention. It is strongly advised
     * to relinquish the underlying resources and to internally
     * <em>mark</em> the {@code Closeable} as closed, prior to throwing
     * the {@code IOException}.
     *
     * @throws IOException if an I/O error occurs
     */
    @Override
    public void close() throws IOException {
        if (isMergeInstance) {
            super.close();
            return;
        }
        // Clean up allocated vector indices resources from cache.
        final NativeMemoryCacheManager nativeMemoryCacheManager = NativeMemoryCacheManager.getInstance();
        cacheKeys.forEach(nativeMemoryCacheManager::invalidate);

        // To close Reader and Vector Searcher
        super.close();

        // Clean up quantized state cache.
        if (quantizationStateCacheKeyPerField != null) {
            final QuantizationStateCacheManager quantizationStateCacheManager = QuantizationStateCacheManager.getInstance();
            for (String cacheKey : quantizationStateCacheKeyPerField.values()) {
                quantizationStateCacheManager.evict(cacheKey);
            }
        }
    }

    private boolean trySearchWithMemoryOptimizedSearch(
        final FieldInfo fieldInfo,
        final Object target,
        final KnnCollector knnCollector,
        final AcceptDocs acceptDocs,
        final boolean isFloatVector
    ) throws IOException {
        // Try with memory optimized searcher
        final VectorSearcher memoryOptimizedSearcher = loadMemoryOptimizedSearcherIfRequired(fieldInfo);

        if (memoryOptimizedSearcher != null) {
            if (isFloatVector) {
                memoryOptimizedSearcher.search((float[]) target, knnCollector, acceptDocs);
            } else {
                memoryOptimizedSearcher.search((byte[]) target, knnCollector, acceptDocs);
            }
            return true;
        }
        return false;
    }

    private void loadCacheKeyMap() {
        quantizationStateCacheKeyPerField = new HashMap<>();
        for (FieldInfo fieldInfo : fieldInfos) {
            String cacheKey = UUIDs.base64UUID();
            quantizationStateCacheKeyPerField.put(fieldInfo.getName(), cacheKey);
        }
    }

    private static List<String> getVectorCacheKeysFromSegmentReaderState(SegmentReadState segmentReadState) {
        final List<String> cacheKeys = new ArrayList<>();

        for (FieldInfo field : segmentReadState.fieldInfos) {
            final String vectorIndexFileName = KNNCodecUtil.getNativeEngineFileFromFieldInfo(field, segmentReadState.segmentInfo);
            if (vectorIndexFileName == null) {
                continue;
            }
            final String cacheKey = NativeMemoryCacheKeyHelper.constructCacheKey(vectorIndexFileName, segmentReadState.segmentInfo);
            cacheKeys.add(cacheKey);
        }

        return cacheKeys;
    }

    /**
     * Retrieves quantized byte vectors from Faiss memory-optimized searcher.
     *
     * @param fieldInfo the field to retrieve vectors for
     * @return quantized byte vectors, or null if not available
     * @throws IOException if an I/O error occurs
     */
    private ByteVectorValues getQuantizedVectorValues(@NonNull final FieldInfo fieldInfo) throws IOException {
        if (hasQuantizationConfig(fieldInfo) == false) {
            return null;
        }
        final VectorSearcher vectorSearcher = loadMemoryOptimizedSearcherIfRequired(fieldInfo);
        return vectorSearcher != null ? vectorSearcher.getByteVectorValues(getFloatVectorValues(fieldInfo.getName()).iterator()) : null;
    }

    /**
     * Returns the float vectors of the given field as stored in the native engine index, scored with the memory-optimized
     * searcher's flat vectors scorer, so exact search scores the same vectors as approximate search (for example FP16 codes
     * with native SIMD) instead of reading the full precision flat vectors.
     *
     * @param field the vector field name
     * @return the native index float vectors, or null if not available (quantized field, no native engine file in the
     *         segment, or a native index without float vectors), in which case callers should use
     *         {@link #getFloatVectorValues(String)}
     * @throws IOException if an I/O error occurs
     */
    public FloatVectorValues getNativeIndexFloatVectorValues(final String field) throws IOException {
        final FieldInfo fieldInfo = fieldInfos.fieldInfo(field);
        if (fieldInfo == null
            || fieldInfo.getVectorEncoding() != VectorEncoding.FLOAT32
            || hasQuantizationConfig(fieldInfo)
            || KNNCodecUtil.getNativeEngineFileFromFieldInfo(fieldInfo, segmentReadState.segmentInfo) == null) {
            return null;
        }
        final VectorSearcher vectorSearcher = loadMemoryOptimizedSearcherIfRequired(fieldInfo);
        return vectorSearcher != null ? vectorSearcher.getFloatVectorValues(getFloatVectorValues(field).iterator()) : null;
    }

    /**
     * Warms up the on-disk data for the given field by loading the HNSW graph and flat vectors
     * into the OS page cache.
     * <p>
     * For quantized fields (those with a {@code QFRAMEWORK_CONFIG} attribute), this also warms
     * up the full-precision {@code .vec} file via the flat vectors reader.
     *
     * @param fieldName the name of the vector field to warm up
     * @throws IOException if an I/O error occurs while reading the underlying data
     */
    @Override
    public void warmUp(final String fieldName) throws IOException {
        final FieldInfo fieldInfo = fieldInfos.fieldInfo(fieldName);
        final VectorSearcher memoryOptimizedSearcher = loadMemoryOptimizedSearcherIfRequired(fieldInfo);
        if (memoryOptimizedSearcher == null) {
            return;
        }
        if (hasQuantizationConfig(fieldInfo)) {
            if (flatVectorsFormat == null) {
                // Callers that supplied only a reader have no format with which to reopen it.
                warmUpValues(flatVectorsReader, fieldName);
            } else {
                warmUpFlatVectors(state -> {
                    try (FlatVectorsReader reader = flatVectorsFormat.fieldsReader(state)) {
                        return warmUpValues(reader, fieldName);
                    }
                }, () -> warmUpValues(flatVectorsReader, fieldName));
            }
        }
        memoryOptimizedSearcher.warmUp();
    }

    private static boolean warmUpValues(FlatVectorsReader reader, String fieldName) throws IOException {
        final FloatVectorValues values = reader.getFloatVectorValues(fieldName);
        if (values == null || values.size() == 0) {
            return false;
        }
        WarmupUtil.readAll(values);
        return true;
    }
}
