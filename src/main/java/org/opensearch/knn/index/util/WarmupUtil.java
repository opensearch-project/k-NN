/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.util;

import lombok.NonNull;
import lombok.experimental.UtilityClass;
import org.apache.lucene.codecs.lucene95.HasIndexSlice;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.store.IndexInput;
import org.opensearch.knn.index.store.DirectIOVectorIndexInput;

import java.io.IOException;

/**
 * Utility for warming up vector data by reading it into the OS page cache.
 * <p>
 * Each {@code readAll} overload forces the underlying bytes into memory so that subsequent
 * searches avoid cold-read latency. When the vector values implement {@link HasIndexSlice},
 * the warmup reads directly from the backing {@link IndexInput} slice; otherwise it iterates
 * through every vector value individually.
 */
@UtilityClass
public class WarmupUtil {
    static final int READ_BUFFER_SIZE = 64 * 1024;
    // Sink for sampled bytes so JIT dead-load / escape analysis cannot elide warmup reads.
    @SuppressWarnings("unused")
    private static volatile int warmupSink;

    /**
     * Warms up float vector data by reading all underlying bytes into the page cache.
     * <p>
     * If {@code floatVectorValues} implements {@link HasIndexSlice}, the warmup is performed
     * by reading the raw bytes from the index slice. Otherwise, each vector is accessed
     * individually via {@link FloatVectorValues#vectorValue(int)}.
     *
     * @param floatVectorValues the float vector values to warm up
     * @throws IOException if an I/O error occurs during reading
     */
    public static void readAll(@NonNull final FloatVectorValues floatVectorValues) throws IOException {
        if (floatVectorValues instanceof HasIndexSlice hasIndexSlice) {
            final IndexInput slice = hasIndexSlice.getSlice();
            if (slice != null) {
                readAll(slice);
                return;
            }
        }
        for (int i = 0; i < floatVectorValues.size(); ++i) {
            floatVectorValues.vectorValue(i);
        }
    }

    /**
     * Warms up byte vector data by reading all underlying bytes into the page cache.
     * <p>
     * If {@code byteVectorValues} implements {@link HasIndexSlice}, the warmup is performed
     * by reading the raw bytes from the index slice. Otherwise, each vector is accessed
     * individually via {@link ByteVectorValues#vectorValue(int)}.
     *
     * @param byteVectorValues the byte vector values to warm up
     * @throws IOException if an I/O error occurs during reading
     */
    public static void readAll(@NonNull final ByteVectorValues byteVectorValues) throws IOException {
        if (byteVectorValues instanceof HasIndexSlice hasIndexSlice) {
            final IndexInput slice = hasIndexSlice.getSlice();
            if (slice != null) {
                readAll(slice);
                return;
            }
        }
        for (int i = 0; i < byteVectorValues.size(); ++i) {
            byteVectorValues.vectorValue(i);
        }
    }

    /**
     * Warms up an {@link IndexInput} by sequentially reading all bytes in buffered chunks from the
     * beginning into the OS page cache.
     *
     * <p>Skips {@link DirectIOVectorIndexInput} because {@code O_DIRECT} reads bypass the OS page
     * cache and therefore cannot warm it.
     *
     * @param indexInput the index input to warm up
     * @throws IOException if an I/O error occurs during reading
     */
    public static void readAll(@NonNull final IndexInput indexInput) throws IOException {
        if (indexInput instanceof DirectIOVectorIndexInput) {
            return;
        }
        indexInput.seek(0);
        long left = indexInput.length();
        if (left <= 0) {
            return;
        }
        final byte[] buffer = new byte[(int) Math.min(READ_BUFFER_SIZE, left)];
        int sink = 0;
        while (left > 0) {
            final int toRead = (int) Math.min(buffer.length, left);
            indexInput.readBytes(buffer, 0, toRead);
            sink ^= buffer[0] ^ buffer[toRead - 1];
            left -= toRead;
        }
        warmupSink = sink;
    }
}
