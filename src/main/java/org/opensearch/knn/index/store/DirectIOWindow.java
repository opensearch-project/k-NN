/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import java.nio.ByteBuffer;

/**
 * The aligned direct buffer a {@link DirectIOVectorIndexInput} reads into. The random readers on a thread share two, since
 * Lucene never closes the slices and clones it makes per query, and a window serves bytes back only to the input that read them.
 */
final class DirectIOWindow {

    private static final ThreadLocal<DirectIOWindow[]> THREAD_WINDOWS = ThreadLocal.withInitial(
        () -> new DirectIOWindow[] { new DirectIOWindow(), new DirectIOWindow() }
    );

    private ByteBuffer buffer;
    private int blockSize;
    private long owner = -1;
    private long start = -1;
    private int valid;
    private long filledAt = Long.MIN_VALUE;

    // The thread's window that holds this reader's last fill, else the empty or less recently filled one, so two inputs
    // read in turn, such as a sparse field's bitmap and its vectors, keep their bytes. A third input read in turn evicts
    // the older window each time.
    static DirectIOWindow forReader(final long reader) {
        final DirectIOWindow[] windows = THREAD_WINDOWS.get();
        if (windows[0].owner == reader) {
            return windows[0];
        }
        if (windows[1].owner == reader) {
            return windows[1];
        }
        return windows[0].filledAt <= windows[1].filledAt ? windows[0] : windows[1];
    }

    // Allocates the buffer on first use, and again when a reader needs it larger or aligned to another block size.
    ByteBuffer buffer(final int bytes, final int blockSize) {
        if (buffer == null || buffer.capacity() < bytes || this.blockSize != blockSize) {
            buffer = DirectIOFile.allocateAligned(bytes, blockSize);
            this.blockSize = blockSize;
            clear();
        }
        return buffer;
    }

    // The index of the byte at an absolute offset, or -1 unless this reader's last fill read it.
    int indexOf(final long reader, final long absolute) {
        if (owner != reader || absolute < start || absolute >= start + valid) {
            return -1;
        }
        return (int) (absolute - start);
    }

    int valid() {
        return valid;
    }

    void filled(final long reader, final long alignedStart, final int bytes) {
        owner = reader;
        start = alignedStart;
        valid = bytes;
        filledAt = System.nanoTime();
    }

    void clear() {
        owner = -1;
        start = -1;
        valid = 0;
        filledAt = Long.MIN_VALUE;
    }
}
