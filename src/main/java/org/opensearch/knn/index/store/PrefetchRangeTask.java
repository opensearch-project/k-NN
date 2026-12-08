/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * One aligned read of a range a Direct I/O input was asked to prefetch. Whichever thread claims it first reads it: a
 * pool thread runs this task, and a search thread reads the range through its own window. The claim flag is the one
 * Lucene's {@code TaskExecutor} uses.
 */
final class PrefetchRangeTask implements Runnable {

    // O_DIRECT reads only into aligned direct memory, so each pool thread keeps one buffer.
    private static final ThreadLocal<DirectIOWindow> POOL_BUFFER = ThreadLocal.withInitial(DirectIOWindow::new);

    final long start;
    final int length;
    private final DirectIOFile file;
    private final AtomicBoolean claimed = new AtomicBoolean();
    private final CompletableFuture<ByteBuffer> bytes = new CompletableFuture<>();

    PrefetchRangeTask(final DirectIOFile file, final long start, final int length) {
        this.file = file;
        this.start = start;
        this.length = length;
    }

    boolean covers(final long absolute) {
        return absolute >= start && absolute < start + length;
    }

    // True for the first caller only. A range claimed before a pool thread reaches it is never read by the pool.
    boolean claim() {
        return claimed.compareAndSet(false, true);
    }

    @Override
    public void run() {
        if (claim() == false) {
            return;
        }
        try {
            bytes.complete(read());
        } catch (Throwable t) {
            // The input that reaches this range gets the exception from get() and fails over to the original input, as on
            // any failed read. An Error is also rethrown for OpenSearch's uncaught-exception handler.
            bytes.completeExceptionally(t);
            if (t instanceof Error error) {
                throw error;
            }
        }
    }

    // The pool thread's bytes, once its read ends.
    ByteBuffer get() throws InterruptedException, ExecutionException {
        return bytes.get();
    }

    // Copied into a little-endian heap buffer, the byte order the input's reads use.
    private ByteBuffer read() throws IOException {
        final ByteBuffer buffer = POOL_BUFFER.get().buffer(length, file.blockSize());
        buffer.clear().limit(length);
        final int read = file.read(buffer, start);
        if (read <= 0) {
            throw new IOException("Direct I/O read of " + file.path() + " at " + start + " returned " + read);
        }
        return ByteBuffer.allocate(read).order(ByteOrder.LITTLE_ENDIAN).put(0, buffer, 0, read);
    }
}
