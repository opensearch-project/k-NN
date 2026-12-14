/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import lombok.AccessLevel;
import lombok.NoArgsConstructor;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.util.concurrent.OpenSearchExecutors;
import org.opensearch.threadpool.ExecutorBuilder;
import org.opensearch.threadpool.FixedExecutorBuilder;
import org.opensearch.threadpool.ThreadPool;

import java.util.concurrent.ExecutorService;

import static org.opensearch.knn.common.KNNConstants.DIRECT_IO_READ_THREAD_POOL;

/**
 * Sizes the pool that reads the ranges Lucene asks a Direct I/O input to prefetch, and keeps its executor. The faiss
 * codecs wrap the directory with no node in reach, so inputs find the executor here, as training finds its pool through
 * {@code TrainingJobRunner}. With several nodes in one JVM, as in some tests, it is the last node's, and a stopped pool
 * only means reads on the search thread.
 */
@NoArgsConstructor(access = AccessLevel.PRIVATE)
public final class DirectIOPrefetchExecutor {

    private static volatile ExecutorService executor;

    /**
     * A fixed pool of twice the node's processors, from 8 to 32 threads, with OpenSearch's settings for its size and queue.
     * @param settings the node's settings
     * @return the pool's builder
     */
    public static ExecutorBuilder<?> builder(final Settings settings) {
        final int size = Math.clamp(2L * OpenSearchExecutors.allocatedProcessors(settings), 8, 32);
        return new FixedExecutorBuilder(
            settings,
            DIRECT_IO_READ_THREAD_POOL,
            size,
            Math.max(256, 16 * size),
            "thread_pool." + DIRECT_IO_READ_THREAD_POOL
        );
    }

    /**
     * Keeps the node's executor for the pool this class built.
     * @param threadPool the node's thread pool
     */
    public static void initialize(final ThreadPool threadPool) {
        executor = threadPool.executor(DIRECT_IO_READ_THREAD_POOL);
    }

    static ExecutorService executor() {
        return executor;
    }
}
