/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import org.opensearch.common.settings.Setting;
import org.opensearch.common.settings.Settings;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.threadpool.ExecutorBuilder;
import org.opensearch.threadpool.TestThreadPool;
import org.opensearch.threadpool.ThreadPool;

import java.util.List;
import java.util.concurrent.TimeUnit;

import static org.opensearch.knn.common.KNNConstants.DIRECT_IO_READ_THREAD_POOL;

public class DirectIOPrefetchExecutorTests extends KNNTestCase {

    public void testBuilder_whenTwoProcessors_thenEightThreadsAndQueueOf256() {
        assertSizeAndQueue(2, 8, 256);
    }

    public void testBuilder_whenFourProcessors_thenEightThreadsAndQueueOf256() {
        assertSizeAndQueue(4, 8, 256);
    }

    public void testBuilder_whenEightProcessors_thenSixteenThreadsAndQueueOf256() {
        assertSizeAndQueue(8, 16, 256);
    }

    public void testBuilder_whenSixtyFourProcessors_thenThirtyTwoThreadsAndQueueOf512() {
        assertSizeAndQueue(64, 32, 512);
    }

    public void testBuilder_thenRegistersOnlyOpenSearchThreadPoolSettings() {
        List<String> keys = DirectIOPrefetchExecutor.builder(Settings.EMPTY).getRegisteredSettings().stream().map(Setting::getKey).toList();
        assertEquals(List.of("thread_pool.knn_direct_io_read.size", "thread_pool.knn_direct_io_read.queue_size"), keys);
    }

    public void testInitialize_thenHandsOutThatPoolsExecutor() {
        ThreadPool threadPool = new TestThreadPool(getTestName(), DirectIOPrefetchExecutor.builder(Settings.EMPTY));
        try {
            DirectIOPrefetchExecutor.initialize(threadPool);
            assertSame(threadPool.executor(DIRECT_IO_READ_THREAD_POOL), DirectIOPrefetchExecutor.executor());
            assertEquals(ThreadPool.ThreadPoolType.FIXED, threadPool.info(DIRECT_IO_READ_THREAD_POOL).getThreadPoolType());
        } finally {
            assertTrue(ThreadPool.terminate(threadPool, 10, TimeUnit.SECONDS));
        }
    }

    private static void assertSizeAndQueue(int processors, int size, int queue) {
        Settings settings = Settings.builder().put("node.processors", processors).build();
        ExecutorBuilder<?> builder = DirectIOPrefetchExecutor.builder(settings);
        List<Setting<?>> registered = builder.getRegisteredSettings();
        assertEquals(size, registered.get(0).get(settings));
        assertEquals(queue, registered.get(1).get(settings));
    }
}
