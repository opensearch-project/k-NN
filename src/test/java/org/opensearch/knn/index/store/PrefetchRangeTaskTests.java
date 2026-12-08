/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.util.io.IOUtils;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.store.DirectIOTestUtils.Behaviour;
import org.opensearch.knn.index.store.DirectIOTestUtils.TestChannels;
import org.opensearch.threadpool.TestThreadPool;
import org.opensearch.threadpool.ThreadPool;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.TimeUnit;

import static org.opensearch.knn.common.KNNConstants.DIRECT_IO_READ_THREAD_POOL;
import static org.opensearch.knn.index.store.DirectIOTestUtils.INDEX_UUID;
import static org.opensearch.knn.index.store.DirectIOTestUtils.VEC_NAME;

public class PrefetchRangeTaskTests extends KNNTestCase {

    private static final int FILE_BYTES = 1 << 20;
    private static final int RACES = 2_000;

    private final TestChannels channels = new TestChannels();
    private Directory directory;
    private IndexInput original;
    private DirectIOFile file;
    private byte[] bytes;
    private ThreadPool threadPool;
    private ExecutorService executor;
    private int readsAtOpen;

    @Override
    public void setUp() throws Exception {
        super.setUp();
        DirectIOTestUtils.assumeDirectIOSupported();
        final Path shardPath = DirectIOTestUtils.defaultLayoutShardPath(createTempDir(), INDEX_UUID);
        directory = DirectIOTestUtils.fsDirectory(shardPath);
        DirectIOTestUtils.writeCodecFileSeededByName(directory, VEC_NAME, FILE_BYTES);
        bytes = DirectIOTestUtils.readAll(directory, VEC_NAME);
        original = directory.openInput(VEC_NAME, IOContext.DEFAULT);
        file = DirectIOFile.open(shardPath.resolve(VEC_NAME), bytes.length, original, channels);
        assertNotNull(file);
        readsAtOpen = channels.reads();
        final Settings settings = Settings.builder()
            .put("thread_pool." + DIRECT_IO_READ_THREAD_POOL + ".size", 4)
            .put("thread_pool." + DIRECT_IO_READ_THREAD_POOL + ".queue_size", RACES)
            .build();
        threadPool = new TestThreadPool(getTestName(), settings, DirectIOPrefetchExecutor.builder(settings));
        executor = threadPool.executor(DIRECT_IO_READ_THREAD_POOL);
    }

    @Override
    public void tearDown() throws Exception {
        try {
            if (threadPool != null) {
                channels.releasePoolReads();
                assertTrue("every pool thread returns", ThreadPool.terminate(threadPool, 30, TimeUnit.SECONDS));
            }
        } finally {
            try {
                IOUtils.close(file, original, directory);
            } finally {
                super.tearDown();
            }
        }
    }

    public void testClaim_whenNotStarted_thenTheChannelIsNeverRead() throws Exception {
        final PrefetchRangeTask range = new PrefetchRangeTask(file, 4096, 8192);
        assertTrue(range.claim());
        executor.execute(range);
        assertTrue(ThreadPool.terminate(threadPool, 30, TimeUnit.SECONDS));
        threadPool = null;
        assertEquals(readsAtOpen, channels.reads());
        assertFalse(range.claim());
    }

    public void testClaim_whenAPoolThreadIsReading_thenLosesAndGetsThePoolThreadsBytes() throws Exception {
        channels.holdPoolReads();
        final PrefetchRangeTask range = new PrefetchRangeTask(file, 4096, 8192);
        executor.execute(range);
        channels.awaitHeldPoolReads(1);
        assertFalse(range.claim());
        channels.releasePoolReads();
        assertStaged(range, range.get());
        assertEquals(1, channels.poolReads());
    }

    public void testGet_whenThePoolReadFails_thenHoldsTheException() throws Exception {
        channels.behaveOnPoolThreads(Behaviour.THROW);
        final PrefetchRangeTask range = new PrefetchRangeTask(file, 0, 4096);
        executor.execute(range);
        final ExecutionException e = expectThrows(ExecutionException.class, range::get);
        assertTrue(e.getCause() instanceof IOException);
        assertFalse("the pool thread does not mark the file", file.hasFailed());
    }

    public void testRun_whenRacingClaims_thenEachRangeIsReadExactlyOnce() throws Exception {
        int lost = 0;
        for (int i = 0; i < RACES; i++) {
            final PrefetchRangeTask range = new PrefetchRangeTask(file, (long) (i % 256) * 4096, 4096);
            executor.execute(range);
            if (randomBoolean()) {
                Thread.onSpinWait();
            }
            if (range.claim() == false) {
                lost++;
                assertStaged(range, range.get());
            }
        }
        assertTrue("every pool thread returns", ThreadPool.terminate(threadPool, 30, TimeUnit.SECONDS));
        threadPool = null;
        assertEquals("a pool read for each range the claim lost, and no other", lost, channels.poolReads());
    }

    private void assertStaged(final PrefetchRangeTask range, final ByteBuffer staged) {
        assertEquals(ByteOrder.LITTLE_ENDIAN, staged.order());
        final byte[] read = new byte[staged.remaining()];
        staged.get(0, read);
        assertEquals(range.length, read.length);
        assertArrayEquals(Arrays.copyOfRange(bytes, (int) range.start, (int) range.start + range.length), read);
    }
}
