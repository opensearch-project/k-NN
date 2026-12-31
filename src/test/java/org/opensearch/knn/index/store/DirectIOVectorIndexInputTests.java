/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import org.apache.logging.log4j.Level;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.core.LogEvent;
import org.apache.lucene.codecs.CodecUtil;
import org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat;
import org.apache.lucene.codecs.lucene95.HasIndexSlice;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.NoMergePolicy;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.store.NIOFSDirectory;
import org.apache.lucene.tests.util.TestUtil;
import org.apache.lucene.util.IOFunction;
import org.mockito.MockedStatic;
import org.opensearch.common.CheckedRunnable;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.util.concurrent.OpenSearchExecutors;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.common.featureflags.KNNFeatureFlags;
import org.opensearch.knn.index.codec.scorer.PrefetchHelper;
import org.opensearch.knn.index.store.DirectIOTestUtils.Behaviour;
import org.opensearch.knn.index.store.DirectIOTestUtils.NamedRead;
import org.opensearch.knn.index.store.DirectIOTestUtils.PrefetchRecordingDirectory;
import org.opensearch.knn.index.store.DirectIOTestUtils.Read;
import org.opensearch.knn.index.store.DirectIOTestUtils.TestChannels;
import org.opensearch.test.MockLogAppender;
import org.opensearch.threadpool.TestThreadPool;
import org.opensearch.threadpool.ThreadPool;
import org.opensearch.threadpool.ThreadPoolStats;

import java.io.EOFException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.BrokenBarrierException;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.mockStatic;
import static org.mockito.Mockito.when;
import static org.opensearch.knn.common.KNNConstants.DIRECT_IO_READ_THREAD_POOL;
import static org.opensearch.knn.index.store.DirectIOTestUtils.INDEX_UUID;
import static org.opensearch.knn.index.store.DirectIOTestUtils.SQ_VEC_NAME;
import static org.opensearch.knn.index.store.DirectIOTestUtils.VEC_NAME;

/**
 * The aligned reads at every interesting offset through every read method a flat vector reader uses, the integrity
 * reads, and the fallback to the original input when an {@code O_DIRECT} read fails.
 */
public class DirectIOVectorIndexInputTests extends KNNTestCase {

    private static final int FILE_PAYLOAD_BYTES = 64 * 1024;
    private static final int STRADDLE_BULK_COUNT = 5;

    private Path shardPath;
    private final AtomicBoolean on = new AtomicBoolean(true);
    private TestChannels channels;
    private ThreadPool threadPool;
    // Set by every staged-read test: when it ends, no error line was logged and its file was not marked failed.
    private MockLogAppender poolLog;
    private final AtomicInteger poolErrors = new AtomicInteger();
    private boolean failureExpected;

    @Override
    public void setUp() throws Exception {
        super.setUp();
        shardPath = DirectIOTestUtils.defaultLayoutShardPath(createTempDir(), INDEX_UUID);
        on.set(true);
        // With a plain channel beside each O_DIRECT one, because a short read of 100 bytes on an O_DIRECT channel is
        // refused with EINVAL and would be indistinguishable from the throwing case.
        channels = new TestChannels(true);
        DirectIOTestUtils.assumeDirectIOSupported();
    }

    @Override
    public void tearDown() throws Exception {
        try {
            channels.releasePoolReads();
            if (poolLog != null) {
                poolLog.close();
            }
            if (threadPool != null) {
                assertTrue(ThreadPool.terminate(threadPool, 30, TimeUnit.SECONDS));
            }
            assertTrue("no error line from a staged read", failureExpected || poolErrors.get() == 0);
        } finally {
            super.tearDown();
        }
    }

    /** A Direct I/O input over a fresh file, with a counting channel under it, and the reference input beside it. */
    private final class Fixture implements AutoCloseable {
        private final Directory in;
        private final KNNDirectIODirectory directory;
        private final IndexInput file;
        private final IndexInput directIO;
        private final IndexInput reference;
        private final int readsAtInitialize;

        private Fixture() throws IOException {
            this(FILE_PAYLOAD_BYTES);
        }

        private Fixture(final int payloadBytes) throws IOException {
            in = DirectIOTestUtils.fsDirectory(shardPath);
            DirectIOTestUtils.writeCodecFile(in, VEC_NAME, payloadBytes);
            directory = DirectIOTestUtils.directory(in, on::get, channels);
            file = directory.openInput(VEC_NAME, IOContext.DEFAULT);
            directIO = file.clone();
            // Without this every read below would compare the original input against itself and pass.
            assertTrue("the clone under test must read with O_DIRECT", directIO instanceof DirectIOVectorIndexInput);
            reference = in.openInput(VEC_NAME, IOContext.DEFAULT);
            readsAtInitialize = channels.reads();
        }

        private int blockSize() throws IOException {
            return DirectIOVectorIndexInputTests.this.blockSize();
        }

        // A fresh clone misses every window, so it reads the channel unless the file was marked failed.
        private void assertNotFailed() throws IOException {
            on.set(true);
            final IndexInput probe = file.clone();
            final int before = channels.reads();
            probe.readByte();
            assertEquals("the file was not marked failed", before + 1, channels.reads());
        }

        @Override
        public void close() throws IOException {
            if (poolLog != null && failureExpected == false) {
                assertNotFailed();
            }
            reference.close();
            file.close();
            in.close();
        }
    }

    public void testReadsBytesAtEveryInterestingOffset() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int block = fixture.blockSize();
            final long length = fixture.directIO.length();
            for (final long offset : new long[] { 0, block - 1, block, block + 1, 2L * block - 7, length - 32 }) {
                for (final int len : new int[] { 1, 7, 4096, 2 * block + 11 }) {
                    if (offset + len > length) {
                        continue;
                    }
                    final byte[] fromDirectIO = new byte[len];
                    final byte[] fromReference = new byte[len];
                    fixture.directIO.seek(offset);
                    fixture.directIO.readBytes(fromDirectIO, 0, len);
                    fixture.reference.seek(offset);
                    fixture.reference.readBytes(fromReference, 0, len);
                    assertArrayEquals("readBytes at " + offset + " of " + len, fromReference, fromDirectIO);
                    assertEquals(offset + len, fixture.directIO.getFilePointer());
                }
            }
        }
    }

    public void testReadsFloatsAtEveryInterestingOffset() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int block = fixture.blockSize();
            for (final long offset : new long[] { 0, block - 4, block, block + 4, 2L * block - 8 }) {
                for (final int floats : new int[] { 1, 128, 1024, block }) {
                    if (offset + 4L * floats > fixture.directIO.length()) {
                        continue;
                    }
                    final float[] fromDirectIO = new float[floats];
                    final float[] fromReference = new float[floats];
                    fixture.directIO.seek(offset);
                    fixture.directIO.readFloats(fromDirectIO, 0, floats);
                    fixture.reference.seek(offset);
                    fixture.reference.readFloats(fromReference, 0, floats);
                    assertArrayEquals("readFloats at " + offset + " of " + floats, fromReference, fromDirectIO, 0.0f);
                }
            }
        }
    }

    public void testReadsTheIntegerTypesAtEveryInterestingOffset() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int block = fixture.blockSize();
            for (final long offset : new long[] { 0, block - 1, block, block + 1, 4L * block - 3 }) {
                fixture.directIO.seek(offset);
                fixture.reference.seek(offset);
                assertEquals("readByte at " + offset, fixture.reference.readByte(), fixture.directIO.readByte());
                fixture.directIO.seek(offset);
                fixture.reference.seek(offset);
                assertEquals("readShort at " + offset, fixture.reference.readShort(), fixture.directIO.readShort());
                fixture.directIO.seek(offset);
                fixture.reference.seek(offset);
                assertEquals("readInt at " + offset, fixture.reference.readInt(), fixture.directIO.readInt());
                fixture.directIO.seek(offset);
                fixture.reference.seek(offset);
                assertEquals("readLong at " + offset, fixture.reference.readLong(), fixture.directIO.readLong());
                for (final int count : new int[] { 1, 16, 512 }) {
                    if ((long) count * Long.BYTES > fixture.reference.length() - offset) {
                        continue;
                    }
                    final int[] directIOInts = new int[count];
                    final int[] referenceInts = new int[count];
                    fixture.directIO.seek(offset);
                    fixture.reference.seek(offset);
                    fixture.directIO.readInts(directIOInts, 0, count);
                    fixture.reference.readInts(referenceInts, 0, count);
                    assertArrayEquals("readInts of " + count + " at " + offset, referenceInts, directIOInts);
                    assertEquals("the pointer after readInts", fixture.reference.getFilePointer(), fixture.directIO.getFilePointer());
                    final long[] directIOLongs = new long[count];
                    final long[] referenceLongs = new long[count];
                    fixture.directIO.seek(offset);
                    fixture.reference.seek(offset);
                    fixture.directIO.readLongs(directIOLongs, 0, count);
                    fixture.reference.readLongs(referenceLongs, 0, count);
                    assertArrayEquals("readLongs of " + count + " at " + offset, referenceLongs, directIOLongs);
                    assertEquals("the pointer after readLongs", fixture.reference.getFilePointer(), fixture.directIO.getFilePointer());
                }
            }
        }
    }

    public void testReadsLongerThanTheBuffer() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int len = 8 * fixture.blockSize() + 37;
            final byte[] fromDirectIO = new byte[len];
            final byte[] fromReference = new byte[len];
            fixture.directIO.seek(11);
            fixture.directIO.readBytes(fromDirectIO, 0, len);
            fixture.reference.seek(11);
            fixture.reference.readBytes(fromReference, 0, len);
            assertArrayEquals(fromReference, fromDirectIO);
        }
    }

    public void testSliceReadsAreOffsetCorrectly() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int block = fixture.blockSize();
            final long sliceOffset = block + 17;
            final long sliceLength = 3L * block;
            final IndexInput slice = fixture.file.slice("vector-data", sliceOffset, sliceLength);
            assertTrue(slice instanceof DirectIOVectorIndexInput);
            assertEquals(sliceLength, slice.length());
            final byte[] fromSlice = new byte[256];
            final byte[] fromReference = new byte[256];
            slice.seek(block);
            slice.readBytes(fromSlice, 0, fromSlice.length);
            fixture.reference.seek(sliceOffset + block);
            fixture.reference.readBytes(fromReference, 0, fromReference.length);
            assertArrayEquals(fromReference, fromSlice);
        }
    }

    public void testASliceOfADirectIOInputReadsItsOwnRangeAndChecksItsBounds() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int block = fixture.blockSize();
            final long outerOffset = block + 17;
            final long innerOffset = 13;
            final IndexInput outer = fixture.file.slice("outer", outerOffset, 4L * block);
            assertTrue(outer instanceof DirectIOVectorIndexInput);
            final byte[] fromSlice = new byte[256];
            final byte[] fromReference = new byte[256];
            fixture.reference.seek(outerOffset + innerOffset + block - 100);
            fixture.reference.readBytes(fromReference, 0, fromReference.length);
            for (final Behaviour behaviour : new Behaviour[] { Behaviour.NORMAL, Behaviour.THROW }) {
                channels.behave(behaviour);
                final IndexInput inner = outer.slice("inner", innerOffset, 2L * block);
                assertTrue(inner instanceof DirectIOVectorIndexInput);
                assertEquals(2L * block, inner.length());
                final int readsBefore = channels.reads();
                inner.seek(block - 100);
                inner.readBytes(fromSlice, 0, fromSlice.length);
                assertArrayEquals(behaviour + " reads the inner slice's own range", fromReference, fromSlice);
                assertEquals("one device read was made or attempted", readsBefore + 1, channels.reads());
            }
            expectThrows(IllegalArgumentException.class, () -> outer.slice("before the start", -1, 16));
            expectThrows(IllegalArgumentException.class, () -> outer.slice("a negative length", 0, -1));
            expectThrows(IllegalArgumentException.class, () -> outer.slice("past the end", 1, outer.length()));
        }
    }

    public void testADirectIOInputDoesNotKnowWhatIsLoaded() throws IOException {
        try (Fixture fixture = new Fixture()) {
            assertEquals("its reads bypass the page cache that isLoaded reports on", Optional.empty(), fixture.directIO.isLoaded());
        }
    }

    public void testCloneHasItsOwnCursor() throws IOException {
        try (Fixture fixture = new Fixture()) {
            fixture.directIO.seek(1024);
            final IndexInput clone = fixture.directIO.clone();
            assertEquals(1024, clone.getFilePointer());
            clone.seek(4096);
            assertEquals("the clone's cursor is its own", 1024, fixture.directIO.getFilePointer());
            assertEquals(4096, clone.getFilePointer());
        }
    }

    public void testReadPastEofThrowsEofAndIsNotAFailure() throws IOException {
        try (Fixture fixture = new Fixture()) {
            fixture.directIO.seek(fixture.directIO.length() - 4);
            final byte[] target = new byte[64];
            final int readsBefore = channels.reads();
            expectThrows(EOFException.class, () -> fixture.directIO.readBytes(target, 0, target.length));
            for (final NamedRead read : DirectIOTestUtils.EVERY_READ) {
                fixture.directIO.seek(fixture.directIO.length());
                expectThrows(EOFException.class, () -> read.from(fixture.directIO));
            }
            assertEquals("the bounds check is thrown before any device read", readsBefore, channels.reads());
            fixture.directIO.seek(0);
            fixture.reference.seek(0);
            assertEquals(fixture.reference.readByte(), fixture.directIO.readByte());
            assertEquals("the next read still goes to the device", readsBefore + 1, channels.reads());
        }
    }

    public void testSeekPastEofThrowsEof() throws IOException {
        try (Fixture fixture = new Fixture()) {
            expectThrows(EOFException.class, () -> fixture.directIO.seek(fixture.directIO.length() + 1));
            expectThrows(EOFException.class, () -> fixture.directIO.seek(-1));
        }
    }

    public void testEveryDeviceReadIsBlockAligned() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int block = fixture.blockSize();
            final byte[] target = new byte[3 * block + 5];
            fixture.directIO.seek(block - 3);
            fixture.directIO.readBytes(target, 0, target.length);
            assertFalse("the read must have reached the device", channels.last().reads().isEmpty());
            for (final DirectIOTestUtils.Read read : channels.last().reads()) {
                assertEquals("offset " + read.position() + " is block aligned", 0, read.position() % block);
                assertEquals("length " + read.length() + " is block aligned", 0, read.length() % block);
            }
        }
    }

    public void testCheckIntegrityPassesThroughADirectIOCloneAndThroughAnOffClone() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final int beforeIntegrity = channels.reads();
            CodecUtil.checksumEntireFile(fixture.file.clone());
            assertTrue("checkIntegrity read with O_DIRECT", channels.reads() > beforeIntegrity);
            on.set(false);
            final int readsBefore = channels.reads();
            CodecUtil.checksumEntireFile(fixture.file.clone());
            assertEquals("with the index off the integrity read is the original input's", readsBefore, channels.reads());
        }
    }

    public void testTheFooterReadsTheSameWithDirectIOOnAndOff() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final IndexInput directIOClone = fixture.file.clone();
            final long directIOChecksum = CodecUtil.retrieveChecksum(directIOClone);
            on.set(false);
            final IndexInput offClone = fixture.file.clone();
            assertEquals(directIOChecksum, CodecUtil.retrieveChecksum(offClone));
        }
    }

    public void testAShortChannelReadFallsBackToTheOriginalInput() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final byte[] fromDirectIO = new byte[8192];
            final byte[] fromReference = new byte[8192];
            channels.behave(Behaviour.SHORT);
            fixture.directIO.seek(1024);
            fixture.directIO.readBytes(fromDirectIO, 0, fromDirectIO.length);
            fixture.reference.seek(1024);
            fixture.reference.readBytes(fromReference, 0, fromReference.length);
            assertArrayEquals("a short read is served by the original input", fromReference, fromDirectIO);
            assertEquals(1024 + fromDirectIO.length, fixture.directIO.getFilePointer());
            // The channel returned bytes rather than throwing, and fewer than the offset asked for, which is the
            // branch this case exists to cover: one device read was attempted, under one block, and the file then
            // reads through the original input.
            assertEquals("one device read was attempted", fixture.readsAtInitialize + 1, channels.reads());
            assertTrue(DirectIOTestUtils.TestChannel.SHORT_READ_BYTES < fixture.blockSize());
            fixture.directIO.seek(0);
            fixture.directIO.readBytes(fromDirectIO, 0, fromDirectIO.length);
            assertEquals("a file whose channel failed never touches it again", fixture.readsAtInitialize + 1, channels.reads());
        }
    }

    public void testAChannelThatThrowsFallsBackToTheOriginalInput() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final byte[] fromDirectIO = new byte[4096];
            final byte[] fromReference = new byte[4096];
            channels.behave(Behaviour.THROW);
            fixture.directIO.seek(2048);
            fixture.directIO.readBytes(fromDirectIO, 0, fromDirectIO.length);
            fixture.reference.seek(2048);
            fixture.reference.readBytes(fromReference, 0, fromReference.length);
            assertArrayEquals(fromReference, fromDirectIO);
            assertEquals("one device read was attempted and then the file fell back", fixture.readsAtInitialize + 1, channels.reads());
        }
    }

    public void testTheFallbackOverwritesBytesAPartialReadAlreadyCopied() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final byte[] fromDirectIO = new byte[8192];
            final byte[] fromReference = new byte[8192];
            channels.behave(Behaviour.GARBAGE_THEN_THROW);
            fixture.directIO.seek(0);
            fixture.directIO.readBytes(fromDirectIO, 0, fromDirectIO.length);
            fixture.reference.seek(0);
            fixture.reference.readBytes(fromReference, 0, fromReference.length);
            assertArrayEquals("the whole request is read again from its start", fromReference, fromDirectIO);
        }
    }

    public void testTheFailedMarkIsSharedByEverySliceAndClone() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final byte[] target = new byte[2048];
            channels.behave(Behaviour.THROW);
            fixture.directIO.seek(0);
            fixture.directIO.readBytes(target, 0, target.length);
            final int readsAfterFailure = channels.last().reads().size();
            channels.behave(Behaviour.NORMAL);

            final IndexInput anotherClone = fixture.file.clone();
            final IndexInput anotherSlice = fixture.file.slice("after", 0, fixture.file.length());
            anotherClone.seek(0);
            anotherClone.readBytes(target, 0, target.length);
            anotherSlice.seek(0);
            anotherSlice.readBytes(target, 0, target.length);
            fixture.directIO.seek(4096);
            fixture.directIO.readBytes(target, 0, target.length);

            assertEquals("no slice or clone of a failed file touches the channel again", readsAfterFailure, channels.last().reads().size());
        }
    }

    public void testAnInterruptedReaderFallsBackAndTheChannelStaysFailed() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final byte[] fromDirectIO = new byte[4096];
            final byte[] fromReference = new byte[4096];
            fixture.reference.seek(0);
            fixture.reference.readBytes(fromReference, 0, fromReference.length);
            try {
                Thread.currentThread().interrupt();
                fixture.directIO.seek(0);
                fixture.directIO.readBytes(fromDirectIO, 0, fromDirectIO.length);
            } finally {
                Thread.interrupted();
            }
            assertArrayEquals("an interrupted read is served by the original input", fromReference, fromDirectIO);
            final int readsAfterFailure = channels.last().reads().size();
            fixture.directIO.seek(8192);
            fixture.directIO.readBytes(fromDirectIO, 0, fromDirectIO.length);
            assertEquals("the channel an interrupt closed never reopens", readsAfterFailure, channels.last().reads().size());
        }
    }

    public void testTheIntegerReadsFallBackAsWholeRequests() throws IOException {
        try (Fixture fixture = new Fixture()) {
            channels.behave(Behaviour.THROW);
            fixture.directIO.seek(64);
            fixture.reference.seek(64);
            assertEquals(fixture.reference.readLong(), fixture.directIO.readLong());
            assertEquals("one readLong of eight bytes advances eight, not one per fallback", 72L, fixture.directIO.getFilePointer());

            assertEquals(fixture.reference.readInt(), fixture.directIO.readInt());
            assertEquals(76L, fixture.directIO.getFilePointer());
            assertEquals(fixture.reference.readShort(), fixture.directIO.readShort());
            assertEquals(78L, fixture.directIO.getFilePointer());

            final int[] ints = new int[16];
            final int[] referenceInts = new int[16];
            fixture.directIO.readInts(ints, 0, ints.length);
            fixture.reference.readInts(referenceInts, 0, referenceInts.length);
            assertArrayEquals(referenceInts, ints);
            assertEquals("one readInts of sixteen is one request read whole", 78L + 64L, fixture.directIO.getFilePointer());

            final long[] longs = new long[8];
            final long[] referenceLongs = new long[8];
            fixture.directIO.readLongs(longs, 0, longs.length);
            fixture.reference.readLongs(referenceLongs, 0, referenceLongs.length);
            assertArrayEquals(referenceLongs, longs);
            assertEquals(78L + 64L + 64L, fixture.directIO.getFilePointer());
            assertEquals(
                "every one of those requests went to the original input after the first failure",
                fixture.readsAtInitialize + 1,
                channels.reads()
            );
        }
    }

    public void testEveryReadFallsBackWhenItIsTheFirstToFail() throws IOException {
        try (Fixture fixture = new Fixture()) {
            for (final NamedRead read : DirectIOTestUtils.EVERY_READ) {
                channels.behave(Behaviour.NORMAL);
                // The failed mark belongs to one open of the file, so each read gets an open of its own.
                try (IndexInput file = fixture.directory.openInput(VEC_NAME, IOContext.DEFAULT)) {
                    final IndexInput directIO = file.clone();
                    assertTrue(directIO instanceof DirectIOVectorIndexInput);
                    final int readsBefore = channels.reads();
                    channels.behave(Behaviour.THROW);
                    DirectIOTestUtils.assertReadsAlike(read, fixture.reference, directIO);
                    assertEquals(read.name() + " tried the device once, then read the original input", readsBefore + 1, channels.reads());
                    DirectIOTestUtils.assertReadsAlike(read, fixture.reference, directIO);
                    assertEquals(read.name() + " on a failed file never tries the device again", readsBefore + 1, channels.reads());
                }
            }
        }
    }

    public void testAFallbackOnASliceAtANonzeroOffsetReadsTheSlicesOwnBytes() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final IndexInput referenceOuter = fixture.reference.slice("outer", 1001, 16 * 1024);
            final IndexInput referenceInner = referenceOuter.slice("inner", 517, 8 * 1024);
            for (final NamedRead read : DirectIOTestUtils.EVERY_READ) {
                // A variable-length read of random bytes can be malformed, so only the fixed-width reads take part.
                if (read.name().startsWith("readV")) {
                    continue;
                }
                channels.behave(Behaviour.NORMAL);
                try (IndexInput file = fixture.directory.openInput(VEC_NAME, IOContext.DEFAULT)) {
                    final IndexInput outer = file.slice("outer", 1001, 16 * 1024);
                    final IndexInput inner = outer.slice("inner", 517, 8 * 1024);
                    assertTrue(inner instanceof DirectIOVectorIndexInput);
                    final int readsBefore = channels.reads();
                    channels.behave(Behaviour.THROW);
                    DirectIOTestUtils.assertReadsAlike(read, referenceInner, inner);
                    assertEquals(read.name() + " tried the device once, then read the original input", readsBefore + 1, channels.reads());
                    DirectIOTestUtils.assertReadsAlike(read, referenceOuter, outer);
                    assertEquals(
                        read.name() + " on the outer slice of a failed file reads the original input",
                        readsBefore + 1,
                        channels.reads()
                    );
                }
            }
        }
    }

    public void testASliceWithAHugeOffsetOrLengthIsRejected() throws IOException {
        try (Fixture fixture = new Fixture()) {
            final IndexInput directIO = fixture.directIO;
            expectThrows(IllegalArgumentException.class, () -> directIO.slice("huge length", 1, Long.MAX_VALUE));
            expectThrows(IllegalArgumentException.class, () -> directIO.slice("huge offset", Long.MAX_VALUE, 1));
            expectThrows(IllegalArgumentException.class, () -> directIO.slice("both huge", Long.MAX_VALUE, Long.MAX_VALUE));
        }
    }

    public void testReadsIntsAndFloatsThatStraddleTheEndOfTheBuffer() throws IOException {
        try (Fixture fixture = new Fixture()) {
            // A slice whose offset is not a multiple of four, the shape of a sparse byte field's docs-with-field
            // bitmap, which starts wherever its vector data ends. Every buffer window then ends with one, two or three
            // bytes of a value, which is the hand-rolled reassembly path.
            final long sliceOffset = 3;
            final IndexInput slice = fixture.file.slice("unaligned", sliceOffset, fixture.file.length() - sliceOffset);
            assertTrue(slice instanceof DirectIOVectorIndexInput);
            final int block = fixture.blockSize();
            final int count = 2 * block;
            final float[] fromDirectIO = new float[count];
            final float[] fromReference = new float[count];
            final int[] ints = new int[count];
            final int[] referenceInts = new int[count];
            for (final long start : new long[] { 0, block - 7, 2L * block - 1, 4L * block - 3 }) {
                slice.seek(start);
                slice.readFloats(fromDirectIO, 0, count);
                fixture.reference.seek(sliceOffset + start);
                fixture.reference.readFloats(fromReference, 0, count);
                assertArrayEquals("readFloats at " + start + " of an unaligned slice", fromReference, fromDirectIO, 0.0f);
                slice.seek(start);
                slice.readInts(ints, 0, count);
                fixture.reference.seek(sliceOffset + start);
                fixture.reference.readInts(referenceInts, 0, count);
                assertArrayEquals("readInts at " + start + " of an unaligned slice", referenceInts, ints);
            }
            assertTrue("the straddling reads went to the device and never fell back", channels.reads() > fixture.readsAtInitialize + 4);
        }
    }

    public void testSingleShortReadsThatStraddleAWindowEndReadAsNIOFS() throws IOException {
        assertStraddlingReadsMatchNIOFS(Short.BYTES, in -> new long[] { in.readShort() });
    }

    public void testSingleIntReadsThatStraddleAWindowEndReadAsNIOFS() throws IOException {
        assertStraddlingReadsMatchNIOFS(Integer.BYTES, in -> new long[] { in.readInt() });
    }

    public void testSingleLongReadsThatStraddleAWindowEndReadAsNIOFS() throws IOException {
        assertStraddlingReadsMatchNIOFS(Long.BYTES, in -> new long[] { in.readLong() });
    }

    public void testSingleFloatReadsThatStraddleAWindowEndReadAsNIOFS() throws IOException {
        assertStraddlingReadsMatchNIOFS(Float.BYTES, in -> {
            final float[] value = new float[1];
            in.readFloats(value, 0, 1);
            return new long[] { Float.floatToRawIntBits(value[0]) };
        });
    }

    public void testBulkIntReadsThatStraddleAWindowEndReadAsNIOFS() throws IOException {
        assertStraddlingReadsMatchNIOFS(STRADDLE_BULK_COUNT * Integer.BYTES, in -> {
            final int[] values = new int[STRADDLE_BULK_COUNT];
            in.readInts(values, 0, values.length);
            return Arrays.stream(values).asLongStream().toArray();
        });
    }

    public void testBulkLongReadsThatStraddleAWindowEndReadAsNIOFS() throws IOException {
        assertStraddlingReadsMatchNIOFS(STRADDLE_BULK_COUNT * Long.BYTES, in -> {
            final long[] values = new long[STRADDLE_BULK_COUNT];
            in.readLongs(values, 0, values.length);
            return values;
        });
    }

    public void testBulkFloatReadsThatStraddleAWindowEndReadAsNIOFS() throws IOException {
        assertStraddlingReadsMatchNIOFS(STRADDLE_BULK_COUNT * Float.BYTES, in -> {
            final float[] values = new float[STRADDLE_BULK_COUNT];
            in.readFloats(values, 0, values.length);
            final long[] bits = new long[values.length];
            for (int i = 0; i < values.length; i++) {
                bits[i] = Float.floatToRawIntBits(values[i]);
            }
            return bits;
        });
    }

    // Walks a slice that starts 3 bytes into the file, so that every window, which ends on a block boundary, ends
    // inside a value of every width, and compares each read with the same read through NIOFSDirectory rather than mmap.
    private void assertStraddlingReadsMatchNIOFS(final int bytesPerRead, final IOFunction<IndexInput, long[]> read) throws IOException {
        try (Fixture fixture = new Fixture(); Directory niofs = new NIOFSDirectory(shardPath)) {
            final long sliceOffset = 3;
            final long sliceLength = fixture.file.length() - sliceOffset;
            final IndexInput slice = fixture.file.slice("unaligned", sliceOffset, sliceLength);
            assertTrue(slice instanceof DirectIOVectorIndexInput);
            try (IndexInput niofsFile = niofs.openInput(VEC_NAME, IOContext.DEFAULT)) {
                final IndexInput reference = niofsFile.slice("unaligned", sliceOffset, sliceLength);
                final long windows = sliceLength / (2L * fixture.blockSize());
                for (long position = 0; position + bytesPerRead <= sliceLength; position += bytesPerRead) {
                    assertArrayEquals("the read at " + position + " of an unaligned slice", read.apply(reference), read.apply(slice));
                    assertEquals(reference.getFilePointer(), slice.getFilePointer());
                }
                assertTrue("the walk read every window from the device", channels.reads() >= fixture.readsAtInitialize + windows);
            }
        }
    }

    public void testASparseFieldsBitmapThatStraddlesAWindowEndReadsAsNIOFS() throws IOException {
        // Two documents in seven of 65,536 have a vector, so the docs-with-field set is one DENSE IndexedDISI block of
        // 1,024 longs, none zero and none the same read in either byte order, written right after the 64-byte aligned
        // vector data. Its longs then sit at 4 mod 8, and one crosses the end of the window the bitmap is first read
        // into.
        final int maxDoc = 65_536;
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath)) {
            final IndexWriterConfig config = new IndexWriterConfig().setCodec(
                TestUtil.alwaysKnnVectorsFormat(new Lucene99HnswVectorsFormat())
            ).setUseCompoundFile(false).setMergePolicy(NoMergePolicy.INSTANCE);
            try (IndexWriter writer = new IndexWriter(in, config)) {
                for (int doc = 0; doc < maxDoc; doc++) {
                    final Document document = new Document();
                    if (doc % 7 == 0 || doc % 7 == 3) {
                        document.add(new KnnFloatVectorField("vector", new float[] { doc, -doc }, VectorSimilarityFunction.EUCLIDEAN));
                    }
                    writer.addDocument(document);
                }
                writer.commit();
            }
            final KNNDirectIODirectory directory = DirectIOTestUtils.directory(in, on::get, channels);
            try (
                DirectoryReader directIOReader = DirectoryReader.open(directory);
                Directory niofs = new NIOFSDirectory(shardPath);
                DirectoryReader niofsReader = DirectoryReader.open(niofs)
            ) {
                final FloatVectorValues directIOValues = directIOReader.leaves().get(0).reader().getFloatVectorValues("vector");
                assertTrue(
                    "the field's vectors must read with O_DIRECT",
                    ((HasIndexSlice) directIOValues).getSlice() instanceof DirectIOVectorIndexInput
                );
                final FloatVectorValues niofsValues = niofsReader.leaves().get(0).reader().getFloatVectorValues("vector");
                assertEquals(docsAndVectors(niofsValues), docsAndVectors(directIOValues));
            }
        }
    }

    // Every doc id the iterator gives, walked before any vector is read so that only the bitmap's input uses the
    // thread's window, then every vector.
    private static List<String> docsAndVectors(final FloatVectorValues values) throws IOException {
        final List<String> result = new ArrayList<>();
        final List<Integer> ords = new ArrayList<>();
        final KnnVectorValues.DocIndexIterator iterator = values.iterator();
        for (int doc = iterator.nextDoc(); doc != DocIdSetIterator.NO_MORE_DOCS; doc = iterator.nextDoc()) {
            result.add("doc " + doc);
            ords.add(iterator.index());
        }
        for (final int ord : ords) {
            result.add(Arrays.toString(values.vectorValue(ord)));
        }
        return result;
    }

    public void testTwoInputsOverDifferentFilesReadInTurnOnOneThreadReadAsNIOFS() throws IOException {
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath); Directory niofs = new NIOFSDirectory(shardPath)) {
            DirectIOTestUtils.writeCodecFile(in, VEC_NAME, FILE_PAYLOAD_BYTES);
            try (IndexOutput out = in.createOutput(SQ_VEC_NAME, IOContext.DEFAULT)) {
                CodecUtil.writeIndexHeader(out, DirectIOTestUtils.CODEC_NAME, DirectIOTestUtils.CODEC_VERSION, new byte[16], "0");
                final byte[] payload = new byte[FILE_PAYLOAD_BYTES];
                random().nextBytes(payload);
                out.writeBytes(payload, payload.length);
                CodecUtil.writeFooter(out);
            }
            final KNNDirectIODirectory directory = DirectIOTestUtils.directory(in, on::get, channels);
            try (
                IndexInput first = directory.openInput(VEC_NAME, IOContext.DEFAULT);
                IndexInput second = directory.openInput(SQ_VEC_NAME, IOContext.DEFAULT);
                IndexInput firstReference = niofs.openInput(VEC_NAME, IOContext.DEFAULT);
                IndexInput secondReference = niofs.openInput(SQ_VEC_NAME, IOContext.DEFAULT)
            ) {
                final IndexInput firstClone = first.clone();
                final IndexInput secondClone = second.clone();
                assertTrue(firstClone instanceof DirectIOVectorIndexInput && secondClone instanceof DirectIOVectorIndexInput);
                final int block = blockSize();
                for (final long position : new long[] { 0, 100, block - 10, block + 5, 3L * block, 5L * block - 30 }) {
                    assertReadsAsReference(firstClone, firstReference, position);
                    assertReadsAsReference(secondClone, secondReference, position);
                }
            }
        }
    }

    public void testASparseDocumentReadsAtMostOneWindowFromTheDevice() throws Exception {
        countErrorLines();
        final int maxDoc = 65_536;
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath)) {
            final IndexWriterConfig config = new IndexWriterConfig().setCodec(
                TestUtil.alwaysKnnVectorsFormat(new Lucene99HnswVectorsFormat())
            ).setUseCompoundFile(false).setMergePolicy(NoMergePolicy.INSTANCE);
            try (IndexWriter writer = new IndexWriter(in, config)) {
                for (int doc = 0; doc < maxDoc; doc++) {
                    final Document document = new Document();
                    if (doc % 7 == 0 || doc % 7 == 3) {
                        document.add(new KnnFloatVectorField("vector", new float[] { doc, -doc }, VectorSimilarityFunction.EUCLIDEAN));
                    }
                    writer.addDocument(document);
                }
                writer.commit();
            }
            final KNNDirectIODirectory directory = DirectIOTestUtils.directory(in, on::get, channels);
            try (
                DirectoryReader directIOReader = DirectoryReader.open(directory);
                Directory niofs = new NIOFSDirectory(shardPath);
                DirectoryReader niofsReader = DirectoryReader.open(niofs)
            ) {
                assertEquals(1, directIOReader.leaves().size());
                final FloatVectorValues directIOValues = directIOReader.leaves().get(0).reader().getFloatVectorValues("vector");
                assertTrue(((HasIndexSlice) directIOValues).getSlice() instanceof DirectIOVectorIndexInput);
                final FloatVectorValues niofsValues = niofsReader.leaves().get(0).reader().getFloatVectorValues("vector");
                final long bytesBefore = channels.readBytes();
                final List<String> directIODocs = docAndVectorInTurn(directIOValues);
                final long bytes = channels.readBytes() - bytesBefore;
                assertEquals(docAndVectorInTurn(niofsValues), directIODocs);
                assertTrue("device bytes per document " + bytes / directIODocs.size(), bytes <= 8_200L * directIODocs.size());
                final long vectorData = ((HasIndexSlice) directIOValues).getSlice().length();
                assertTrue("about the vector data and the bitmap once, read " + bytes, bytes > 0 && bytes <= vectorData + 5 * 8192);
                // A fresh clone misses every window, so it reads the channel unless the file was marked failed.
                final int readsBefore = channels.reads();
                final IndexInput probe = ((HasIndexSlice) directIOValues).getSlice().clone();
                probe.seek(0);
                probe.readByte();
                assertEquals("the file was not marked failed", readsBefore + 1, channels.reads());
            }
        }
    }

    // Each target lies in the next long of the bitmap, as a filter's documents do, and each vector is read before the
    // iterator moves on.
    private static List<String> docAndVectorInTurn(final FloatVectorValues values) throws IOException {
        final List<String> result = new ArrayList<>();
        final KnnVectorValues.DocIndexIterator iterator = values.iterator();
        for (int doc = iterator.advance(0); doc != DocIdSetIterator.NO_MORE_DOCS; doc = iterator.advance(doc + Long.SIZE)) {
            result.add(doc + " " + Arrays.toString(values.vectorValue(iterator.index())));
        }
        return result;
    }

    public void testTwoInputsReadInTurnReadEachVectorFromTheDeviceOnce() throws IOException {
        final int vectorBytes = 3_072;
        final int vectors = 2_048;
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath); Directory niofs = new NIOFSDirectory(shardPath)) {
            DirectIOTestUtils.writeCodecFileSeededByName(in, VEC_NAME, vectors * vectorBytes);
            DirectIOTestUtils.writeCodecFileSeededByName(in, SQ_VEC_NAME, vectors * vectorBytes);
            final KNNDirectIODirectory directory = DirectIOTestUtils.directory(in, on::get, channels);
            try (
                IndexInput first = directory.openInput(VEC_NAME, IOContext.DEFAULT);
                IndexInput second = directory.openInput(SQ_VEC_NAME, IOContext.DEFAULT);
                IndexInput firstReference = niofs.openInput(VEC_NAME, IOContext.DEFAULT);
                IndexInput secondReference = niofs.openInput(SQ_VEC_NAME, IOContext.DEFAULT)
            ) {
                final IndexInput[] inputs = { first.clone(), second.clone() };
                final IndexInput[] references = { firstReference, secondReference };
                assertTrue(inputs[0] instanceof DirectIOVectorIndexInput && inputs[1] instanceof DirectIOVectorIndexInput);
                final long header = CodecUtil.indexHeaderLength(DirectIOTestUtils.CODEC_NAME, "0");
                final byte[] read = new byte[vectorBytes];
                final byte[] expected = new byte[vectorBytes];
                final long bytesBefore = channels.readBytes();
                for (int vector = 0; vector < vectors; vector++) {
                    for (int i = 0; i < inputs.length; i++) {
                        inputs[i].seek(header + (long) vector * vectorBytes);
                        inputs[i].readBytes(read, 0, vectorBytes);
                        references[i].seek(header + (long) vector * vectorBytes);
                        references[i].readBytes(expected, 0, vectorBytes);
                        assertArrayEquals("vector " + vector + " of input " + i, expected, read);
                    }
                }
                final long bytes = channels.readBytes() - bytesBefore;
                assertTrue("device bytes per vector " + bytes / (2 * vectors), bytes <= 3_080L * 2 * vectors);
                assertTrue("every vector byte came from the device", bytes >= (long) vectorBytes * 2 * vectors);
            }
        }
    }

    public void testEachThreadReadsThroughItsOwnWindow() throws Exception {
        try (Fixture fixture = new Fixture(); Directory niofs = new NIOFSDirectory(shardPath)) {
            final IndexInput other = fixture.file.clone();
            assertTrue(other instanceof DirectIOVectorIndexInput);
            final long far = 5L * fixture.blockSize() - 30;
            // Each thread's next read lies in its own window, so no turn after the first two reaches the device. One
            // window shared by both threads would refill on every turn.
            final CyclicBarrier turn = new CyclicBarrier(2);
            final AtomicReference<Throwable> failure = new AtomicReference<>();
            final Thread second = new Thread(() -> {
                try (IndexInput reference = niofs.openInput(VEC_NAME, IOContext.DEFAULT)) {
                    for (int i = 0; i < 10; i++) {
                        turn.await(30, TimeUnit.SECONDS);
                        assertReadsAsReference(other, reference, far);
                        turn.await(30, TimeUnit.SECONDS);
                    }
                } catch (final Throwable t) {
                    failure.set(t);
                    turn.reset();
                }
            });
            final int readsBefore = channels.reads();
            second.start();
            try (IndexInput reference = niofs.openInput(VEC_NAME, IOContext.DEFAULT)) {
                for (int i = 0; i < 10; i++) {
                    assertReadsAsReference(fixture.directIO, reference, 100);
                    turn.await(30, TimeUnit.SECONDS);
                    turn.await(30, TimeUnit.SECONDS);
                }
            } catch (final BrokenBarrierException e) {
                assertNotNull("the barrier breaks only when the second thread fails", failure.get());
            } finally {
                turn.reset();
                second.join(TimeUnit.SECONDS.toMillis(30));
            }
            if (failure.get() != null) {
                throw new AssertionError("the second thread failed", failure.get());
            }
            assertEquals("one device read for each thread's window", readsBefore + 2, channels.reads());
        }
    }

    private int blockSize() throws IOException {
        return Math.toIntExact(Files.getFileStore(shardPath.resolve(VEC_NAME)).getBlockSize());
    }

    private static void assertReadsAsReference(final IndexInput input, final IndexInput reference, final long position) throws IOException {
        final byte[] read = new byte[64];
        final byte[] expected = new byte[64];
        input.seek(position);
        input.readBytes(read, 0, read.length);
        reference.seek(position);
        reference.readBytes(expected, 0, expected.length);
        assertArrayEquals("the read at " + position + " of " + reference, expected, read);
    }

    public void testHalfFloatVectorsReadEqualWithDirectIOOnAndOff() throws IOException {
        // A half_float field reads one vector as 2 x dimension bytes through readBytes on a slice, rather than
        // through readFloats, and 1,023 dimensions straddle every block boundary.
        final int dimension = 1_023;
        final int vectorBytes = dimension * Short.BYTES;
        final int vectors = 64;
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath)) {
            DirectIOTestUtils.writeCodecFile(in, DirectIOTestUtils.HALF_FLOAT_VEC_NAME, vectorBytes * vectors);
            final KNNDirectIODirectory directory = DirectIOTestUtils.directory(in, on::get, channels);
            try (
                IndexInput file = directory.openInput(DirectIOTestUtils.HALF_FLOAT_VEC_NAME, IOContext.DEFAULT);
                IndexInput reference = in.openInput(DirectIOTestUtils.HALF_FLOAT_VEC_NAME, IOContext.DEFAULT)
            ) {
                final IndexInput directIOSlice = file.slice("KNN1040HalfFloatFlatVectorsValuesSlice", 0, (long) vectorBytes * vectors);
                assertTrue(directIOSlice instanceof DirectIOVectorIndexInput);
                final int afterInitialize = channels.reads();
                final byte[] fromDirectIO = new byte[vectorBytes];
                final byte[] fromReference = new byte[vectorBytes];
                for (int ord = 0; ord < vectors; ord++) {
                    directIOSlice.seek((long) ord * vectorBytes);
                    directIOSlice.readBytes(fromDirectIO, 0, vectorBytes);
                    reference.seek((long) ord * vectorBytes);
                    reference.readBytes(fromReference, 0, vectorBytes);
                    assertArrayEquals("vector " + ord, fromReference, fromDirectIO);
                }
                assertTrue("the FP16 reads went to the device", channels.reads() > afterInitialize);

                on.set(false);
                final IndexInput offSlice = file.slice("off", 0, (long) vectorBytes * vectors);
                assertFalse(offSlice instanceof DirectIOVectorIndexInput);
                for (int ord = 0; ord < vectors; ord++) {
                    offSlice.seek((long) ord * vectorBytes);
                    offSlice.readBytes(fromDirectIO, 0, vectorBytes);
                    reference.seek((long) ord * vectorBytes);
                    reference.readBytes(fromReference, 0, vectorBytes);
                    assertArrayEquals("vector " + ord + " with the index off", fromReference, fromDirectIO);
                }
            }
        }
    }

    private void startPool(final int size, final int queue) throws IllegalAccessException {
        final Settings settings = Settings.builder()
            .put("thread_pool." + DIRECT_IO_READ_THREAD_POOL + ".size", size)
            .put("thread_pool." + DIRECT_IO_READ_THREAD_POOL + ".queue_size", queue)
            .build();
        threadPool = new TestThreadPool(getTestName(), settings, DirectIOPrefetchExecutor.builder(settings));
        DirectIOPrefetchExecutor.initialize(threadPool);
        countErrorLines();
    }

    // One appender per test: a second one on the same logger counted nothing.
    private void countErrorLines() throws IllegalAccessException {
        poolLog = MockLogAppender.createForLoggers(LogManager.getLogger(DirectIOVectorIndexInput.class));
        poolLog.addExpectation(new MockLogAppender.LoggingExpectation() {
            @Override
            public void match(final LogEvent event) {
                if (event.getLevel() == Level.ERROR) {
                    poolErrors.incrementAndGet();
                }
            }

            @Override
            public void assertMatched() {}
        });
    }

    // Runs reads on another thread and fails, rather than hangs, when they do not end while a pool read is held.
    private void readOnAnotherThread(final String waitedFor, final CheckedRunnable<Exception> reads, final Runnable whileReading)
        throws Exception {
        final AtomicReference<Throwable> failure = new AtomicReference<>();
        final Thread reader = new Thread(() -> {
            try {
                reads.run();
            } catch (Throwable t) {
                failure.set(t);
            }
        });
        try {
            reader.start();
            whileReading.run();
            // Shorter than the test channel's hold, so a reader that waits fails here while the read is still held.
            reader.join(TimeUnit.SECONDS.toMillis(10));
            assertFalse(waitedFor, reader.isAlive());
        } finally {
            channels.releasePoolReads();
            reader.join(TimeUnit.SECONDS.toMillis(30));
        }
        if (failure.get() != null) {
            throw new AssertionError(failure.get());
        }
    }

    // CompletableFuture parks on an internal object, so a thread waiting for a pool read is found by its stack.
    private static boolean waitsForAPoolRead(final Thread thread) {
        return thread.getState() == Thread.State.WAITING
            && Arrays.stream(thread.getStackTrace())
                .anyMatch(frame -> frame.getClassName().equals(PrefetchRangeTask.class.getName()) && frame.getMethodName().equals("get"));
    }

    // Every range given to the pool has run once this returns, so its channel reads can be counted.
    private void drainPool() {
        assertTrue(ThreadPool.terminate(threadPool, 30, TimeUnit.SECONDS));
    }

    private long rejected() {
        for (final ThreadPoolStats.Stats stats : threadPool.stats()) {
            if (stats.getName().equals(DIRECT_IO_READ_THREAD_POOL)) {
                return stats.getRejected();
            }
        }
        throw new AssertionError("no " + DIRECT_IO_READ_THREAD_POOL + " pool");
    }

    private static long[] groups(final int count, final long spacing, final long first) {
        final long[] starts = new long[count];
        for (int i = 0; i < count; i++) {
            starts[i] = first + i * spacing;
        }
        return starts;
    }

    private static void hint(final IndexInput input, final long[] starts, final int length) throws IOException {
        for (final long start : starts) {
            input.prefetch(start, length);
        }
    }

    private static void assertReadsAs(final IndexInput input, final IndexInput reference, final long position, final int length)
        throws IOException {
        final byte[] read = new byte[length];
        final byte[] expected = new byte[length];
        input.seek(position);
        input.readBytes(read, 0, length);
        reference.seek(position);
        reference.readBytes(expected, 0, length);
        assertArrayEquals("the bytes at " + position, expected, read);
        final int[] ints = new int[length / Integer.BYTES];
        final int[] expectedInts = new int[ints.length];
        input.seek(position);
        input.readInts(ints, 0, ints.length);
        reference.seek(position);
        reference.readInts(expectedInts, 0, ints.length);
        assertArrayEquals("the ints at " + position, expectedInts, ints);
    }

    private int errorLines(final CheckedRunnable<Exception> run) throws Exception {
        if (poolLog == null) {
            countErrorLines();
        }
        final int before = poolErrors.get();
        run.run();
        return poolErrors.get() - before;
    }

    /** An input built over its own {@link DirectIOFile}, so a test can see the file's failed mark. */
    private final class Staged implements AutoCloseable {
        private final Directory in;
        private final IndexInput original;
        private final IndexInput reference;
        private final DirectIOFile file;
        private final DirectIOVectorIndexInput input;

        private Staged(final int payloadBytes) throws IOException {
            in = DirectIOTestUtils.fsDirectory(shardPath);
            DirectIOTestUtils.writeCodecFile(in, VEC_NAME, payloadBytes);
            original = in.openInput(VEC_NAME, IOContext.DEFAULT);
            reference = in.openInput(VEC_NAME, IOContext.DEFAULT);
            file = DirectIOFile.open(shardPath.resolve(VEC_NAME), original.length(), original, channels);
            assertNotNull(file);
            input = new DirectIOVectorIndexInput("staged", file, original, 0, original.length(), false, 0);
        }

        @Override
        public void close() throws IOException {
            file.close();
            original.close();
            reference.close();
            in.close();
        }
    }

    public void testABatchReadsEachGroupFromTheDeviceOnceAndAsNIOFS() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final IndexInput other = fixture.file.clone();
            final long[] starts = groups(8, 64 * 1024, 100);
            final int readsBefore = channels.reads();
            hint(fixture.directIO, starts, 16_000);
            // An open Direct I/O input stays one, so switching the index off does not touch the batch.
            on.set(false);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            assertBusy(() -> assertEquals(starts.length - 1, channels.poolReads()));
            assertReadsAsReference(other, fixture.reference, 1_000_000);
            for (int i = 1; i < starts.length; i++) {
                assertReadsAs(fixture.directIO, fixture.reference, starts[i], 16_000);
            }
            drainPool();
            assertEquals("each group and the other input's read, once", readsBefore + starts.length + 1, channels.reads());
            assertEquals(starts.length - 1, channels.poolReads());
        }
    }

    public void testAnUnreadHintReadsNothing() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final long[] starts = groups(8, 64 * 1024, 100);
            final int readsBefore = channels.reads();
            hint(fixture.directIO, starts, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            assertBusy(() -> assertEquals(starts.length - 1, channels.poolReads()));
            hint(fixture.directIO, groups(4, 64 * 1024, 600_100), 16_000);
            drainPool();
            assertEquals("the read batch and nothing for the unread one", readsBefore + starts.length, channels.reads());
        }
    }

    public void testAReadOutsideTheHintsDropsThem() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final long[] starts = groups(4, 64 * 1024, 65_636);
            hint(fixture.directIO, starts, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            assertBusy(() -> assertEquals("the same hints stage on the pool", starts.length - 1, channels.poolReads()));
            hint(fixture.directIO, starts, 16_000);
            assertReadsAsReference(fixture.directIO, fixture.reference, 0);
            assertReadsAs(fixture.directIO, fixture.reference, starts[1], 16_000);
            drainPool();
            assertEquals("no pool read for the dropped hints", starts.length - 1, channels.poolReads());
        }
    }

    public void testANewBatchCancelsTheLastBatchesQueuedReads() throws Exception {
        startPool(1, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            channels.holdPoolReads();
            final long[] starts = groups(4, 64 * 1024, 100);
            hint(fixture.directIO, starts, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            channels.awaitHeldPoolReads(1);
            fixture.directIO.prefetch(600_000, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, 600_000, 16_000);
            channels.releasePoolReads();
            drainPool();
            assertEquals("only the read the pool had started", 1, channels.poolReads());
        }
    }

    public void testAfterARejectionTheRestOfTheBatchReadsOnTheSpot() throws Exception {
        startPool(1, 1);
        try (Fixture fixture = new Fixture(1 << 20)) {
            channels.holdPoolReads();
            final long[] starts = groups(5, 64 * 1024, 100);
            hint(fixture.directIO, starts, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            channels.awaitHeldPoolReads(1);
            assertEquals("one rejection for the batch", 1, rejected());
            channels.releasePoolReads();
            for (int i = 1; i < starts.length; i++) {
                assertReadsAs(fixture.directIO, fixture.reference, starts[i], 16_000);
            }
            assertEquals(1, rejected());
            assertTrue("the batch staged on the pool before the rejection", channels.poolReads() >= 1);

            // A shut-down pool rejects the same way, and the whole batch reads on the spot.
            drainPool();
            final int poolReads = channels.poolReads();
            final long[] next = groups(3, 64 * 1024, 600_100);
            hint(fixture.directIO, next, 16_000);
            for (final long start : next) {
                assertReadsAs(fixture.directIO, fixture.reference, start, 16_000);
            }
            assertEquals(poolReads, channels.poolReads());
        }
    }

    public void testAPoolReadThatThrowsFallsBackAndMarksTheFileOnce() throws Exception {
        assertAFailedPoolReadFallsBack(Behaviour.THROW);
    }

    public void testAShortPoolReadFallsBackAndMarksTheFileOnce() throws Exception {
        assertAFailedPoolReadFallsBack(Behaviour.SHORT);
    }

    private void assertAFailedPoolReadFallsBack(final Behaviour behaviour) throws Exception {
        failureExpected = true;
        startPool(4, 256);
        try (Staged staged = new Staged(1 << 20)) {
            channels.behaveOnPoolThreads(behaviour);
            final long[] starts = groups(4, 64 * 1024, 200);
            final int errors = errorLines(() -> {
                hint(staged.input, starts, 16_000);
                assertReadsAs(staged.input, staged.reference, starts[0], 16_000);
                assertBusy(() -> assertEquals(starts.length - 1, channels.poolReads()));
                for (int i = 1; i < starts.length; i++) {
                    assertReadsAs(staged.input, staged.reference, starts[i], 16_000);
                }
            });
            assertEquals("one error line for the file", 1, errors);
            assertTrue(staged.file.hasFailed());
        }
    }

    public void testClosingWithPoolReadsRunningAndQueuedMarksAndLogsNothing() throws Exception {
        startPool(1, 256);
        try (Staged staged = new Staged(1 << 20)) {
            channels.holdPoolReads();
            final long[] starts = groups(3, 64 * 1024, 100);
            hint(staged.input, starts, 16_000);
            assertReadsAs(staged.input, staged.reference, starts[0], 16_000);
            channels.awaitHeldPoolReads(1);
            final int errors = errorLines(() -> {
                staged.input.close();
                staged.file.close();
                channels.releasePoolReads();
                drainPool();
            });
            assertEquals(0, errors);
            assertFalse("a close is not a failure", staged.file.hasFailed());
            assertEquals("only the running read", 1, channels.poolReads());
        }
    }

    public void testAReadWithTheInterruptFlagSetStagesNothing() throws Exception {
        // The interrupted read closes the channel, as in testAnInterruptedReaderFallsBackAndTheChannelStaysFailed.
        failureExpected = true;
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final long[] starts = groups(3, 64 * 1024, 100);
            hint(fixture.directIO, starts, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            assertBusy(() -> assertEquals(2, channels.poolReads()));

            final long[] next = groups(3, 64 * 1024, 400_100);
            final byte[] expected = new byte[16_000];
            fixture.reference.seek(next[0]);
            fixture.reference.readBytes(expected, 0, expected.length);
            final byte[] read = new byte[expected.length];
            hint(fixture.directIO, next, 16_000);
            try {
                Thread.currentThread().interrupt();
                fixture.directIO.seek(next[0]);
                fixture.directIO.readBytes(read, 0, read.length);
            } finally {
                Thread.interrupted();
            }
            assertArrayEquals(expected, read);
            drainPool();
            assertEquals("nothing staged for the interrupted batch", 2, channels.poolReads());
        }
    }

    public void testAFailedFilePassesTheHintToTheOriginalInputAndDropsItsQueuedRanges() throws Exception {
        failureExpected = true;
        startPool(1, 256);
        try (Directory bottom = DirectIOTestUtils.fsDirectory(shardPath)) {
            DirectIOTestUtils.writeCodecFile(bottom, VEC_NAME, FILE_PAYLOAD_BYTES);
            final PrefetchRecordingDirectory recording = new PrefetchRecordingDirectory(bottom);
            final KNNDirectIODirectory directory = DirectIOTestUtils.directory(recording, on::get, channels);
            try (
                IndexInput file = directory.openInput(VEC_NAME, IOContext.DEFAULT);
                IndexInput reference = bottom.openInput(VEC_NAME, IOContext.DEFAULT)
            ) {
                final IndexInput directIO = file.clone();
                assertTrue(directIO instanceof DirectIOVectorIndexInput);
                channels.holdPoolReads();
                hint(directIO, new long[] { 0, 16_384, 32_768 }, 4096);
                assertReadsAsReference(directIO, reference, 0);
                channels.awaitHeldPoolReads(1);
                channels.behave(Behaviour.THROW);
                assertReadsAsReference(directIO, reference, 50_000);
                final int reads = channels.reads();
                final int prefetches = recording.recorder().prefetches();
                directIO.prefetch(16_384, 4096);
                assertEquals(prefetches + 1, recording.recorder().prefetches());
                assertReadsAsReference(directIO, reference, 16_384);
                channels.releasePoolReads();
                drainPool();
                assertEquals("the queued range was dropped", reads, channels.reads());
                assertEquals(1, channels.poolReads());
            }
        }
    }

    public void testABitmapHintOnAnotherSliceLeavesTheVectorBatchAlone() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final IndexInput bitmap = fixture.file.slice("bitmap", 900_007, 8192);
            final IndexInput bitmapReference = fixture.reference.slice("bitmap", 900_007, 8192);
            final long[] starts = groups(4, 64 * 1024, 100);
            final int readsBefore = channels.reads();
            hint(fixture.directIO, starts, 16_000);
            bitmap.prefetch(0, 1);
            assertEquals(bitmapReference.readLong(), bitmap.readLong());
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            assertBusy(() -> assertEquals(starts.length - 1, channels.poolReads()));
            for (int i = 1; i < starts.length; i++) {
                assertReadsAs(fixture.directIO, fixture.reference, starts[i], 16_000);
            }
            drainPool();
            assertEquals("the bitmap, the first group and the pool's groups", readsBefore + 1 + starts.length, channels.reads());
        }
    }

    public void testSlicesAtOddOffsetsReadStagedBytesAndClonesStartWithNoHints() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final IndexInput slice = fixture.file.slice("odd", 4_099, 900_000);
            final IndexInput reference = fixture.reference.slice("odd", 4_099, 900_000);
            final long[] starts = groups(4, 64 * 1024, 7);
            hint(slice, starts, 16_000);
            assertReadsAs(slice, reference, starts[0], 16_000);
            assertBusy(() -> assertEquals(starts.length - 1, channels.poolReads()));
            for (final long start : starts) {
                assertReadsAs(slice, reference, start, 16_000);
            }
            hint(slice, groups(2, 64 * 1024, 300_007), 16_000);
            final IndexInput clone = slice.clone();
            assertReadsAsReference(clone, reference, 300_007);
            drainPool();
            assertEquals("the clone's read submitted nothing", starts.length - 1, channels.poolReads());
        }
    }

    public void testAHintPastTheLimitHoldsNothingAndABatchStagesOnlyItsFirst2MiB() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(3 << 20)) {
            final int block = fixture.blockSize();
            fixture.directIO.prefetch(8L * block + 1, 128 * 1024 + block);
            assertReadsAsReference(fixture.directIO, fixture.reference, 8L * block);
            final List<Read> reads = channels.last().reads();
            assertEquals("a hint past the limit is read at the input's buffer size", 2 * block, reads.get(reads.size() - 1).length());
            fixture.directIO.prefetch(64L * block + 1, 128 * 1024);
            assertReadsAsReference(fixture.directIO, fixture.reference, 64L * block + 1);
            assertEquals("a hint on the limit is held", 128 * 1024 + block, channels.last().reads().get(reads.size()).length());

            final long[] starts = groups(20, 128 * 1024, 0);
            hint(fixture.directIO, starts, 128 * 1024);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 128 * 1024);
            // The first 16 groups fill 2 MiB, and the first of them is read on the spot.
            assertBusy(() -> assertEquals(15, channels.poolReads()));
            for (final long start : starts) {
                assertReadsAs(fixture.directIO, fixture.reference, start, 128 * 1024);
            }
            drainPool();
            assertEquals(15, channels.poolReads());
        }
    }

    public void testFourBatchesInTurnEachStageTheirLaterGroups() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(2 << 20)) {
            final long[] starts = groups(10, 128 * 1024, 0);
            for (int batch = 1; batch <= 4; batch++) {
                hint(fixture.directIO, starts, 128 * 1024);
                assertReadsAs(fixture.directIO, fixture.reference, starts[0], 128 * 1024);
                final int expected = batch * (starts.length - 1);
                assertBusy(() -> assertEquals(expected, channels.poolReads()));
                for (int i = 1; i < starts.length; i++) {
                    assertReadsAs(fixture.directIO, fixture.reference, starts[i], 128 * 1024);
                }
            }
            drainPool();
            assertEquals(4 * (starts.length - 1), channels.poolReads());
        }
    }

    public void testAOneByteHintReadsTheInputsBufferSize() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final int block = fixture.blockSize();
            final int readsBefore = channels.reads();
            fixture.directIO.prefetch(5_000, 1);
            fixture.directIO.prefetch(600_000, 16_000);
            fixture.directIO.seek(5_000);
            fixture.reference.seek(5_000);
            assertEquals(fixture.reference.readByte(), fixture.directIO.readByte());
            drainPool();
            assertEquals("the batch's other hint staged on the pool", 1, channels.poolReads());
            final List<Read> reads = channels.last().reads().stream().filter(read -> read.poolThread() == false).toList();
            assertEquals(readsBefore + 1, reads.size());
            assertEquals(new Read(5_000 - 5_000 % block, 2 * block, false), reads.get(reads.size() - 1));
        }
    }

    public void testA128KiBFirstGroupIsOneChannelRead() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final int block = fixture.blockSize();
            final int readsBefore = channels.reads();
            fixture.directIO.prefetch(8L * block, 128 * 1024);
            hint(fixture.directIO, groups(3, 128 * 1024, 512 * 1024), 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, 8L * block, 128 * 1024);
            drainPool();
            final List<Read> searchReads = channels.last()
                .reads()
                .subList(readsBefore, channels.reads())
                .stream()
                .filter(read -> read.poolThread() == false)
                .toList();
            assertEquals(List.of(new Read(8L * block, 128 * 1024, false)), searchReads);
            assertEquals("the other groups staged on the pool", 3, channels.poolReads());
        }
    }

    public void testARunOfBatchesAgainstAHeldPoolWaitsForNoReadItDidNotStart() throws Exception {
        startPool(1, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            channels.holdPoolReads();
            final long[] starts = groups(4, 64 * 1024, 100);
            hint(fixture.directIO, starts, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            channels.awaitHeldPoolReads(1);
            readOnAnotherThread("the reads waited on the held pool read", () -> {
                assertReadsAs(fixture.directIO, fixture.reference, starts[2], 16_000);
                assertReadsAs(fixture.directIO, fixture.reference, starts[3], 16_000);
                for (int batch = 0; batch < 5; batch++) {
                    final long[] next = groups(4, 64 * 1024, 400_100);
                    hint(fixture.directIO, next, 16_000);
                    for (final long start : next) {
                        assertReadsAs(fixture.directIO, fixture.reference, start, 16_000);
                    }
                }
            }, () -> {});
            drainPool();
            assertEquals("only the read the pool had started", 1, channels.poolReads());
        }
    }

    public void testAPrefetchRangeTaskServesThePoolThreadsBytes() throws Exception {
        startPool(1, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            channels.holdTheNextSearchReadUntilAPoolRead();
            final long[] starts = groups(3, 64 * 1024, 100);
            hint(fixture.directIO, starts, 16_000);
            for (final long start : starts) {
                assertReadsAs(fixture.directIO, fixture.reference, start, 16_000);
            }
            drainPool();
            assertTrue("the second group came from the pool", channels.poolReads() >= 1);
        }
    }

    public void testWithPrefetchOffNoHintArrivesAndNothingStages() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20); MockedStatic<KNNFeatureFlags> flags = mockStatic(KNNFeatureFlags.class)) {
            final int[] ords = { 0, 100, 200, 300 };
            flags.when(KNNFeatureFlags::isPrefetchEnabled).thenReturn(false);
            PrefetchHelper.prefetch(fixture.directIO, 100, 3_072, ords, ords.length);
            assertReadsAs(fixture.directIO, fixture.reference, 100, 3_072);
            flags.when(KNNFeatureFlags::isPrefetchEnabled).thenReturn(true);
            PrefetchHelper.prefetch(fixture.directIO, 100, 3_072, ords, ords.length);
            assertReadsAs(fixture.directIO, fixture.reference, 100, 3_072);
            drainPool();
            assertEquals("only the batch hinted with prefetch on", ords.length - 1, channels.poolReads());
        }
    }

    public void testAHintOutsideTheInputThrowsAndTheNextReadIsCorrect() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final IndexInput input = fixture.directIO;
            final long length = input.length();
            expectThrows(IndexOutOfBoundsException.class, () -> input.prefetch(-1, 2));
            expectThrows(IndexOutOfBoundsException.class, () -> input.prefetch(length - 1, 2));
            expectThrows(IndexOutOfBoundsException.class, () -> input.prefetch(Long.MAX_VALUE - 1, 2));
            expectThrows(IndexOutOfBoundsException.class, () -> input.prefetch(0, Long.MAX_VALUE));
            expectThrows(IndexOutOfBoundsException.class, () -> input.prefetch(0, Long.MIN_VALUE));
            input.prefetch(length, 0);
            assertReadsAsReference(input, fixture.reference, 0);
            assertReadsAsReference(input, fixture.reference, length - 64);
            final long[] starts = groups(4, 64 * 1024, 100);
            hint(input, starts, 16_000);
            assertReadsAs(input, fixture.reference, starts[0], 16_000);
            drainPool();
            assertEquals("only the valid batch staged", starts.length - 1, channels.poolReads());
        }
    }

    public void testAReaderInterruptedWhileWaitingOnAPoolReadKeepsTheFlagAndDropsTheBatch() throws Exception {
        // The interrupted read closes the channel, as in testAnInterruptedReaderFallsBackAndTheChannelStaysFailed.
        failureExpected = true;
        startPool(1, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            channels.holdPoolReads();
            final long[] starts = groups(4, 64 * 1024, 100);
            hint(fixture.directIO, starts, 16_000);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 16_000);
            channels.awaitHeldPoolReads(1);
            final byte[] expected = new byte[16_000];
            fixture.reference.seek(starts[1]);
            fixture.reference.readBytes(expected, 0, expected.length);
            final byte[] read = new byte[expected.length];
            final AtomicBoolean interrupted = new AtomicBoolean();
            final AtomicReference<Thread> reader = new AtomicReference<>();
            readOnAnotherThread("the interrupted reader kept waiting on the held pool read", () -> {
                reader.set(Thread.currentThread());
                fixture.directIO.seek(starts[1]);
                fixture.directIO.readBytes(read, 0, read.length);
                interrupted.set(Thread.currentThread().isInterrupted());
            }, () -> {
                try {
                    assertBusy(() -> assertTrue(reader.get() != null && waitsForAPoolRead(reader.get())));
                } catch (Exception e) {
                    throw new AssertionError(e);
                }
                reader.get().interrupt();
            });
            assertArrayEquals(expected, read);
            assertTrue("the flag is still set after the read", interrupted.get());
            drainPool();
            assertEquals("only the held range reached the channel from the pool", 1, channels.poolReads());
        }
    }

    public void testARangeRunOnAReadersThreadLeavesBothWindowsToTheirInputs() throws Exception {
        try (Staged staged = new Staged(1 << 20)) {
            final DirectIOVectorIndexInput other = staged.input.clone();
            final int errors = errorLines(() -> {
                assertReadsAsReference(staged.input, staged.reference, 100_000);
                assertReadsAsReference(other, staged.reference, 300_000);
                final int bytes = 2 * staged.file.blockSize();
                final PrefetchRangeTask range = new PrefetchRangeTask(staged.file, staged.file.alignDown(600_000), bytes);
                range.run();
                assertEquals(bytes, range.get().limit());
                assertReadsAsReference(staged.input, staged.reference, 100_000);
                assertReadsAsReference(other, staged.reference, 300_000);
            });
            assertEquals(0, errors);
            assertFalse(staged.file.hasFailed());
        }
    }

    public void testASecondReadInsideARangeTheFirstReadClaimedDoesNotWaitForIt() throws Exception {
        try (Staged staged = new Staged(1 << 20)) {
            final int block = staged.file.blockSize();
            final long first = 100_000;
            final int errors = errorLines(() -> {
                staged.input.prefetch(first, block + 64);
                assertReadsAsReference(staged.input, staged.reference, first);
                final int readsBefore = channels.reads();
                readOnAnotherThread(
                    "the second read waited on the range the first read claimed",
                    () -> assertReadsAsReference(staged.input, staged.reference, first + block),
                    () -> {}
                );
                // The other thread's window is empty, so its read goes to the device once.
                assertEquals("one channel read for the other thread's window", readsBefore + 1, channels.reads());
            });
            assertEquals(0, errors);
            assertFalse(staged.file.hasFailed());
        }
    }

    public void testUnalignedHintsAreChargedTheirAlignedSpans() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(5 << 20)) {
            // Sixteen hints of 128 KiB fill 2 MiB by their lengths, but each aligned span is a block longer.
            final long[] starts = groups(16, 256 * 1024, 1);
            hint(fixture.directIO, starts, 128 * 1024);
            assertReadsAs(fixture.directIO, fixture.reference, starts[0], 128 * 1024);
            assertBusy(() -> assertEquals(14, channels.poolReads()));
            for (final long start : starts) {
                assertReadsAs(fixture.directIO, fixture.reference, start, 128 * 1024);
            }
            drainPool();
            assertEquals("the fifteen hints whose aligned spans fit, less the one read on the spot", 14, channels.poolReads());
        }
    }

    public void testAStagedBuffersEdgesReadAsNIOFS() throws Exception {
        startPool(4, 256);
        try (Fixture fixture = new Fixture(1 << 20)) {
            final int block = fixture.blockSize();
            final IndexInput input = fixture.directIO;
            final IndexInput reference = fixture.reference;
            final long length = input.length();
            final long[] starts = { 100, 200_100, length - 10_000 };
            hint(input, starts, 10_000);
            assertReadsAs(input, reference, starts[0], 10_000);
            assertBusy(() -> assertEquals(2, channels.poolReads()));
            final long end = (200_100 + 10_000 + block - 1) / block * block;
            // A value that starts in the staged buffer and ends past it, then a read exactly at its end.
            input.seek(end - 4);
            reference.seek(end - 4);
            assertEquals(reference.readLong(), input.readLong());
            input.seek(end);
            reference.seek(end);
            assertEquals(reference.readInt(), input.readInt());
            // A staged range whose read ends at the file's end.
            assertReadsAs(input, reference, length - 10_000, 10_000);
            input.seek(length - Long.BYTES);
            reference.seek(length - Long.BYTES);
            assertEquals(reference.readLong(), input.readLong());
            drainPool();
            assertEquals(2, channels.poolReads());
        }
    }

    // Runs the read pool's tasks on the thread that hands them over, so a batch's device reads come in a fixed order:
    // the other held ranges first, each read whole, then the range of the read that started the batch. Closing puts
    // the previous pool back.
    private static AutoCloseable inlinePool() {
        final ExecutorService previous = DirectIOPrefetchExecutor.executor();
        DirectIOPrefetchExecutor.initialize(poolOf(OpenSearchExecutors.newDirectExecutorService()));
        return () -> DirectIOPrefetchExecutor.initialize(poolOf(previous));
    }

    private static ThreadPool poolOf(final ExecutorService executor) {
        final ThreadPool pool = mock(ThreadPool.class);
        when(pool.executor(DIRECT_IO_READ_THREAD_POOL)).thenReturn(executor);
        return pool;
    }

    // Reads each vector whole, in the order given, checks its bytes, and returns the device reads that made.
    private List<Read> readVectors(final IndexInput input, final IndexInput reference, final long base, final int stride, final int... ords)
        throws IOException {
        final int before = channels.last().reads().size();
        final byte[] read = new byte[stride];
        final byte[] expected = new byte[stride];
        for (final int ord : ords) {
            final long position = base + (long) ord * stride;
            input.seek(position);
            input.readBytes(read, 0, stride);
            reference.seek(position);
            reference.readBytes(expected, 0, stride);
            assertArrayEquals("the vector at ordinal " + ord, expected, read);
        }
        final List<Read> reads = channels.last().reads();
        return reads.subList(before, reads.size());
    }

    private static DirectIOVectorIndexInput vectors(final IndexInput input) {
        return (DirectIOVectorIndexInput) input;
    }

    public void testUnderOpsABatchCallHoldsTheRangesPlainHintsHoldReadForRead() throws Exception {
        final int[] ords = { 300, 0, 1, 2, 41, 42, 43, 100, 200, 201 };
        final int[] sorted = ords.clone();
        Arrays.sort(sorted);
        try (
            Fixture fixture = new Fixture(1 << 20);
            AutoCloseable pool = inlinePool();
            MockedStatic<KNNFeatureFlags> flags = mockStatic(KNNFeatureFlags.class)
        ) {
            flags.when(KNNFeatureFlags::isPrefetchEnabled).thenReturn(true);
            // The groups any other input gets, sent to one clone as plain hints.
            final TrackingIndexInput tracking = new TrackingIndexInput(fixture.reference.clone());
            PrefetchHelper.prefetch(tracking, 100, 3_072, ords.clone(), ords.length);
            assertEquals(5, tracking.prefetchCalls.size());
            final IndexInput hinted = fixture.file.clone();
            for (final TrackingIndexInput.PrefetchCall call : tracking.prefetchCalls) {
                hinted.prefetch(call.offset(), call.length());
            }
            final List<Read> fromHints = readVectors(hinted, fixture.reference, 100, 3_072, sorted);
            assertEquals(5, fromHints.size());
            final IndexInput called = fixture.file.clone();
            assertTrue(vectors(called).prefetchVectors(100, 3_072, sorted, sorted.length));
            assertEquals(fromHints, readVectors(called, fixture.reference, 100, 3_072, sorted));
        }
    }

    public void testUnderBytesABatchSplitsBeforeAWholeBlockWithNoVectorAndNotWithinOneOrAdjacentBlocks() throws Exception {
        DirectIOTestUtils.setReadProfile(clusterService, DirectIOReadProfile.BYTES);
        try (Fixture fixture = new Fixture(1 << 20); AutoCloseable pool = inlinePool()) {
            assumeTrue("the ranges are worked out for 4 KiB blocks", fixture.blockSize() == 4096);
            // At 3,072 bytes a vector, ordinal 0 is in block 0, ordinals 3 and 4 in blocks 2 and 3, and ordinal 10 in
            // blocks 7 and 8. Blocks 1 and 4 to 6 hold none of them, so each ends a range. The first read reads its own
            // range as at least the 8 KiB buffer, as every first read does.
            final int[] ords = { 0, 3, 4, 10 };
            assertTrue(vectors(fixture.directIO).prefetchVectors(0, 3_072, ords, ords.length));
            assertEquals(
                List.of(new Read(8192, 8192, false), new Read(28_672, 8192, false), new Read(0, 8192, false)),
                readVectors(fixture.directIO, fixture.reference, 0, 3_072, ords)
            );
            // At 1,024 bytes a vector, ordinals 400 and 402 are in block 100 and ordinal 405 in block 101, so they
            // share a range. Ordinal 413 is in block 103, past block 102, which holds none of them.
            final int[] small = { 400, 402, 405, 413 };
            assertTrue(vectors(fixture.directIO).prefetchVectors(0, 1_024, small, small.length));
            assertEquals(
                List.of(new Read(421_888, 4096, false), new Read(409_600, 8192, false)),
                readVectors(fixture.directIO, fixture.reference, 0, 1_024, small)
            );
        }
    }

    public void testUnderBytesAGroupEndingExactlyOnABlockBoundarySplitsBeforeTheNextEmptyBlock() throws Exception {
        DirectIOTestUtils.setReadProfile(clusterService, DirectIOReadProfile.BYTES);
        try (Fixture fixture = new Fixture(1 << 20); AutoCloseable pool = inlinePool()) {
            assumeTrue("the ranges are worked out for 4 KiB blocks", fixture.blockSize() == 4096);
            final DirectIOVectorIndexInput input = vectors(fixture.directIO);
            // At 1,024 bytes a vector, ordinal 3 ends exactly at the end of block 0, and ordinal 4 starts block 1.
            assertTrue(input.prefetchVectors(0, 1_024, new int[] { 3, 4 }, 2));
            assertEquals(List.of(new Read(0, 8192, false)), readVectors(fixture.directIO, fixture.reference, 0, 1_024, 3, 4));
            // Ordinal 403 ends exactly at the end of block 100, and ordinal 408 starts block 102, so block 101 ends the
            // range. Taken at the group's end rather than its last byte, the last block would be 101, and block 102
            // would look adjacent.
            assertTrue(input.prefetchVectors(0, 1_024, new int[] { 403, 408 }, 2));
            assertEquals(
                List.of(new Read(417_792, 4096, false), new Read(409_600, 8192, false)),
                readVectors(fixture.directIO, fixture.reference, 0, 1_024, 403, 408)
            );
        }
    }

    public void testUnderBytesASliceAtAnUnalignedOffsetTakesBlocksFromTheFileOffset() throws Exception {
        DirectIOTestUtils.setReadProfile(clusterService, DirectIOReadProfile.BYTES);
        try (Fixture fixture = new Fixture(1 << 20); AutoCloseable pool = inlinePool()) {
            assumeTrue("the ranges are worked out for 4 KiB blocks", fixture.blockSize() == 4096);
            final IndexInput slice = fixture.file.slice("vectors", 2_048, fixture.file.length() - 2_048);
            final IndexInput reference = fixture.reference.slice("vectors", 2_048, fixture.reference.length() - 2_048);
            assertTrue(slice instanceof DirectIOVectorIndexInput);
            // At 1,024 bytes a vector from file offset 2,048, ordinal 0 is in block 0 and ordinal 6 in block 2, so they
            // split. From the slice's own offsets, ordinal 6 would be in block 1 and join.
            assertTrue(vectors(slice).prefetchVectors(0, 1_024, new int[] { 0, 6 }, 2));
            assertEquals(List.of(new Read(8192, 4096, false), new Read(0, 8192, false)), readVectors(slice, reference, 0, 1_024, 0, 6));
            // Ordinal 403 is in block 101 and ordinal 408 in block 102, so they share a range. From the slice's own
            // offsets, ordinal 403 would be in block 100 and ordinal 408 in block 102, and they would split.
            assertTrue(vectors(slice).prefetchVectors(0, 1_024, new int[] { 403, 408 }, 2));
            assertEquals(List.of(new Read(413_696, 8192, false)), readVectors(slice, reference, 0, 1_024, 403, 408));
        }
    }

    public void testTheHeldRangeLimitCapsABatchCallAsItCapsPlainHints() throws Exception {
        try (
            Fixture fixture = new Fixture(8 << 20);
            AutoCloseable pool = inlinePool();
            MockedStatic<KNNFeatureFlags> flags = mockStatic(KNNFeatureFlags.class)
        ) {
            flags.when(KNNFeatureFlags::isPrefetchEnabled).thenReturn(true);
            assumeTrue("the ranges are worked out for 4 KiB blocks", fixture.blockSize() == 4096);
            // 32 pairs (64i, 64i + 41) at base 0. Each pair is one group of 129,024 bytes from a block boundary, held
            // as 131,072, so the 2 MiB of held ranges hold 16 and turn down 16. The 32 vectors of the pairs turned
            // down are read with one 8 KiB read each.
            final int[] ords = new int[64];
            for (int i = 0; i < 32; i++) {
                ords[2 * i] = 64 * i;
                ords[2 * i + 1] = 64 * i + 41;
            }
            final IndexInput called = fixture.file.clone();
            assertTrue(vectors(called).prefetchVectors(0, 3_072, ords, ords.length));
            final List<Read> fromBatch = readVectors(called, fixture.reference, 0, 3_072, ords);
            assertEquals(48, fromBatch.size());
            assertEquals(2_359_296L, fromBatch.stream().mapToLong(Read::length).sum());
            final TrackingIndexInput tracking = new TrackingIndexInput(fixture.reference.clone());
            PrefetchHelper.prefetch(tracking, 0, 3_072, ords.clone(), ords.length);
            assertEquals(32, tracking.prefetchCalls.size());
            final IndexInput hinted = fixture.file.clone();
            for (final TrackingIndexInput.PrefetchCall call : tracking.prefetchCalls) {
                hinted.prefetch(call.offset(), call.length());
            }
            assertEquals(fromBatch, readVectors(hinted, fixture.reference, 0, 3_072, ords));
        }
    }

    public void testABatchCallDropsTheLastBatchAndAPlainHintAfterItsFirstReadStartsANewOne() throws Exception {
        try (Fixture fixture = new Fixture(1 << 20); AutoCloseable pool = inlinePool()) {
            assumeTrue("the ranges are worked out for 4 KiB blocks", fixture.blockSize() == 4096);
            final DirectIOVectorIndexInput input = vectors(fixture.directIO);
            // The call drops the plain hint before it, so only its own range, ordinals 100 to 103 in blocks 75 to 77,
            // is read.
            input.prefetch(200 * 3_072, 3 * 3_072);
            assertTrue(input.prefetchVectors(0, 3_072, new int[] { 100, 101, 102, 103 }, 4));
            assertEquals(List.of(new Read(307_200, 12_288, false)), readVectors(input, fixture.reference, 0, 3_072, 100, 101, 102, 103));
            // After the read, a plain hint is held again, and its range is read whole.
            input.prefetch(300 * 3_072, 4 * 3_072);
            assertEquals(List.of(new Read(921_600, 12_288, false)), readVectors(input, fixture.reference, 0, 3_072, 300, 301, 302, 303));
            // A read of ordinal 250, outside every held range, drops the batch, so ordinal 101 is then read through
            // the 8 KiB buffer and not as its held range.
            assertTrue(input.prefetchVectors(0, 3_072, new int[] { 100, 101, 102, 103, 200 }, 5));
            assertEquals(
                List.of(new Read(765_952, 8192, false), new Read(307_200, 8192, false)),
                readVectors(input, fixture.reference, 0, 3_072, 250, 101)
            );
        }
    }

    public void testPlainHintsBetweenABatchCallAndItsFirstReadAddNoRangeAndASecondCallReplacesTheFirst() throws Exception {
        try (Fixture fixture = new Fixture(1 << 20); AutoCloseable pool = inlinePool()) {
            assumeTrue("the ranges are worked out for 4 KiB blocks", fixture.blockSize() == 4096);
            final DirectIOVectorIndexInput input = vectors(fixture.directIO);
            // Ordinals 10 to 14 are one range of 20 KiB from block 7. One plain hint per vector after the call, as
            // Lucene's KnnVectorValues.prefetch sends them, adds no range, so the blocks are read once.
            final int[] ords = { 10, 11, 12, 13, 14 };
            assertTrue(input.prefetchVectors(0, 3_072, ords, ords.length));
            for (final int ord : ords) {
                input.prefetch((long) ord * 3_072, 3_072);
            }
            assertEquals(List.of(new Read(28_672, 20_480, false)), readVectors(input, fixture.reference, 0, 3_072, ords));
            // Only the second call's range is read, and ordinal 100 is then read through the 8 KiB buffer.
            assertTrue(input.prefetchVectors(0, 3_072, new int[] { 100, 101, 102, 103 }, 4));
            assertTrue(input.prefetchVectors(0, 3_072, new int[] { 20, 21 }, 2));
            assertEquals(
                List.of(new Read(61_440, 8192, false), new Read(307_200, 8192, false)),
                readVectors(input, fixture.reference, 0, 3_072, 20, 21, 100)
            );
        }
    }

    public void testABatchPastTheInputsEndThrowsAndTheBatchHeldBeforeItIsReadWhole() throws Exception {
        try (Fixture fixture = new Fixture(1 << 20); AutoCloseable pool = inlinePool()) {
            assumeTrue("the ranges are worked out for 4 KiB blocks", fixture.blockSize() == 4096);
            final DirectIOVectorIndexInput input = vectors(fixture.directIO);
            final int[] ords = { 10, 11, 12, 13, 14 };
            assertTrue(input.prefetchVectors(0, 3_072, ords, ords.length));
            expectThrows(IndexOutOfBoundsException.class, () -> input.prefetchVectors(0, 3_072, new int[] { 10, 1_000_000 }, 2));
            // From this base, the vector at ordinal 100 ends one byte past the input's end.
            final long base = fixture.directIO.length() + 1 - 101 * 3_072;
            expectThrows(IndexOutOfBoundsException.class, () -> input.prefetchVectors(base, 3_072, new int[] { 10, 100 }, 2));
            assertEquals(List.of(new Read(28_672, 20_480, false)), readVectors(fixture.directIO, fixture.reference, 0, 3_072, ords));
        }
    }

    public void testAFailedFileDeclinesTheBatchHoldsNothingAndItsGroupsReachTheOriginalInput() throws Exception {
        failureExpected = true;
        try (
            Directory bottom = DirectIOTestUtils.fsDirectory(shardPath);
            MockedStatic<KNNFeatureFlags> flags = mockStatic(KNNFeatureFlags.class)
        ) {
            flags.when(KNNFeatureFlags::isPrefetchEnabled).thenReturn(true);
            DirectIOTestUtils.writeCodecFile(bottom, VEC_NAME, 1 << 20);
            final PrefetchRecordingDirectory recording = new PrefetchRecordingDirectory(bottom);
            final KNNDirectIODirectory directory = DirectIOTestUtils.directory(recording, on::get, channels);
            try (
                IndexInput file = directory.openInput(VEC_NAME, IOContext.DEFAULT);
                IndexInput reference = bottom.openInput(VEC_NAME, IOContext.DEFAULT)
            ) {
                final DirectIOVectorIndexInput directIO = (DirectIOVectorIndexInput) file.clone();
                assertTrue(directIO.prefetchVectors(100, 3_072, new int[] { 200, 201 }, 2));
                channels.behave(Behaviour.THROW);
                assertReadsAsReference(directIO, reference, 0);
                final int reads = channels.reads();
                final int prefetches = recording.recorder().prefetches();
                assertFalse(directIO.prefetchVectors(100, 3_072, new int[] { 0, 1, 100 }, 3));
                assertEquals(prefetches, recording.recorder().prefetches());
                PrefetchHelper.prefetch(directIO, 100, 3_072, new int[] { 100, 0, 1 }, 3);
                // Ordinals 0 and 1 make one group and 100 another, and each reaches the original input.
                assertEquals(prefetches + 2, recording.recorder().prefetches());
                assertEquals(100 + 100 * 3_072, recording.recorder().lastOffset());
                assertEquals(3_072, recording.recorder().lastLength());
                assertReadsAsReference(directIO, reference, 100 + 100 * 3_072);
                assertEquals(reads, channels.reads());
            }
        }
    }

    public void testTheProfileComesFromTheNodeSettingsAtOpenAndDefaultsToOps() throws Exception {
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath)) {
            DirectIOTestUtils.writeCodecFile(in, VEC_NAME, FILE_PAYLOAD_BYTES);
            final Path path = shardPath.resolve(VEC_NAME);
            try (
                IndexInput original = in.openInput(VEC_NAME, IOContext.DEFAULT);
                DirectIOFile unset = DirectIOFile.open(path, original.length(), original, channels)
            ) {
                assertEquals(DirectIOReadProfile.OPS, unset.readProfile());
                DirectIOTestUtils.setReadProfile(clusterService, DirectIOReadProfile.BYTES);
                try (DirectIOFile bytes = DirectIOFile.open(path, original.length(), original, channels)) {
                    assertEquals(DirectIOReadProfile.BYTES, bytes.readProfile());
                    // A file keeps the profile it opened with, and the next file opened reads the node's.
                    DirectIOTestUtils.setReadProfile(clusterService, DirectIOReadProfile.OPS);
                    try (DirectIOFile ops = DirectIOFile.open(path, original.length(), original, channels)) {
                        assertEquals(DirectIOReadProfile.BYTES, bytes.readProfile());
                        assertEquals(DirectIOReadProfile.OPS, ops.readProfile());
                    }
                }
            }
        }
    }

    public void testAGappedBatchThroughPrefetchHelperReadsFewerBytesInMoreReadsUnderBytesAndAsNIOFS() throws Exception {
        // Groups of nearby vectors with gaps of whole blocks inside 128 KiB.
        final int[] ords = { 260, 0, 5, 6, 20, 21, 22, 40, 70, 71, 100, 140, 141, 200, 261, 300 };
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath); AutoCloseable pool = inlinePool()) {
            DirectIOTestUtils.writeCodecFile(in, VEC_NAME, 1 << 20);
            assumeTrue("the ranges are worked out for 4 KiB blocks", blockSize() == 4096);
            final List<Read> underOps = replayBatch(in, DirectIOReadProfile.OPS, ords, true);
            final List<Read> underBytes = replayBatch(in, DirectIOReadProfile.BYTES, ords, true);
            assertTrue(underOps + " then " + underBytes, underBytes.size() > underOps.size());
            assertTrue(
                underOps + " then " + underBytes,
                underBytes.stream().mapToLong(Read::length).sum() < underOps.stream().mapToLong(Read::length).sum()
            );
        }
    }

    public void testAGaplessBatchReadsTheSameUnderBothProfiles() throws Exception {
        final int[] ords = new int[48];
        for (int i = 0; i < ords.length; i++) {
            ords[i] = 50 + i;
        }
        try (Directory in = DirectIOTestUtils.fsDirectory(shardPath); AutoCloseable pool = inlinePool()) {
            DirectIOTestUtils.writeCodecFile(in, VEC_NAME, 1 << 20);
            final List<Read> underOps = replayBatch(in, DirectIOReadProfile.OPS, ords, false);
            assertEquals("48 vectors are two groups of at most 128 KiB", 2, underOps.size());
            assertEquals(underOps, replayBatch(in, DirectIOReadProfile.BYTES, ords, false));
        }
    }

    // Opens the file under a read profile, offers a batch to a slice at offset 128, where a flat vector reader's data
    // could start, reads the batch's vectors against NIOFSDirectory's, and returns the device reads that made. The
    // batch goes through PrefetchHelper, or straight to the input.
    private List<Read> replayBatch(
        final Directory in,
        final DirectIOReadProfile profile,
        final int[] ords,
        final boolean throughPrefetchHelper
    ) throws Exception {
        DirectIOTestUtils.setReadProfile(clusterService, profile);
        final KNNDirectIODirectory directory = DirectIOTestUtils.directory(in, on::get, channels);
        try (
            MockedStatic<KNNFeatureFlags> flags = mockStatic(KNNFeatureFlags.class);
            IndexInput file = directory.openInput(VEC_NAME, IOContext.DEFAULT);
            Directory nio = new NIOFSDirectory(shardPath);
            IndexInput reference = nio.openInput(VEC_NAME, IOContext.DEFAULT)
        ) {
            flags.when(KNNFeatureFlags::isPrefetchEnabled).thenReturn(true);
            final IndexInput slice = file.slice("vectors", 128, file.length() - 128);
            assertTrue(slice instanceof DirectIOVectorIndexInput);
            final IndexInput referenceSlice = reference.slice("vectors", 128, reference.length() - 128);
            final int[] sorted = ords.clone();
            Arrays.sort(sorted);
            if (throughPrefetchHelper) {
                PrefetchHelper.prefetch(slice, 0, 3_072, ords.clone(), ords.length);
            } else {
                assertTrue(vectors(slice).prefetchVectors(0, 3_072, sorted.clone(), sorted.length));
            }
            return readVectors(slice, referenceSlice, 0, 3_072, sorted);
        }
    }
}
