/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch;

import lombok.SneakyThrows;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.store.NIOFSDirectory;
import org.apache.lucene.tests.util.LuceneTestCase;
import org.junit.Test;

import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import org.opensearch.common.io.PathUtils;

@LuceneTestCase.SuppressSysoutChecks(bugUrl = "N/A")
public class MemorySegmentAddressExtractorTests extends LuceneTestCase {
    private static final double MMAP_CHUNK_SIZE_KB = 1024 * 1024;  // 1KB
    private static final String MULTI_SEGMENT_IMPL = "MultiSegmentImpl";

    @Test
    @SneakyThrows
    public void extractMemorySegmentTest() {
        doExtractMemorySegmentTestWithBaseOffset(7777, 0, 7777, false);
        doExtractMemorySegmentTestWithBaseOffset(7777, 5, 550, false);
        doExtractMemorySegmentTestWithBaseOffset(7777, 5, 3328, false);
        doExtractMemorySegmentTestWithBaseOffset(7777, 2222, 2222, false);
        doExtractMemorySegmentTestWithBaseOffset(7777, 7222, 555, false);
    }

    @Test
    public void exceptionExpectedForInvalidSize() {
        assertThrows(IllegalArgumentException.class, () -> doExtractMemorySegmentTestWithBaseOffset(7777, 0, 7778, true));
        assertThrows(IllegalArgumentException.class, () -> doExtractMemorySegmentTestWithBaseOffset(7777, 0, 10000, true));
        assertThrows(IllegalArgumentException.class, () -> doExtractMemorySegmentTestWithBaseOffset(7777, 5000, 10000, true));
        assertThrows(IllegalArgumentException.class, () -> doExtractMemorySegmentTestWithBaseOffset(7777, 9999, 10000, true));
    }

    @Test
    @SneakyThrows
    public void extractMemorySegmentShouldNullTest() {
        // Create repo
        final Path tempDirPath = createTempDir();

        // Create a dummy file
        final int tmpFileSize = 1333;
        final Path tempFile = PathUtils.get(tempDirPath.toFile().getAbsolutePath(), "test.bin");
        Files.write(tempFile, new byte[tmpFileSize]);

        // Create directory
        try (final Directory directory = new NIOFSDirectory(tempDirPath)) {
            try (final IndexInput indexInput = directory.openInput(tempFile.getFileName().toString(), IOContext.DEFAULT)) {
                final long[] addressAndSize = MemorySegmentAddressExtractorUtil.tryExtractAddressAndSize(indexInput, 0, tmpFileSize);

                // Should be null
                assertNull(addressAndSize);
            }
        }
    }

    @Test
    @SneakyThrows
    public void extractMultiChunkSliceAddressesTest() {
        // A slice spanning more than one mmap chunk keeps the whole first chunk in its segments, with the slice start
        // kept as a separate offset. Every position of a slice must map to the same address as that position of the file.
        final long chunkSize = 1L << 12;
        final int fileSize = (int) (3 * chunkSize + 500);
        final Path tempDirPath = createTempDir();
        final Path tempFile = PathUtils.get(tempDirPath.toFile().getAbsolutePath(), "test.bin");
        Files.write(tempFile, new byte[fileSize]);

        try (final Directory directory = new MMapDirectory(tempDirPath, chunkSize)) {
            try (final IndexInput whole = directory.openInput(tempFile.getFileName().toString(), IOContext.DEFAULT)) {
                // Starts 128 bytes into the first chunk, like a field's slice of a .vec file, and ends in the last chunk
                final long sliceStart = 128;
                final long sliceLength = fileSize - sliceStart - 100;
                final IndexInput multi = whole.slice("multi", sliceStart, sliceLength);
                assertEquals(MULTI_SEGMENT_IMPL, multi.getClass().getSimpleName());
                for (final long base : new long[] {
                    0,
                    1,
                    chunkSize - sliceStart - 1,
                    chunkSize - sliceStart,
                    chunkSize - sliceStart + 7,
                    2 * chunkSize }) {
                    assertSameAddresses(whole, sliceStart, multi, base, sliceLength - base);
                }
                assertSameAddresses(whole, sliceStart, multi, 10, chunkSize);

                // A slice of a slice: Lucene adds the offsets
                final IndexInput nested = multi.slice("nested", 3000, 6000);
                assertEquals(MULTI_SEGMENT_IMPL, nested.getClass().getSimpleName());
                assertSameAddresses(whole, sliceStart + 3000, nested, 0, 6000);

                // Ends on a chunk boundary: Lucene keeps an empty last segment, so data within one chunk still has an offset
                final IndexInput endsOnBoundary = whole.slice("boundary", chunkSize + 100, chunkSize - 100);
                assertEquals(MULTI_SEGMENT_IMPL, endsOnBoundary.getClass().getSimpleName());
                assertSameAddresses(whole, chunkSize + 100, endsOnBoundary, 0, chunkSize - 100);

                // Within one chunk Lucene trims the segment itself
                final long singleStart = chunkSize + 50;
                final IndexInput single = whole.slice("single", singleStart, 1000);
                assertEquals("SingleSegmentImpl", single.getClass().getSimpleName());
                assertSameAddresses(whole, singleStart, single, 0, 1000);
                assertSameAddresses(whole, singleStart, single, 10, 990);

                final IndexInput empty = whole.slice("empty", singleStart, 0);
                assertEquals(0, MemorySegmentAddressExtractorUtil.tryExtractAddressAndSize(empty, 0, 0).length);
            }
        }
    }

    @Test
    @SneakyThrows
    public void extractInputWithoutSegmentAccessShouldNullTest() {
        // An input with mapped segments that isn't a MemorySegmentAccessInput can't say where it starts in them, so callers
        // must score in Java instead of reading from a guessed address.
        final long chunkSize = 1L << 12;
        final int fileSize = (int) (3 * chunkSize + 500);
        final Path tempDirPath = createTempDir();
        final Path tempFile = PathUtils.get(tempDirPath.toFile().getAbsolutePath(), "test.bin");
        Files.write(tempFile, new byte[fileSize]);

        try (final Directory directory = new MMapDirectory(tempDirPath, chunkSize)) {
            try (final IndexInput whole = directory.openInput(tempFile.getFileName().toString(), IOContext.DEFAULT)) {
                final IndexInput multi = whole.slice("multi", 128, fileSize - 228);
                final Field segmentsField = multi.getClass().getSuperclass().getDeclaredField("segments");
                segmentsField.setAccessible(true);
                final IndexInput input = new SegmentsOnlyInput(segmentsField.get(multi), multi.length());
                assertNull(MemorySegmentAddressExtractorUtil.tryExtractAddressAndSize(input, 0, multi.length()));
            }
        }
    }

    @Test
    public void offsetInSegmentTest() {
        assertEquals(0, AbstractMemorySegmentAddressExtractor.offsetInSegment(1000, 1000, 4096));
        assertEquals(128, AbstractMemorySegmentAddressExtractor.offsetInSegment(1128, 1000, 4096));
        assertEquals(4096, AbstractMemorySegmentAddressExtractor.offsetInSegment(5096, 1000, 4096));
        assertEquals(0, AbstractMemorySegmentAddressExtractor.offsetInSegment(1000, 1000, 0));
        assertEquals(-1, AbstractMemorySegmentAddressExtractor.offsetInSegment(999, 1000, 4096));
        assertEquals(-1, AbstractMemorySegmentAddressExtractor.offsetInSegment(5097, 1000, 4096));
    }

    private static void assertSameAddresses(
        final IndexInput whole,
        final long sliceStart,
        final IndexInput slice,
        final long base,
        final long size
    ) {
        final long[] expected = MemorySegmentAddressExtractorUtil.tryExtractAddressAndSize(whole, sliceStart + base, size);
        final long[] actual = MemorySegmentAddressExtractorUtil.tryExtractAddressAndSize(slice, base, size);
        assertNotNull(expected);
        assertNotNull(actual);
        assertArrayEquals("slice at " + sliceStart + ", base " + base, expected, actual);
    }

    /**
     * Has {@code segments} in its superclass, where the extractor reads them from Lucene's inputs, and no {@code offset}.
     */
    private static final class SegmentsOnlyInput extends SegmentsHolder {
        SegmentsOnlyInput(final Object segments, final long length) {
            super(segments, length);
        }
    }

    private static class SegmentsHolder extends IndexInput {
        private final Object segments;
        private final long length;

        SegmentsHolder(final Object segments, final long length) {
            super("SegmentsHolder");
            this.segments = segments;
            this.length = length;
        }

        @Override
        public void close() {}

        @Override
        public long getFilePointer() {
            return 0;
        }

        @Override
        public void seek(final long pos) {
            throw new UnsupportedOperationException();
        }

        @Override
        public long length() {
            return length;
        }

        @Override
        public IndexInput slice(final String sliceDescription, final long offset, final long length) {
            throw new UnsupportedOperationException();
        }

        @Override
        public byte readByte() {
            throw new UnsupportedOperationException();
        }

        @Override
        public void readBytes(final byte[] b, final int offset, final int len) {
            throw new UnsupportedOperationException();
        }
    }

    @SneakyThrows
    private void doExtractMemorySegmentTestWithBaseOffset(
        final int fileSizeBytes,
        final int startOffset,
        final int requestSize,
        final boolean nullExpected
    ) {
        // Create repo
        final Path tempDirPath = createTempDir();

        // Create a dummy file
        final Path tempFile = PathUtils.get(tempDirPath.toFile().getAbsolutePath(), "test.bin");
        Files.write(tempFile, new byte[fileSizeBytes]);

        // Create directory
        try (final Directory directory = new MMapDirectory(tempDirPath)) {
            try (final IndexInput indexInput = directory.openInput(tempFile.getFileName().toString(), IOContext.DEFAULT)) {
                final long[] addressAndSize = MemorySegmentAddressExtractorUtil.tryExtractAddressAndSize(
                    indexInput,
                    startOffset,
                    requestSize
                );

                // Should be non-empty array
                assertEquals(nullExpected, addressAndSize == null);
                if (nullExpected == false) {
                    assertTrue(addressAndSize.length > 0);
                    assertEquals(0, addressAndSize.length % 2);
                    assertEquals((int) Math.ceil(requestSize / MMAP_CHUNK_SIZE_KB), addressAndSize.length / 2);

                    // Get size
                    long size = 0;
                    for (int i = 1; i < addressAndSize.length; i += 2) {
                        size += addressAndSize[i];
                    }
                    assertEquals(requestSize, size);
                }
            }
        }
    }
}
