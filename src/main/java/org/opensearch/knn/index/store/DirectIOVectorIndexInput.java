/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import lombok.NonNull;
import lombok.extern.log4j.Log4j2;
import org.apache.lucene.store.AlreadyClosedException;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.RandomAccessInput;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicLong;

/**
 * An {@link IndexInput} over flat vector data that reads from a file channel opened with {@code O_DIRECT}, so the bytes
 * do not go through the page cache. Every read is rounded out to whole blocks of the file store's block size.
 *
 * <p>Prefetch: the hints Lucene sends between two reads form a batch. They are only recorded, since without a page cache
 * a read started at the hint costs a device read even if nobody reads the bytes. The batch's first read reads its own
 * range on this thread and hands the other ranges to the {@link DirectIOPrefetchExecutor}. Each range is then read once: by a
 * pool thread, into a heap buffer that later reads use, or here, if this thread reaches it before a pool thread claims
 * it. A read waits only for a range a pool thread is already reading. The next batch's first hint drops what this
 * batch left unread.
 *
 * <p>Beside the channel each instance keeps the matching input of the original directory, with the same coordinates.
 * A read that fails on the channel is read again through that input, from the start of the whole request, and the
 * file's channel is marked failed so that every later read of that file goes there too. So a read failure never fails
 * a read. An {@link EOFException} from a bounds check is thrown before any device read and is not such a failure.
 *
 * <p>Neither the {@link DirectIOFile} nor the original input is closed by this class: both belong to the
 * {@link SwitchableIndexInput} that opened them, which closes each exactly once.
 */
@Log4j2
public final class DirectIOVectorIndexInput extends IndexInput implements VectorPrefetchable {

    private static final AtomicLong IDS = new AtomicLong();
    private static final int MAX_RANGE_BYTES = 128 * 1024;
    private static final int MAX_BATCH_BYTES = 2 * 1024 * 1024;

    private final DirectIOFile file;
    private final IndexInput originalInput;
    private final long offset;
    private final long length;
    private final boolean sequential;
    private final int bufferSize;
    private final long id = IDS.incrementAndGet();

    private long filePointer;
    private boolean closed;
    private DirectIOWindow ownWindow;
    // The buffer the last fill read through, a window or the bytes a pool thread read, and the bytes it holds.
    private ByteBuffer buffer;
    private int bufferValid;
    // The hints since the last read: a batch, recorded at prefetch and started by the next read, and its aligned bytes.
    private final List<PrefetchRangeTask> batch = new ArrayList<>();
    private boolean hintsPending;
    private long batchBytes;
    // Whether the pending batch came whole from prefetchVectors, which closes it to plain hints until its first read.
    private boolean batchFromCall;

    DirectIOVectorIndexInput(
        final String description,
        @NonNull final DirectIOFile file,
        @NonNull final IndexInput originalInput,
        final long offset,
        final long length,
        final boolean sequential,
        final long filePointer
    ) {
        super(description);
        this.file = file;
        this.originalInput = originalInput;
        this.offset = offset;
        this.length = length;
        this.sequential = sequential;
        this.bufferSize = KNNDirectIODirectory.bufferSizeFor(sequential, file.blockSize());
        this.filePointer = filePointer;
    }

    @Override
    public byte readByte() throws IOException {
        return (byte) readValue(Byte.BYTES);
    }

    @Override
    public short readShort() throws IOException {
        return (short) readValue(Short.BYTES);
    }

    @Override
    public int readInt() throws IOException {
        return (int) readValue(Integer.BYTES);
    }

    @Override
    public long readLong() throws IOException {
        return readValue(Long.BYTES);
    }

    // The bytes of a value of one, two, four or eight bytes, in the low bits of the result, which each caller casts
    // back to its own width.
    private long readValue(final int width) throws IOException {
        ensureOpen();
        if (filePointer + width > length) {
            throw new EOFException("read past EOF: " + this);
        }
        final long start = filePointer;
        if (file.hasFailed() == false) {
            try {
                final long value = valueAt(offset + start, width);
                filePointer = start + width;
                return value;
            } catch (IOException e) {
                fallback(e, offset + start);
            }
        }
        originalInput.seek(start);
        final long value = switch (width) {
            case Byte.BYTES -> originalInput.readByte();
            case Short.BYTES -> originalInput.readShort();
            case Integer.BYTES -> originalInput.readInt();
            default -> originalInput.readLong();
        };
        filePointer = start + width;
        return value;
    }

    @Override
    public void readBytes(final byte[] b, final int bufferOffset, final int len) throws IOException {
        ensureOpen();
        Objects.checkFromIndexSize(bufferOffset, len, b.length);
        if (filePointer + len > length) {
            throw new EOFException("read past EOF: " + this);
        }
        final long start = filePointer;
        if (file.hasFailed() == false) {
            try {
                copyAt(offset + start, b, bufferOffset, len);
                filePointer = start + len;
                return;
            } catch (IOException e) {
                fallback(e, offset + start);
            }
        }
        originalInput.seek(start);
        originalInput.readBytes(b, bufferOffset, len);
        filePointer = start + len;
    }

    @Override
    public void readInts(final int[] dst, final int dstOffset, final int len) throws IOException {
        ensureOpen();
        Objects.checkFromIndexSize(dstOffset, len, dst.length);
        final long bytes = (long) len * Integer.BYTES;
        if (filePointer + bytes > length) {
            throw new EOFException("read past EOF: " + this);
        }
        final long start = filePointer;
        if (file.hasFailed() == false) {
            try {
                int done = 0;
                while (done < len) {
                    final long absolute = offset + start + (long) done * Integer.BYTES;
                    final int index = fill(absolute);
                    final int available = (bufferValid - index) / Integer.BYTES;
                    if (available <= 0) {
                        dst[dstOffset + done] = (int) valueAt(absolute, Integer.BYTES);
                        done++;
                        continue;
                    }
                    final int count = Math.min(len - done, available);
                    for (int i = 0; i < count; i++) {
                        dst[dstOffset + done + i] = buffer.getInt(index + i * Integer.BYTES);
                    }
                    done += count;
                }
                filePointer = start + bytes;
                return;
            } catch (IOException e) {
                fallback(e, offset + start);
            }
        }
        originalInput.seek(start);
        originalInput.readInts(dst, dstOffset, len);
        filePointer = start + bytes;
    }

    @Override
    public void readLongs(final long[] dst, final int dstOffset, final int len) throws IOException {
        ensureOpen();
        Objects.checkFromIndexSize(dstOffset, len, dst.length);
        final long bytes = (long) len * Long.BYTES;
        if (filePointer + bytes > length) {
            throw new EOFException("read past EOF: " + this);
        }
        final long start = filePointer;
        if (file.hasFailed() == false) {
            try {
                int done = 0;
                while (done < len) {
                    final long absolute = offset + start + (long) done * Long.BYTES;
                    final int index = fill(absolute);
                    final int available = (bufferValid - index) / Long.BYTES;
                    if (available <= 0) {
                        dst[dstOffset + done] = valueAt(absolute, Long.BYTES);
                        done++;
                        continue;
                    }
                    final int count = Math.min(len - done, available);
                    for (int i = 0; i < count; i++) {
                        dst[dstOffset + done + i] = buffer.getLong(index + i * Long.BYTES);
                    }
                    done += count;
                }
                filePointer = start + bytes;
                return;
            } catch (IOException e) {
                fallback(e, offset + start);
            }
        }
        originalInput.seek(start);
        originalInput.readLongs(dst, dstOffset, len);
        filePointer = start + bytes;
    }

    @Override
    public void readFloats(final float[] dst, final int dstOffset, final int len) throws IOException {
        ensureOpen();
        Objects.checkFromIndexSize(dstOffset, len, dst.length);
        final long bytes = (long) len * Float.BYTES;
        if (filePointer + bytes > length) {
            throw new EOFException("read past EOF: " + this);
        }
        final long start = filePointer;
        if (file.hasFailed() == false) {
            try {
                int done = 0;
                while (done < len) {
                    final long absolute = offset + start + (long) done * Float.BYTES;
                    final int index = fill(absolute);
                    final int available = (bufferValid - index) / Float.BYTES;
                    if (available <= 0) {
                        dst[dstOffset + done] = Float.intBitsToFloat((int) valueAt(absolute, Float.BYTES));
                        done++;
                        continue;
                    }
                    final int count = Math.min(len - done, available);
                    for (int i = 0; i < count; i++) {
                        dst[dstOffset + done + i] = buffer.getFloat(index + i * Float.BYTES);
                    }
                    done += count;
                }
                filePointer = start + bytes;
                return;
            } catch (IOException e) {
                fallback(e, offset + start);
            }
        }
        originalInput.seek(start);
        originalInput.readFloats(dst, dstOffset, len);
        filePointer = start + bytes;
    }

    // A value that straddles the end of the buffer window is assembled from its bytes, which is the only case the
    // buffer's own little-endian reads cannot serve.
    private long valueAt(final long absolute, final int width) throws IOException {
        final int index = fill(absolute);
        if (bufferValid - index >= width) {
            return switch (width) {
                case Byte.BYTES -> buffer.get(index);
                case Short.BYTES -> buffer.getShort(index);
                case Integer.BYTES -> buffer.getInt(index);
                default -> buffer.getLong(index);
            };
        }
        final byte[] value = new byte[width];
        copyAt(absolute, value, 0, width);
        long assembled = 0L;
        for (int i = width - 1; i >= 0; i--) {
            assembled = (assembled << 8) | (value[i] & 0xFFL);
        }
        return assembled;
    }

    private void fallback(final IOException cause, final long absolute) {
        if (file.markFailed()) {
            log.error(
                "Direct I/O read of {} at offset {} failed, this file is read through the original input until it is opened again",
                file.path(),
                absolute,
                cause
            );
        }
    }

    private void copyAt(final long absolute, final byte[] dst, final int dstOffset, final int len) throws IOException {
        int done = 0;
        while (done < len) {
            final int index = fill(absolute + done);
            final int available = Math.min(len - done, bufferValid - index);
            buffer.get(index, dst, dstOffset + done, available);
            done += available;
        }
    }

    // Makes sure the buffer holds the byte at an absolute offset, from a hinted range or with one aligned positional
    // read, and returns that byte's index in the buffer.
    private int fill(final long absolute) throws IOException {
        if (hintsPending) {
            hintsPending = false;
            startBatch(absolute);
            batchFromCall = false;
        }
        final PrefetchRangeTask range = hintedRange(absolute);
        return range == null ? readThroughWindow(absolute) : readHinted(range, absolute);
    }

    // The batch's first read reads its own range here, so the other ranges go to the pool, in hint order, until the
    // queue is full. Ranges not submitted are read here when reached. The batch is dropped if no range covers this read
    // (the caller moved on) or the thread is interrupted (its next read closes the channel).
    private void startBatch(final long absolute) {
        if (hintedRange(absolute) == null || Thread.currentThread().isInterrupted()) {
            dropBatch();
            return;
        }
        final ExecutorService pool = DirectIOPrefetchExecutor.executor();
        if (pool == null) {
            // No pool before the plugin's createComponents, as in unit tests that build inputs without a node. The ranges
            // stay unclaimed, and each is read whole here when reached, as after a rejection.
            return;
        }
        try {
            for (final PrefetchRangeTask range : batch) {
                if (range.covers(absolute) == false) {
                    pool.execute(range);
                }
            }
        } catch (RejectedExecutionException e) {
            // The queue is full, or the node is stopping. The ranges not submitted are read here when reached, and the
            // pool's rejected count in the node stats shows how often this happens.
            log.debug(
                "The Direct I/O read pool rejected a prefetch of {}; the rest of the batch is read when reached: {}",
                file.path(),
                e.getMessage()
            );
        }
    }

    private PrefetchRangeTask hintedRange(final long absolute) {
        for (final PrefetchRangeTask range : batch) {
            if (range.covers(absolute)) {
                return range;
            }
        }
        return null;
    }

    // Reads a hinted range here if no pool thread claimed it, else uses the pool thread's bytes.
    private int readHinted(final PrefetchRangeTask range, final long absolute) throws IOException {
        if (range.claim()) {
            // Only run completes a range's future, so a range this thread claimed must leave the batch, or a later read
            // inside it would lose the claim and wait in get() for good.
            batch.remove(range);
            // At least bufferSize, as readThroughWindow reads, so a one-byte hint, such as IndexedDISI's, reads as much as
            // a read with no hint.
            return readIntoWindow(window(), range.start, Math.max(range.length, bufferSize), absolute);
        }
        try {
            return useStagedBuffer(range, range.get(), absolute);
        } catch (InterruptedException e) {
            // Keep the flag. A channel read on an interrupted thread closes the channel, so unless the window holds the
            // byte, the read below fails over to the original input, as any read on an interrupted thread does.
            Thread.currentThread().interrupt();
            dropBatch();
            return readThroughWindow(absolute);
        } catch (ExecutionException e) {
            // The read that called fill marks the file failed and reads the request again through the original input.
            throw new IOException("Direct I/O read of " + file.path() + " at " + range.start + " failed on the read pool", e.getCause());
        }
    }

    // A read no hinted range covers: from the window if it holds the byte, else one aligned read of the input's buffer size.
    private int readThroughWindow(final long absolute) throws IOException {
        final DirectIOWindow window = window();
        buffer = window.buffer(bufferSize, file.blockSize());
        final int inWindow = window.indexOf(id, absolute);
        if (inWindow >= 0) {
            bufferValid = window.valid();
            return inWindow;
        }
        return readIntoWindow(window, file.alignDown(absolute), bufferSize, absolute);
    }

    private int useStagedBuffer(final PrefetchRangeTask range, final ByteBuffer staged, final long absolute) throws IOException {
        final int index = (int) (absolute - range.start);
        if (index >= staged.limit()) {
            throw new IOException("Direct I/O read of " + file.path() + " at " + range.start + " returned " + staged.limit());
        }
        buffer = staged;
        bufferValid = staged.limit();
        return index;
    }

    // One aligned positional read into a window, and the index of the byte at an absolute offset in it.
    private int readIntoWindow(final DirectIOWindow window, final long alignedStart, final int bytes, final long absolute)
        throws IOException {
        buffer = window.buffer(bytes, file.blockSize());
        buffer.clear().limit(bytes);
        window.clear();
        bufferValid = 0;
        final int read = file.read(buffer, alignedStart);
        if (read <= 0) {
            throw new IOException("Direct I/O read of " + file.path() + " at " + alignedStart + " returned " + read);
        }
        final int index = (int) (absolute - alignedStart);
        if (index >= read) {
            throw new IOException(
                "Direct I/O read of " + file.path() + " at " + alignedStart + " returned " + read + ", need " + (index + 1)
            );
        }
        window.filled(id, alignedStart, read);
        bufferValid = read;
        return index;
    }

    // A random reader reads through one of its thread's two windows, a sequential one through its own.
    private DirectIOWindow window() {
        if (sequential == false) {
            return DirectIOWindow.forReader(id);
        }
        if (ownWindow == null) {
            ownWindow = new DirectIOWindow();
        }
        return ownWindow;
    }

    @Override
    public long getFilePointer() {
        return filePointer;
    }

    @Override
    public void seek(final long pos) throws IOException {
        ensureOpen();
        if (pos < 0 || pos > length) {
            throw new EOFException("seek past EOF: " + this);
        }
        filePointer = pos;
    }

    @Override
    public long length() {
        return length;
    }

    @Override
    public IndexInput slice(final String sliceDescription, final long sliceOffset, final long sliceLength) throws IOException {
        ensureOpen();
        if ((sliceLength | sliceOffset) < 0 || sliceLength > length - sliceOffset) {
            throw new IllegalArgumentException(
                "slice() " + sliceDescription + " out of bounds: offset=" + sliceOffset + ",length=" + sliceLength + ",fileLength=" + length
            );
        }
        return new DirectIOVectorIndexInput(
            getFullSliceDescription(sliceDescription),
            file,
            originalInput.slice(sliceDescription, sliceOffset, sliceLength),
            offset + sliceOffset,
            sliceLength,
            sequential,
            0L
        );
    }

    @Override
    public DirectIOVectorIndexInput clone() {
        ensureOpen();
        return new DirectIOVectorIndexInput(
            toString() + " [slice=clone]",
            file,
            originalInput.clone(),
            offset,
            length,
            sequential,
            filePointer
        );
    }

    /**
     * Returns the original input's random-access slice. Lucene reads a sparse field's ord-to-doc table and the jump
     * table of its docs-with-field bitmap through this, one value at a time, which here would be a device read per
     * lookup. Both are small next to the vectors.
     */
    @Override
    public RandomAccessInput randomAccessSlice(final long sliceOffset, final long sliceLength) throws IOException {
        ensureOpen();
        return originalInput.randomAccessSlice(sliceOffset, sliceLength);
    }

    @Override
    public void prefetch(final long prefetchOffset, final long prefetchLength) throws IOException {
        ensureOpen();
        Objects.checkFromIndexSize(prefetchOffset, prefetchLength, length);
        if (file.hasFailed()) {
            dropBatch();
            originalInput.prefetch(prefetchOffset, prefetchLength);
            return;
        }
        if (batchFromCall) {
            // The batch call named every vector the caller reads next, so a plain hint, such as one per vector from
            // Lucene's KnnVectorValues.prefetch, would only hold some of the same blocks again.
            return;
        }
        if (hintsPending == false) {
            // The first hint after a read starts a new batch, and drops what the last one left unread.
            dropBatch();
            hintsPending = true;
        }
        if (prefetchLength == 0) {
            // Holds nothing, but still ended the last batch, as any hint does.
            return;
        }
        hold(prefetchOffset, prefetchLength);
    }

    /**
     * Takes a batch of vector reads whole and holds the ranges this input will read for it. The call drops the last
     * batch, and the next read starts this one. Vectors close together share one range, which spans at most 128 KiB
     * of vector bytes. Under the {@code bytes} read profile a range also ends before a whole block that holds none of
     * the batch's vectors. Until the next read, plain {@link #prefetch} hints add nothing. Unless this file reads
     * through the original input, a batch past this input's end throws before anything is dropped or held.
     *
     * @return false, holding nothing, if this file reads through the original input
     */
    @Override
    public boolean prefetchVectors(final long baseOffset, final long vectorByteLength, final int[] sortedOrds, final int numOrds)
        throws IOException {
        ensureOpen();
        if (file.hasFailed()) {
            return false;
        }
        final long first = baseOffset + (long) sortedOrds[0] * vectorByteLength;
        final long end = baseOffset + (long) sortedOrds[numOrds - 1] * vectorByteLength + vectorByteLength;
        Objects.checkFromIndexSize(first, end - first, length);
        dropBatch();
        hintsPending = true;
        batchFromCall = true;
        final boolean skipsEmptyBlocks = file.readProfile() == DirectIOReadProfile.BYTES;
        final long block = file.blockSize();
        long groupStart = first;
        long groupEnd = first + vectorByteLength;
        for (int i = 1; i < numOrds; i++) {
            final long start = baseOffset + (long) sortedOrds[i] * vectorByteLength;
            // Blocks are taken over the file offset, since a slice need not start on a block boundary.
            final boolean tooLong = start + vectorByteLength - groupStart > MAX_RANGE_BYTES;
            final boolean emptyBlock = skipsEmptyBlocks && (offset + start) / block > (offset + groupEnd - 1) / block + 1;
            if (tooLong || emptyBlock) {
                hold(groupStart, groupEnd - groupStart);
                groupStart = start;
            }
            groupEnd = start + vectorByteLength;
        }
        hold(groupStart, groupEnd - groupStart);
        return true;
    }

    // One aligned range for a hint or a group, held if it fits the range and batch limits.
    private void hold(final long prefetchOffset, final long prefetchLength) {
        final long start = file.alignDown(offset + prefetchOffset);
        final long span = file.alignUp(offset + prefetchOffset + prefetchLength) - start;
        // A group, from PrefetchHelper or the batch call, spans at most MAX_RANGE_BYTES, which aligned covers at most one more block.
        if (span <= MAX_RANGE_BYTES + file.blockSize() && batchBytes + span <= MAX_BATCH_BYTES) {
            batchBytes += span;
            batch.add(new PrefetchRangeTask(file, start, (int) span));
        } else {
            log.debug(
                "Direct I/O prefetch of {} at aligned offset {} for {} bytes is not held, past the {} byte range or {} byte batch limit",
                file.path(),
                start,
                span,
                MAX_RANGE_BYTES + file.blockSize(),
                MAX_BATCH_BYTES
            );
        }
    }

    // Claims every range, so a queued one never runs. A range a pool thread is reading finishes and is discarded.
    private void dropBatch() {
        batch.forEach(PrefetchRangeTask::claim);
        batch.clear();
        batchBytes = 0;
    }

    @Override
    public Optional<Boolean> isLoaded() {
        return Optional.empty();
    }

    @Override
    public void close() throws IOException {
        closed = true;
        dropBatch();
        buffer = null;
        ownWindow = null;
    }

    private void ensureOpen() {
        if (closed) {
            throw new AlreadyClosedException("this input is closed: " + this);
        }
    }
}
