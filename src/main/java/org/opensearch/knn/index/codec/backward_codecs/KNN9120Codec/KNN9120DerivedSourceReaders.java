/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.backward_codecs.KNN9120Codec;

import lombok.Getter;
import org.apache.lucene.codecs.DocValuesProducer;
import org.apache.lucene.codecs.FieldsProducer;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.NormsProducer;
import org.apache.lucene.store.AlreadyClosedException;
import org.apache.lucene.util.IOUtils;
import org.opensearch.common.Nullable;

import java.io.Closeable;
import java.io.IOException;

/**
 * Class holds the readers necessary to implement derived source. Important to note that if a segment does not have
 * any of these fields, the values will be null. Caller needs to check if these are null before using.
 *
 * <p><b>Lifecycle:</b> mirrors {@link org.opensearch.knn.index.codec.derivedsource.DerivedSourceReaders}. The owning
 * instance (created via the public constructor) is responsible for closing the underlying readers. Cloned instances
 * (via {@link #clone()}) are non-owning: their {@link #close()} is a no-op, so only the original instance drives
 * resource cleanup. Calling {@link #clone()} on a closed owning instance throws {@link AlreadyClosedException}.
 */
@Getter
public final class KNN9120DerivedSourceReaders implements Cloneable, Closeable {
    @Nullable
    private final KnnVectorsReader knnVectorsReader;
    @Nullable
    private final DocValuesProducer docValuesProducer;
    @Nullable
    private final FieldsProducer fieldsProducer;
    @Nullable
    private final NormsProducer normsProducer;
    private final Closeable onClose;
    private boolean closed;

    /**
     * Creates an owning instance. Closing this instance will close all underlying readers.
     */
    public KNN9120DerivedSourceReaders(
        KnnVectorsReader knnVectorsReader,
        DocValuesProducer docValuesProducer,
        FieldsProducer fieldsProducer,
        NormsProducer normsProducer
    ) {
        this(
            knnVectorsReader,
            docValuesProducer,
            fieldsProducer,
            normsProducer,
            () -> IOUtils.close(knnVectorsReader, docValuesProducer, fieldsProducer, normsProducer)
        );
    }

    private KNN9120DerivedSourceReaders(
        KnnVectorsReader knnVectorsReader,
        DocValuesProducer docValuesProducer,
        FieldsProducer fieldsProducer,
        NormsProducer normsProducer,
        Closeable onClose
    ) {
        this.knnVectorsReader = knnVectorsReader;
        this.docValuesProducer = docValuesProducer;
        this.fieldsProducer = fieldsProducer;
        this.normsProducer = normsProducer;
        this.onClose = onClose;
    }

    /**
     * Returns a non-owning shallow clone sharing the same underlying readers. The cloned instance's
     * {@link #close()} is a no-op, so closing a clone - which OpenSearch does for the reader it caches on a
     * scroll context, and Lucene does not do for merge instances
     * (see <a href="https://github.com/apache/lucene/blob/main/lucene/core/src/java/org/apache/lucene/index/IndexWriter.java#L3372">IndexWriter</a>) -
     * leaves the segment's shared readers open.
     *
     * @return a non-owning {@code KNN9120DerivedSourceReaders} sharing the same underlying readers.
     */
    @Override
    public KNN9120DerivedSourceReaders clone() {
        ensureOpen();
        return new KNN9120DerivedSourceReaders(knnVectorsReader, docValuesProducer, fieldsProducer, normsProducer, () -> {});
    }

    /**
     * Closes the underlying readers if this is an owning instance. No-op for cloned instances.
     */
    @Override
    public void close() throws IOException {
        if (!closed) {
            onClose.close();
            closed = true;
        }
    }

    /**
     * Throws {@link AlreadyClosedException} if this instance has been closed.
     */
    private void ensureOpen() {
        if (closed) {
            throw new AlreadyClosedException("DerivedSourceReaders is already closed");
        }
    }
}
