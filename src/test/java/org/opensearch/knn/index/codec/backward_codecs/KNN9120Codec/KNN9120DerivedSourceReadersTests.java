/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.backward_codecs.KNN9120Codec;

import lombok.SneakyThrows;
import org.apache.lucene.codecs.DocValuesProducer;
import org.apache.lucene.codecs.FieldsProducer;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.codecs.NormsProducer;
import org.apache.lucene.codecs.StoredFieldsReader;
import org.apache.lucene.store.AlreadyClosedException;
import org.mockito.Mock;
import org.opensearch.knn.KNNTestCase;

import java.util.List;

import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;

public class KNN9120DerivedSourceReadersTests extends KNNTestCase {

    @Mock
    private KnnVectorsReader mockKnnVectorsReader;
    @Mock
    private DocValuesProducer mockDocValuesProducer;
    @Mock
    private FieldsProducer mockFieldsProducer;
    @Mock
    private NormsProducer mockNormsProducer;
    @Mock
    private StoredFieldsReader mockDelegate;

    private KNN9120DerivedSourceReaders readers;

    @SneakyThrows
    public void testClose() {
        readers = newReaders();
        readers.close();
        verify(mockKnnVectorsReader).close();
        verify(mockDocValuesProducer).close();
        verify(mockFieldsProducer).close();
        verify(mockNormsProducer).close();
    }

    @SneakyThrows
    public void testCloneDoesNotClose() {
        readers = newReaders();
        KNN9120DerivedSourceReaders clone = readers.clone();
        clone.close(); // should be no-op
        verify(mockKnnVectorsReader, never()).close();
        verify(mockDocValuesProducer, never()).close();
        verify(mockFieldsProducer, never()).close();
        verify(mockNormsProducer, never()).close();
    }

    @SneakyThrows
    public void testCloseIsIdempotent() {
        readers = newReaders();
        readers.close();
        readers.close();
        verify(mockKnnVectorsReader, times(1)).close();
    }

    @SneakyThrows
    public void testCloneAfterCloseThrows() {
        readers = newReaders();
        readers.close();
        expectThrows(AlreadyClosedException.class, () -> readers.clone());
    }

    /**
     * Reproduces the production sequence behind issue #3458: OpenSearch caches the reader returned by
     * {@code getSequentialStoredFieldsReader()} - a clone of the segment's owning stored fields reader - on the
     * scroll context, and {@code ScrollContext.close()} closes every cached reader. Closing that clone must not
     * close the vector readers shared with the segment core, otherwise any other read of the same segment fails
     * with AlreadyClosedException on the .vec slice.
     */
    @SneakyThrows
    public void testClosingClonedStoredFieldsReaderKeepsSharedReadersOpen() {
        readers = newReaders();
        KNN9120DerivedSourceStoredFieldsReader owningReader = new KNN9120DerivedSourceStoredFieldsReader(
            mockDelegate,
            List.of(),
            readers,
            null
        );

        StoredFieldsReader clone = owningReader.clone();
        clone.close();

        verify(mockKnnVectorsReader, never()).close();
        verify(mockDocValuesProducer, never()).close();
        verify(mockFieldsProducer, never()).close();
        verify(mockNormsProducer, never()).close();
    }

    private KNN9120DerivedSourceReaders newReaders() {
        return new KNN9120DerivedSourceReaders(mockKnnVectorsReader, mockDocValuesProducer, mockFieldsProducer, mockNormsProducer);
    }
}
