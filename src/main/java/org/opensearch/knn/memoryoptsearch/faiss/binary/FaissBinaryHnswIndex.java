/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch.faiss.binary;

import lombok.Getter;
import lombok.Setter;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.store.DataAccessHint;
import org.apache.lucene.store.IndexInput;
import org.opensearch.knn.memoryoptsearch.faiss.FaissEmptyIndex;
import org.opensearch.knn.memoryoptsearch.faiss.FaissHNSW;
import org.opensearch.knn.memoryoptsearch.faiss.FaissHNSWProvider;
import org.opensearch.knn.memoryoptsearch.faiss.FaissIndex;
import org.opensearch.knn.memoryoptsearch.faiss.FaissIndexLoadUtils;

import java.io.IOException;

/**
 * HNSW graph having a binary storage internally in Faiss index file.
 * <p>
 * Faiss - <a href="https://github.com/facebookresearch/faiss/blob/main/faiss/IndexBinaryHNSW.h">...</a>
 */
public class FaissBinaryHnswIndex extends FaissBinaryIndex implements FaissHNSWProvider {
    public static final String IBHF = "IBHf";

    @Getter
    protected FaissHNSW faissHnsw;
    // TODO : This should be changed to SetOnce<FaissBinaryIndex>
    @Getter
    @Setter
    protected FaissBinaryIndex storage;

    public FaissBinaryHnswIndex(final String indexType, final FaissHNSW faissHnsw) {
        super(indexType);
        this.faissHnsw = faissHnsw;
    }

    /**
     * Partial load binary HNSW index via the provided {@link IndexInput}.
     * <p>
     * Faiss - <a href="https://github.com/facebookresearch/faiss/blob/main/faiss/impl/index_read.cpp#L1381">...</a>
     *
     * @param input
     * @throws IOException
     */
    @Override
    protected void doLoad(IndexInput input) throws IOException {
        // Read common binary index header
        readBinaryCommonHeader(input);

        // Partial load HNSW graph
        faissHnsw.load(input, getTotalNumberOfVectors());

        // Partial load storage
        final FaissIndex maybeEmptyStorage = FaissIndex.load(input);
        if (FaissEmptyIndex.isEmptyIndex(maybeEmptyStorage) == false) {
            storage = FaissIndexLoadUtils.toBinaryIndex(maybeEmptyStorage);
        }
    }

    @Override
    public VectorEncoding getVectorEncoding() {
        return storage.getVectorEncoding();
    }

    @Override
    public FloatVectorValues getFloatValues(IndexInput indexInput) throws IOException {
        return storage.getFloatValues(indexInput);
    }

    @Override
    public FloatVectorValues getFloatValues(IndexInput indexInput, DataAccessHint access) throws IOException {
        return storage.getFloatValues(indexInput, access);
    }

    @Override
    public ByteVectorValues getByteValues(IndexInput indexInput) throws IOException {
        return storage.getByteValues(indexInput);
    }
}
