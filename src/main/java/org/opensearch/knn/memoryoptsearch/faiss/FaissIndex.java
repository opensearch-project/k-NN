/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch.faiss;

import lombok.Getter;
import lombok.Setter;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorEncoding;
import org.apache.lucene.store.DataAccessHint;
import org.apache.lucene.store.IndexInput;
import org.opensearch.knn.index.KNNVectorSimilarityFunction;
import org.opensearch.knn.index.SpaceType;

import java.io.IOException;

/**
 * A FAISS index file consists of multiple logical sections, each beginning with four bytes indicating an index type. A section may contain
 * a nested section or vector storage, forming a tree structure with a top-level index as the starting point.
 * For example, for `float[]` vectors with the L2 metric, the top-level index is `IxMp`, which contains an HNSW graph as a nested index
 * (`IHNf`). The graph, in turn, uses flat vectors as storage (`IHNf`).
 * <p>
 * FYI : Faiss <a href="https://github.com/facebookresearch/faiss/blob/main/faiss/Index.h">index.h</a>
 */
@Getter
public abstract class FaissIndex {
    // Section name written by Faiss when IO_FLAG_SKIP_STORAGE is set (e.g., Faiss SQ (for 1 bit) skips flat vector storage).
    static final String NULL_INDEX_TYPE = "null";

    // Index type name
    protected String indexType;
    // Vector dimension
    protected int dimension;
    // Total number of vectors saved within this index.
    protected int totalNumberOfVectors;
    // Space type used to index vectors in this index.
    @Setter
    protected SpaceType spaceType;

    public FaissIndex(final String indexType) {
        this.indexType = indexType;
    }

    /**
     * Recursively parse sections in a FAISS index file and map each section to a {@link FaissIndex}.
     * If an unsupported section is encountered, {@link UnsupportedFaissIndexException} will be thrown.
     * The first four bytes of each section represent an index type name. The index type is read first,
     * and {@link IndexTypeToFaissIndexMapping} is then used to delegate section loading to the corresponding {@link FaissIndex} subtype
     * implementation.
     * When a "null" section name is encountered (e.g., Faiss SQ (for 1 bit) where storage was skipped via IO_FLAG_SKIP_STORAGE),
     * this method returns {@link FaissEmptyIndex#INSTANCE}. The caller is responsible for replacing it
     * with a concrete flat index (e.g., via {@link FaissFlatIndexFactory}).
     *
     * @param input Input stream to a FAISS index
     * @return Top level {@link FaissIndex}, or {@link FaissEmptyIndex#INSTANCE} if a "null" section is encountered.
     * @throws IOException
     */
    public static FaissIndex load(IndexInput input) throws IOException {
        final String indexType = FaissIndexLoadUtils.readIndexType(input);
        if (NULL_INDEX_TYPE.equals(indexType)) {
            return FaissEmptyIndex.INSTANCE;
        }
        final FaissIndex faissIndex = IndexTypeToFaissIndexMapping.getFaissIndex(indexType);
        faissIndex.doLoad(input);
        return faissIndex;
    }

    protected abstract void doLoad(IndexInput input) throws IOException;

    protected void readCommonHeader(IndexInput readStream) throws IOException {
        dimension = readStream.readInt();
        totalNumberOfVectors = Math.toIntExact(readStream.readLong());
        // consume 2 dummy deprecated fields.
        readStream.readLong();
        readStream.readLong();

        // We don't use this field
        final boolean isTrained = readStream.readByte() == 1;

        final int metricTypeIndex = readStream.readInt();
        if (metricTypeIndex == 0) {
            spaceType = SpaceType.INNER_PRODUCT;
        } else if (metricTypeIndex == 1) {
            spaceType = SpaceType.L2;
        } else {
            throw new IllegalStateException("Partial loading does not support metric type index=" + metricTypeIndex + " from FAISS.");
        }
    }

    /**
     * Returns the vector encoding scheme indicating how vectors are stored internally, either as Byte or Float.
     *
     * @return Vector encoding, Byte or Float.
     */
    public abstract VectorEncoding getVectorEncoding();

    /**
     * A similarity function is required to calculate the similarity with a query vector.
     *
     * @return Similarity function.
     */
    public KNNVectorSimilarityFunction getVectorSimilarityFunction() {
        return spaceType.getKnnVectorSimilarityFunction();
    }

    /**
     * This method returns an accessor for random float vectors.
     *
     * @param indexInput Input stream to a FAISS index file.
     * @return Float vector random accessor.
     * @throws IOException
     */
    public abstract FloatVectorValues getFloatValues(IndexInput indexInput) throws IOException;

    /**
     * Returns an accessor for float vectors with the given {@link DataAccessHint} (e.g.
     * {@link DataAccessHint#SEQUENTIAL} for warmup scans).
     */
    public FloatVectorValues getFloatValues(IndexInput indexInput, DataAccessHint access) throws IOException {
        return getFloatValues(indexInput);
    }

    /**
     * This method returns an accessor for random byte vectors.
     *
     * @param indexInput Input stream to a FAISS index file
     * @return Byte vector random accessor.
     * @throws IOException
     */
    public abstract ByteVectorValues getByteValues(IndexInput indexInput) throws IOException;
}
