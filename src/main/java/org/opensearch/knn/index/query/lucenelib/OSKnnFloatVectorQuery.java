/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.query.lucenelib;

import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.QueryTimeout;
import org.apache.lucene.search.AcceptDocs;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.search.knn.KnnCollectorManager;
import org.opensearch.knn.index.query.rescore.RescoreContext;

import java.io.IOException;

/**
 * OpenSearch wrapper around Lucene's KnnByteVectorQuery that customizes
 * result merging to honor the original k parameter for queries with float vectors.
 *
 * <p>This wrapper ensures that when merging results from multiple segments, only the top k
 * documents are returned, maintaining consistency with OpenSearch's k-NN query behavior.
 */
public final class OSKnnFloatVectorQuery extends KnnFloatVectorQuery {
    private final int k;
    private final int rescoreK;

    public OSKnnFloatVectorQuery(
        final String fieldName,
        final float[] floatQueryVector,
        final int luceneK,
        final Query filterQuery,
        final int k,
        final int rescoreK
    ) {
        super(fieldName, floatQueryVector, luceneK, filterQuery);
        this.k = k;
        this.rescoreK = rescoreK;
    }

    @Override
    protected TopDocs approximateSearch(
        LeafReaderContext context,
        AcceptDocs acceptDocs,
        int visitedLimit,
        KnnCollectorManager knnCollectorManager
    ) throws IOException {
        final TopDocs perLeafResult = super.approximateSearch(context, acceptDocs, visitedLimit, knnCollectorManager);
        LuceneKnnStatsRecorder.recordApproximate(perLeafResult);
        return perLeafResult;
    }

    @Override
    protected TopDocs exactSearch(LeafReaderContext context, DocIdSetIterator acceptIterator, QueryTimeout queryTimeout)
        throws IOException {
        final TopDocs perLeafResult = super.exactSearch(context, acceptIterator, queryTimeout);
        LuceneKnnStatsRecorder.recordExact(perLeafResult);
        return perLeafResult;
    }

    @Override
    protected TopDocs mergeLeafResults(TopDocs[] perLeafResults) {
        if (rescoreK != RescoreContext.NO_RESCORE_NEEDED) {
            // When rescoring is enabled, merge to oversampled k (rescore budget) rather than the
            // full luceneK which may have been expanded by ef_search.
            return TopDocs.merge(rescoreK, perLeafResults);
        }
        // Merge all segment level results and take top k from it
        return TopDocs.merge(k, perLeafResults);
    }

}
