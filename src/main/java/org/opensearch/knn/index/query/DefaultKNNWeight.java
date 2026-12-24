/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.query;

import lombok.extern.log4j.Log4j2;
import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.SegmentReader;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.search.Weight;
import org.apache.lucene.util.Version;
import org.opensearch.common.xcontent.XContentHelper;
import org.opensearch.common.xcontent.json.JsonXContent;
import org.opensearch.knn.common.FieldInfoExtractor;
import org.opensearch.knn.common.LeafReaderUtil;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.codec.util.KNNCodecUtil;
import org.opensearch.knn.index.engine.KNNEngine;
import org.opensearch.knn.index.memory.NativeMemoryAllocation;
import org.opensearch.knn.index.memory.NativeMemoryCacheManager;
import org.opensearch.knn.index.memory.NativeMemoryEntryContext;
import org.opensearch.knn.index.memory.NativeMemoryLoadStrategy;
import org.opensearch.knn.jni.JNIService;
import org.opensearch.knn.index.codec.util.NativeMemoryCacheKeyHelper;

import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;

import org.apache.lucene.util.BitSet;

import static org.opensearch.knn.common.KNNConstants.KNN_ENGINE;
import static org.opensearch.knn.common.KNNConstants.METHOD_PARAMETER_EF_SEARCH;
import static org.opensearch.knn.common.KNNConstants.MODEL_ID;
import static org.opensearch.knn.common.KNNConstants.PARAMETERS;
import static org.opensearch.knn.index.util.IndexUtil.getParametersAtLoading;
import static org.opensearch.knn.plugin.stats.KNNCounter.GRAPH_QUERY_ERRORS;

/**
 * Calculates query weights and builds query scorers.
 * Internally, it interacts with native memory and relies heavily on a native library.
 */
@Log4j2
public class DefaultKNNWeight extends KNNWeight {
    // Filtered Faiss HNSW computes about 7 to 11 distances per unit of ef_search, so exact search over the filter
    // is cheaper once ef_search exceeds a tenth of the filter cardinality
    static final int FILTERED_DISTANCES_PER_EF_SEARCH = 10;

    private final NativeMemoryCacheManager nativeMemoryCacheManager;

    public DefaultKNNWeight(KNNQuery query, float boost, Weight filterWeight) {
        super(query, boost, filterWeight);
        this.nativeMemoryCacheManager = NativeMemoryCacheManager.getInstance();
    }

    @Override
    protected TopDocs doANNSearch(
        final LeafReaderContext context,
        final SegmentReader reader,
        final FieldInfo fieldInfo,
        final SpaceType spaceType,
        final KNNEngine knnEngine,
        final VectorDataType vectorDataType,
        final byte[] quantizedVector,
        final float[] transformedVector,
        final String modelId,
        final BitSet filterIdsBitSet,
        final int cardinality,
        final int k
    ) throws IOException {
        final List<String> engineFiles = KNNCodecUtil.getEngineFiles(
            knnEngine.getExtension(),
            knnQuery.getField(),
            reader.getSegmentInfo().info
        );
        final String vectorIndexFileName = engineFiles.get(0);
        final String cacheKey = NativeMemoryCacheKeyHelper.constructCacheKey(vectorIndexFileName, reader.getSegmentInfo().info);

        final Version segmentLuceneVersion = reader.getSegmentInfo().info.getVersion();
        final SegmentLevelQuantizationInfo segmentLevelQuantizationInfo = SegmentLevelQuantizationInfo.build(
            reader,
            fieldInfo,
            knnQuery.getField()
        );

        // We need to first get index allocation
        NativeMemoryAllocation indexAllocation;
        try {
            indexAllocation = loadGraph(
                reader,
                cacheKey,
                spaceType,
                knnEngine,
                knnQuery,
                vectorDataType,
                quantizedVector,
                segmentLevelQuantizationInfo,
                modelId,
                context
            );
        } catch (ExecutionException e) {
            GRAPH_QUERY_ERRORS.increment();
            throw new RuntimeException(e);
        }

        // From cardinality select different filterIds type
        FilterIdsSelector filterIdsSelector = FilterIdsSelector.getFilterIdSelector(filterIdsBitSet, cardinality);
        long[] filterIds = filterIdsSelector.getFilterIds();
        FilterIdsSelector.FilterIdsSelectorType filterType = filterIdsSelector.getFilterType();
        // Now that we have the allocation, we need to readLock it
        indexAllocation.readLock();
        try {
            indexAllocation.incRef();
        } catch (IllegalStateException e) {
            indexAllocation.readUnlock();
            log.error("[KNN] Exception when allocation getting evicted: ", e);
            throw new RuntimeException("Failed to do kNN search when vector data structures getting evicted ", e);
        }
        KNNQueryResult[] results;
        try {
            if (indexAllocation.isClosed()) {
                throw new RuntimeException("Index has already been closed");
            }
            final int[] parentIds = getParentIdsArray(context);
            if (k > 0) {
                final Map<String, ?> methodParameters = filterIdsBitSet != null && cardinality > 0 && knnEngine == KNNEngine.FAISS
                    ? scaleEfSearchForFilter(knnQuery.getMethodParameters(), fieldInfo, k, cardinality, reader.maxDoc())
                    : knnQuery.getMethodParameters();
                if (knnQuery.getVectorDataType() == VectorDataType.BINARY
                    || quantizedVector != null && quantizationService.getVectorDataTypeForTransfer(fieldInfo) == VectorDataType.BINARY) {
                    results = JNIService.queryBinaryIndex(
                        indexAllocation.getMemoryAddress(),
                        // TODO: In the future, quantizedVector can have other data types than byte
                        quantizedVector == null ? knnQuery.getByteQueryVector() : quantizedVector,
                        k,
                        methodParameters,
                        knnEngine,
                        filterIds,
                        filterType.getValue(),
                        parentIds
                    );
                } else {
                    results = JNIService.queryIndex(
                        indexAllocation.getMemoryAddress(),
                        transformedVector == null ? knnQuery.getQueryVector() : transformedVector,
                        k,
                        methodParameters,
                        knnEngine,
                        filterIds,
                        filterType.getValue(),
                        parentIds
                    );
                }
            } else {
                results = JNIService.radiusQueryIndex(
                    indexAllocation.getMemoryAddress(),
                    knnQuery.getQueryVector(),
                    knnQuery.getRadius(),
                    knnQuery.getMethodParameters(),
                    knnEngine,
                    knnQuery.getContext().getMaxResultWindow(),
                    filterIds,
                    filterType.getValue(),
                    parentIds
                );
            }
        } catch (Exception e) {
            GRAPH_QUERY_ERRORS.increment();
            throw new RuntimeException(e);
        } finally {
            indexAllocation.readUnlock();
            indexAllocation.decRef();
        }

        TopApproxKnnCollector collector = new TopApproxKnnCollector(
            k > 0 ? k : knnQuery.getContext().getMaxResultWindow(),
            knnEngine,
            quantizedVector != null ? SpaceType.HAMMING : spaceType
        );
        for (KNNQueryResult knnQueryResult : results) {
            collector.incVisitedCount(1);
            collector.collect(knnQueryResult.getId(), knnQueryResult.getScore());
        }
        TopDocs topDocs = collector.topDocs();
        addExplainIfRequired(results, knnEngine, spaceType);
        return topDocs;
    }

    @Override
    protected boolean isFilteredAnnSearchCostlierThanExact(final LeafReaderContext context, final int filterCardinality, final int k) {
        final SegmentReader reader = LeafReaderUtil.tryGetSegmentReader(context.reader());
        // ANN of a filter that matches every doc is not filtered, and radial search has no k to scale ef_search by
        if (reader == null || k <= 0 || knnQuery.getRadius() != null || filterCardinality >= reader.maxDoc()) {
            return false;
        }
        final FieldInfo fieldInfo = FieldInfoExtractor.getFieldInfo(reader, knnQuery.getField());
        if (fieldInfo == null
            || fieldInfo.getAttribute(MODEL_ID) != null
            || KNNEngine.getEngine(fieldInfo.attributes().getOrDefault(KNN_ENGINE, KNNEngine.DEFAULT.getName())) != KNNEngine.FAISS) {
            return false;
        }
        return isExactSearchCheaperThanFilteredAnn(knnQuery.getMethodParameters(), fieldInfo, k, filterCardinality, reader.maxDoc());
    }

    /**
     * Whether the ef_search a filtered Faiss HNSW search would use, after {@link #scaleEfSearchForFilter}, is large
     * enough that scoring every filtered doc computes fewer distances.
     */
    static boolean isExactSearchCheaperThanFilteredAnn(
        final Map<String, ?> methodParameters,
        final FieldInfo fieldInfo,
        final int k,
        final int cardinality,
        final int maxDoc
    ) {
        final Map<String, ?> scaled = scaleEfSearchForFilter(methodParameters, fieldInfo, k, cardinality, maxDoc);
        final Object efSearch = scaled == null ? null : scaled.get(METHOD_PARAMETER_EF_SEARCH);
        return efSearch != null && ((Number) efSearch).longValue() * FILTERED_DISTANCES_PER_EF_SEARCH > cardinality;
    }

    /**
     * Faiss HNSW counts filtered-out nodes toward ef_search, so a filter that accepts a fraction of the segment's docs
     * only finds about that fraction of ef_search accepted candidates, and recall drops (k-NN#3606). This returns the
     * method parameters with ef_search raised to min(ceil(k / selectivity), cardinality), so the queue is expected to hold
     * k accepted docs, where selectivity is cardinality / maxDoc. It never lowers the ef_search Faiss would otherwise use,
     * so queries that already raised ef_search for their filters search as before.
     *
     * @return method parameters with the scaled ef_search, or the given parameters if ef_search cannot be resolved
     */
    static Map<String, ?> scaleEfSearchForFilter(
        final Map<String, ?> methodParameters,
        final FieldInfo fieldInfo,
        final int k,
        final int cardinality,
        final int maxDoc
    ) {
        Number efSearch = methodParameters == null ? null : (Number) methodParameters.get(METHOD_PARAMETER_EF_SEARCH);
        if (efSearch == null) {
            efSearch = getBuildTimeEfSearch(fieldInfo);
        }
        if (efSearch == null) {
            return methodParameters;
        }
        // Faiss raises ef_search to at least k, see resolveHNSWEfSearch in faiss_wrapper.cpp
        final long ef = Math.max(efSearch.intValue(), k);
        final long efForKAccepted = Math.min(((long) k * maxDoc + cardinality - 1) / cardinality, cardinality);
        final Map<String, Object> scaled = methodParameters == null ? new HashMap<>() : new HashMap<>(methodParameters);
        // When cardinality < ef this keeps ef: lowering it below what Faiss would use can only cost recall
        scaled.put(METHOD_PARAMETER_EF_SEARCH, (int) Math.max(ef, efForKAccepted));
        return scaled;
    }

    /**
     * The ef_search stored in the Faiss graph, which Faiss uses when the query has none. Null when the field has no
     * ef_search parameter (IVF, model based and legacy fields).
     */
    @SuppressWarnings("unchecked")
    private static Number getBuildTimeEfSearch(final FieldInfo fieldInfo) {
        final String parameters = fieldInfo.attributes().get(PARAMETERS);
        if (parameters == null) {
            return null;
        }
        final Object methodParameters = XContentHelper.convertToMap(JsonXContent.jsonXContent, parameters, false).get(PARAMETERS);
        return methodParameters instanceof Map ? (Number) ((Map<String, Object>) methodParameters).get(METHOD_PARAMETER_EF_SEARCH) : null;
    }

    /**
     * Loads the graph from native memory.
     */
    protected NativeMemoryAllocation loadGraph(
        final SegmentReader reader,
        String cacheKey,
        final SpaceType spaceType,
        final KNNEngine knnEngine,
        final KNNQuery knnQuery,
        final VectorDataType vectorDataType,
        final byte[] quantizedVector,
        final SegmentLevelQuantizationInfo segmentLevelQuantizationInfo,
        final String modelId,
        LeafReaderContext context
    ) throws ExecutionException, IOException {
        return nativeMemoryCacheManager.get(
            new NativeMemoryEntryContext.IndexEntryContext(
                reader.directory(),
                cacheKey,
                NativeMemoryLoadStrategy.IndexLoadStrategy.getInstance(),
                getParametersAtLoading(
                    spaceType,
                    knnEngine,
                    knnQuery.getIndexName(),
                    // TODO: In the future, more vector data types will be supported with quantization
                    quantizedVector == null ? vectorDataType : VectorDataType.BINARY,
                    segmentLevelQuantizationInfo
                ),
                knnQuery.getIndexName(),
                modelId
            ),
            true
        );
    }
}
