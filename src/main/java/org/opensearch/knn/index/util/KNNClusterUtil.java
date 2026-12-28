/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.util;

import lombok.AccessLevel;
import lombok.NoArgsConstructor;
import lombok.NonNull;
import lombok.Setter;
import lombok.extern.log4j.Log4j2;
import org.apache.logging.log4j.Level;
import org.opensearch.Version;
import org.opensearch.action.IndicesRequest;
import org.opensearch.cluster.metadata.IndexMetadata;
import org.opensearch.cluster.metadata.IndexNameExpressionResolver;
import org.opensearch.cluster.service.ClusterService;
import org.opensearch.core.index.Index;
import org.opensearch.search.pipeline.SearchPipelineService;

import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Collectors;

/**
 * Class abstracts information related to underlying OpenSearch cluster
 */
@NoArgsConstructor(access = AccessLevel.PRIVATE)
@Log4j2
public class KNNClusterUtil {

    private ClusterService clusterService;
    private static KNNClusterUtil instance;
    private IndexNameExpressionResolver indexNameExpressionResolver;
    private final AtomicBoolean minVersionFailureLogged = new AtomicBoolean();
    @Setter
    private SearchPipelineService searchPipelineService;

    /**
     * Return instance of the cluster context, must be initialized first for proper usage
     * @return instance of cluster context
     */
    public static synchronized KNNClusterUtil instance() {
        if (instance == null) {
            instance = new KNNClusterUtil();
        }
        return instance;
    }

    /**
     * Initializes instance of cluster context by injecting dependencies
     * @param clusterService
     * @param indexNameExpressionResolver
     */
    public void initialize(final ClusterService clusterService, final IndexNameExpressionResolver indexNameExpressionResolver) {
        this.clusterService = clusterService;
        this.indexNameExpressionResolver = indexNameExpressionResolver;
    }

    /**
     * Return minimal OpenSearch version based on all nodes currently discoverable in the cluster
     * @return minimal installed OpenSearch version, default to Version.CURRENT which is typically the latest version
     */
    public Version getClusterMinVersion() {
        try {
            Version minVersion = this.clusterService.state().getNodes().getMinNodeVersion();
            minVersionFailureLogged.compareAndSet(true, false);
            return minVersion;
        } catch (Exception exception) {
            // This runs on hot paths, so each period of failures logs WARN once and DEBUG after that.
            Level level = minVersionFailureLogged.compareAndSet(false, true) ? Level.WARN : Level.DEBUG;
            log.log(
                level,
                "Failed to get cluster minimum node version, returning current node version {} instead",
                Version.CURRENT,
                exception
            );
            return Version.CURRENT;
        }
    }

    /**
     *
     * @param searchRequest
     * @return IndexMetadata of the indices of the search request
     */
    public List<IndexMetadata> getIndexMetadataList(@NonNull final IndicesRequest searchRequest) {
        final Index[] concreteIndices = this.indexNameExpressionResolver.concreteIndices(clusterService.state(), searchRequest);
        return Arrays.stream(concreteIndices)
            .map(concreteIndex -> clusterService.state().metadata().index(concreteIndex))
            .collect(Collectors.toList());
    }

    /**
     * Check if the system generated search processor factory is enabled or not
     * @param factoryName name of the factory
     * @return If the factory is enabled or not
     */
    public boolean isSystemGeneratedSearchFactoryEnabled(String factoryName) {
        if (searchPipelineService == null) {
            throw new IllegalStateException("search pipeline service is not initialized in the KNN cluster util.");
        }
        return searchPipelineService.isSystemGeneratedFactoryEnabled(factoryName);
    }
}
