/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.remoteindexbuild.model;

import lombok.Getter;
import lombok.experimental.SuperBuilder;
import org.opensearch.core.xcontent.XContentBuilder;

import java.io.IOException;

import static org.opensearch.remoteindexbuild.constants.KNNRemoteConstants.ALGORITHM_PARAMETERS;
import static org.opensearch.remoteindexbuild.constants.KNNRemoteConstants.METHOD_PARAMETER_EF_CONSTRUCTION;
import static org.opensearch.remoteindexbuild.constants.KNNRemoteConstants.METHOD_PARAMETER_EF_SEARCH;
import static org.opensearch.remoteindexbuild.constants.KNNRemoteConstants.METHOD_PARAMETER_M;
import static org.opensearch.remoteindexbuild.constants.KNNRemoteConstants.METHOD_PARAMETER_PROJECT_LINK_TO_BASE_LAYER;

@SuperBuilder
@Getter
public class RemoteFaissHNSWIndexParameters extends RemoteIndexParameters {
    int m;
    int efConstruction;
    int efSearch;
    /**
     * Whether the service links clusters that the GPU-built graph leaves disconnected. Services that do not know the
     * parameter ignore it.
     */
    boolean projectLinkToBaseLayer;

    @Override
    void addAlgorithmParameters(XContentBuilder builder) throws IOException {
        builder.startObject(ALGORITHM_PARAMETERS);
        builder.field(METHOD_PARAMETER_M, m);
        builder.field(METHOD_PARAMETER_EF_CONSTRUCTION, efConstruction);
        builder.field(METHOD_PARAMETER_EF_SEARCH, efSearch);
        builder.field(METHOD_PARAMETER_PROJECT_LINK_TO_BASE_LAYER, projectLinkToBaseLayer);
        builder.endObject();
    }
}
