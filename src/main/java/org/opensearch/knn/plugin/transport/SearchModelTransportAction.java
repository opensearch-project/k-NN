/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The OpenSearch Contributors require contributions made to
 * this file be licensed under the Apache-2.0 license or a
 * compatible open source license.
 *
 * Modifications Copyright OpenSearch Contributors. See
 * GitHub history for details.
 */

package org.opensearch.knn.plugin.transport;

import org.opensearch.core.action.ActionListener;
import org.opensearch.action.search.SearchRequest;
import org.opensearch.action.search.SearchResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.action.support.HandledTransportAction;
import org.opensearch.common.inject.Inject;
import org.opensearch.knn.indices.ModelDao;
import org.opensearch.tasks.Task;
import org.opensearch.transport.TransportService;

import java.io.IOException;
import java.util.Optional;

public class SearchModelTransportAction extends HandledTransportAction<SearchRequest, SearchResponse> {
    /** Starts the message for a model search that the allowlist refuses. */
    static final String REFUSED_PART_MESSAGE = "model search does not accept ";

    private ModelDao modelDao;

    @Inject
    public SearchModelTransportAction(TransportService transportService, ActionFilters actionFilters) {
        this(transportService, actionFilters, ModelDao.OpenSearchKNNModelDao.getInstance());
    }

    SearchModelTransportAction(TransportService transportService, ActionFilters actionFilters, ModelDao modelDao) {
        super(SearchModelAction.NAME, transportService, actionFilters, SearchRequest::new);
        this.modelDao = modelDao;
    }

    @Override
    protected void doExecute(Task task, SearchRequest request, ActionListener<SearchResponse> listener) {
        Optional<String> refusedPart = ModelSearchCheck.refusedPart(request);
        if (refusedPart.isPresent()) {
            listener.onFailure(
                new IllegalArgumentException(
                    REFUSED_PART_MESSAGE + refusedPart.get() + "; use only " + ModelSearchCheck.ACCEPTED_FIELDS_TEXT
                )
            );
            return;
        }
        try {
            this.modelDao.search(request, listener);
        } catch (IOException e) {
            listener.onFailure(e);
        }
    }
}
