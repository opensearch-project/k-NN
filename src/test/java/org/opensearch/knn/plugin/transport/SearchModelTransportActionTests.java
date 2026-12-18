/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.plugin.transport;

import org.opensearch.action.search.SearchRequest;
import org.opensearch.action.search.SearchResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.core.action.ActionListener;
import org.opensearch.index.query.TermsQueryBuilder;
import org.opensearch.indices.TermsLookup;
import org.opensearch.knn.indices.ModelDao;
import org.opensearch.search.builder.SearchSourceBuilder;
import org.opensearch.test.OpenSearchTestCase;
import org.opensearch.transport.TransportService;
import org.mockito.ArgumentCaptor;

import java.util.Set;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.same;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;

/** Tests that the model search runs only the requests that the allowlist accepts. */
public class SearchModelTransportActionTests extends OpenSearchTestCase {

    private SearchModelTransportAction action(ModelDao modelDao) {
        return new SearchModelTransportAction(mock(TransportService.class), new ActionFilters(Set.of()), modelDao);
    }

    /** An accepted request reaches the model index. */
    @SuppressWarnings("unchecked")
    public void testAnAcceptedRequestIsSearched() throws Exception {
        ModelDao modelDao = mock(ModelDao.class);
        ActionListener<SearchResponse> listener = mock(ActionListener.class);
        SearchRequest request = new SearchRequest().source(new SearchSourceBuilder().fetchSource(false));

        action(modelDao).doExecute(null, request, listener);

        verify(modelDao).search(same(request), same(listener));
    }

    /** A refused request fails with the refused part and never reaches the model index. */
    @SuppressWarnings("unchecked")
    public void testARefusedRequestIsNotSearched() {
        ModelDao modelDao = mock(ModelDao.class);
        ActionListener<SearchResponse> listener = mock(ActionListener.class);
        SearchRequest request = new SearchRequest().source(
            new SearchSourceBuilder().query(new TermsQueryBuilder("state", new TermsLookup("other", "1", "vals")))
        );

        action(modelDao).doExecute(null, request, listener);

        ArgumentCaptor<Exception> failure = ArgumentCaptor.forClass(Exception.class);
        verify(listener).onFailure(failure.capture());
        assertTrue(failure.getValue() instanceof IllegalArgumentException);
        assertEquals(
            SearchModelTransportAction.REFUSED_PART_MESSAGE
                + "terms query with a lookup; use only "
                + ModelSearchCheck.ACCEPTED_FIELDS_TEXT,
            failure.getValue().getMessage()
        );
        verifyNoInteractions(modelDao);
        verify(listener, org.mockito.Mockito.never()).onResponse(any());
    }
}
