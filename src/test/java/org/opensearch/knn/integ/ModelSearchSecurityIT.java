/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.integ;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.List;
import java.util.Map;

import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.junit.After;
import org.junit.Before;
import org.opensearch.client.Request;
import org.opensearch.client.RequestOptions;
import org.opensearch.client.Response;
import org.opensearch.client.ResponseException;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.knn.KNNRestTestCase;
import org.opensearch.knn.plugin.KNNPlugin;

import static org.junit.Assume.assumeTrue;
import static org.opensearch.knn.common.KNNConstants.MODELS;

/**
 * Checks that a user with only the model search permission gets model metadata, and that a model search cannot read
 * an index that the user has no permission on.
 */
public class ModelSearchSecurityIT extends KNNRestTestCase {
    private static final String USER = "knn_model_search_it_user";
    private static final String PASSWORD = "KnnModelSearchIntegrationTest123!";
    private static final String OTHER_INDEX = "knn-model-search-it-other";
    private static final String TRAINING_INDEX = "knn-model-search-it-train";
    private String modelId;
    private static final String SEARCH_PATH = String.join("/", KNNPlugin.KNN_BASE_URI, MODELS, "_search");

    @Before
    public void createUserAndData() throws Exception {
        assumeTrue("Security plugin is required for model search security tests", isHttps());
        put(
            "/_plugins/_security/api/roles/" + USER,
            Map.of(
                "cluster_permissions",
                List.of("cluster:admin/knn_search_model_action"),
                "index_permissions",
                List.of(),
                "tenant_permissions",
                List.of()
            )
        );
        put("/_plugins/_security/api/internalusers/" + USER, Map.of("password", PASSWORD, "opendistro_security_roles", List.of(USER)));
        put("/" + OTHER_INDEX + "/_doc/1?refresh=true", Map.of("vals", List.of("training", "created", "failed")));
        modelId = "knn-model-search-it-" + randomAlphaOfLength(8).toLowerCase(java.util.Locale.ROOT);
        createBasicKnnIndex(TRAINING_INDEX, "train-field", 4);
        ingestDataAndTrainModel(modelId, TRAINING_INDEX, "train-field", 4, "model search security test");
    }

    @After
    public void removeUserAndData() throws Exception {
        if (isHttps()) {
            deleteIfPresent("/_plugins/_security/api/internalusers/" + USER);
            deleteIfPresent("/_plugins/_security/api/roles/" + USER);
            deleteIfPresent("/" + OTHER_INDEX);
        }
    }

    /** The user is refused the other index directly, and reads model metadata through model search. */
    public void testTheUserSearchesModelsButNotTheOtherIndex() throws Exception {
        ResponseException direct = expectThrows(ResponseException.class, () -> asUser(new Request("GET", "/" + OTHER_INDEX + "/_doc/1")));
        assertEquals(403, direct.getResponse().getStatusLine().getStatusCode());

        Request search = new Request("POST", SEARCH_PATH);
        search.setJsonEntity("{\"_source\":{\"excludes\":[\"model_blob\"]},\"query\":{\"match_all\":{}}}");
        String body = EntityUtils.toString(asUser(search).getEntity());
        assertTrue(body, body.contains(modelId));
    }

    /** A terms lookup on the other index is refused before the model index is searched. */
    public void testATermsLookupOnTheOtherIndexIsRefused() throws Exception {
        Request search = new Request("POST", SEARCH_PATH);
        search.setJsonEntity("{\"query\":{\"terms\":{\"state\":{\"index\":\"" + OTHER_INDEX + "\",\"id\":\"1\",\"path\":\"vals\"}}}}");
        ResponseException refused = expectThrows(ResponseException.class, () -> asUser(search));
        assertEquals(400, refused.getResponse().getStatusLine().getStatusCode());
        String body = EntityUtils.toString(refused.getResponse().getEntity());
        assertTrue(body, body.contains("model search does not accept terms query with a lookup"));
    }

    /** A more_like_this query that names a document of the other index is refused before the search. */
    public void testAMoreLikeThisOnTheOtherIndexIsRefused() throws Exception {
        Request search = new Request("POST", SEARCH_PATH);
        search.setJsonEntity(
            "{\"query\":{\"more_like_this\":{\"fields\":[\"state\"],\"like\":[{\"_index\":\""
                + OTHER_INDEX
                + "\",\"_id\":\"1\"}],\"min_term_freq\":1,\"min_doc_freq\":1}}}"
        );
        ResponseException refused = expectThrows(ResponseException.class, () -> asUser(search));
        assertEquals(400, refused.getResponse().getStatusLine().getStatusCode());
        String body = EntityUtils.toString(refused.getResponse().getEntity());
        assertTrue(body, body.contains("model search does not accept query [more_like_this]"));
    }

    private Response asUser(Request request) throws IOException {
        String credentials = Base64.getEncoder().encodeToString((USER + ":" + PASSWORD).getBytes(StandardCharsets.UTF_8));
        request.setOptions(RequestOptions.DEFAULT.toBuilder().addHeader("Authorization", "Basic " + credentials).build());
        return adminClient().performRequest(request);
    }

    private void put(String path, Map<String, Object> body) throws Exception {
        Request request = new Request("PUT", path);
        request.setJsonEntity(XContentFactory.jsonBuilder().map(body).toString());
        adminClient().performRequest(request);
    }

    private void deleteIfPresent(String path) throws IOException {
        try {
            adminClient().performRequest(new Request("DELETE", path));
        } catch (ResponseException error) {
            if (error.getResponse().getStatusLine().getStatusCode() != 404) {
                throw error;
            }
        }
    }
}
