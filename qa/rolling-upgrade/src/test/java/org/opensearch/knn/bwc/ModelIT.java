/*
 *  Copyright OpenSearch Contributors
 *  SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.bwc;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import org.apache.hc.core5.http.HttpHost;
import org.apache.hc.core5.http.ParseException;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.opensearch.client.Request;
import org.opensearch.client.Response;
import org.opensearch.client.ResponseException;
import org.opensearch.client.RestClient;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.core.xcontent.MediaTypeRegistry;
import org.opensearch.knn.indices.ModelState;

import static org.opensearch.knn.TestUtils.KNN_BWC_PREFIX;
import static org.opensearch.knn.common.KNNConstants.MODEL_ERROR;
import static org.opensearch.knn.common.KNNConstants.MODEL_STATE;

/**
 * Trains, reads, searches and deletes models through every node in each round of the rolling upgrade. Each model is
 * trained on the node that receives the request, so in a mixed cluster the model index writes and the model
 * metadata updates start on old and on upgraded nodes, with the cluster manager on either version.
 */
public class ModelIT extends AbstractRollingUpgradeTestCase {
    private static final String TRAINING_INDEX = KNN_BWC_PREFIX + "model-training";
    private static final String TRAINING_FIELD = "train-field";
    private static final String OLD_CLUSTER_MODEL = "bwc-model-old-cluster";
    private static final int DIMENSION = 4;
    private static final int NUM_DOCS = 100;
    private static final int ATTEMPTS = 60;

    public void testModelApisThroughEveryNode() throws Exception {
        switch (getClusterType()) {
            case OLD:
                createBasicKnnIndex(TRAINING_INDEX, TRAINING_FIELD, DIMENSION);
                bulkIngestRandomVectors(TRAINING_INDEX, TRAINING_FIELD, NUM_DOCS, DIMENSION);
                assertEquals(OLD_CLUSTER_MODEL, ModelState.CREATED.getName(), train(client(), OLD_CLUSTER_MODEL, null));
                assertModelApisThroughEveryNode("old");
                break;
            case MIXED:
                assertModelApisThroughEveryNode(isFirstMixedRound() ? "mixed-first" : "mixed-second");
                break;
            case UPGRADED:
                assertModelApisThroughEveryNode("upgraded");
                assertEquals(200, perform(client(), "DELETE", "/_plugins/_knn/models/" + OLD_CLUSTER_MODEL, null).status);
                deleteKNNIndex(TRAINING_INDEX);
                break;
        }
    }

    /**
     * Runs the model APIs through each node and fails with one line for each operation that failed, so a single run
     * shows which operations fail through which node versions.
     */
    private void assertModelApisThroughEveryNode(String round) throws Exception {
        Map<String, Map<String, Object>> nodes = nodes();
        String clusterManagerId = clusterManagerNodeId();
        Map<String, Object> clusterManager = nodes.get(clusterManagerId);
        List<String> failures = new ArrayList<>();
        try (RestClient managerClient = nodeClient(clusterManager)) {
            for (Map.Entry<String, Map<String, Object>> node : nodes.entrySet()) {
                String name = ((String) node.getValue().get("name")).toLowerCase(Locale.ROOT);
                String where = String.format(
                    Locale.ROOT,
                    "%s round, node %s on %s, cluster manager %s on %s",
                    round,
                    name,
                    node.getValue().get("version"),
                    clusterManager.get("name"),
                    clusterManager.get("version")
                );
                String trainedModel = "bwc-model-" + round + "-trained-through-" + name;
                String deletedModel = "bwc-model-" + round + "-deleted-through-" + name;
                // Trained on the cluster manager, so the delete through this node is checked even if training through it fails.
                assertEquals(where, ModelState.CREATED.getName(), train(managerClient, deletedModel, clusterManagerId));
                List<String> nodeFailures;
                try (RestClient nodeClient = nodeClient(node.getValue())) {
                    nodeFailures = modelApiFailures(nodeClient, node.getKey(), trainedModel, deletedModel);
                }
                logger.info("{}: {}", where, nodeFailures.isEmpty() ? "train, get, search and delete passed" : nodeFailures);
                nodeFailures.forEach(failure -> failures.add(where + ": " + failure));
            }
        }
        assertTrue(String.join("\n", failures), failures.isEmpty());
    }

    /**
     * Trains a model on the node behind the client, gets the old cluster model, searches the models and deletes a model
     * through that node.
     *
     * @return one entry for each operation that failed, with its response
     */
    private List<String> modelApiFailures(RestClient nodeClient, String nodeId, String trainedModel, String deletedModel) throws Exception {
        List<String> failures = new ArrayList<>();
        String state = train(nodeClient, trainedModel, nodeId);
        if (!ModelState.CREATED.getName().equals(state)) {
            failures.add("train ended with " + state);
        }
        Result get = perform(nodeClient, "GET", "/_plugins/_knn/models/" + OLD_CLUSTER_MODEL, null);
        if (get.status != 200) {
            failures.add("get of the old cluster model returned " + get);
        }
        String byId = "{\"query\":{\"ids\":{\"values\":[\"" + deletedModel + "\"]}}}";
        Result search = perform(nodeClient, "POST", "/_plugins/_knn/models/_search", byId);
        if (search.status != 200 || !search.body.contains("\"_id\":\"" + deletedModel + "\"")) {
            failures.add("search returned " + search);
        }
        Result delete = perform(nodeClient, "DELETE", "/_plugins/_knn/models/" + deletedModel, null);
        if (delete.status != 200) {
            failures.add("delete returned " + delete);
        } else {
            Result deleted = perform(nodeClient, "GET", "/_plugins/_knn/models/" + deletedModel, null);
            if (deleted.status != 404) {
                failures.add("get after delete returned " + deleted);
            }
        }
        return failures;
    }

    /**
     * Trains a model and waits until training ends.
     *
     * @param nodeId the node to train on, or null to let k-NN choose
     * @return the final model state, or the response of the request that failed
     */
    private String train(RestClient nodeClient, String modelId, String nodeId) throws Exception {
        String body = XContentFactory.jsonBuilder()
            .startObject()
            .field("training_index", TRAINING_INDEX)
            .field("training_field", TRAINING_FIELD)
            .field("dimension", DIMENSION)
            .field("description", "rolling upgrade model test")
            .field("method", xContentBuilderToMap(getModelMethodBuilder()))
            .endObject()
            .toString();
        String path = "/_plugins/_knn/models/" + modelId + "/_train" + (nodeId == null ? "" : "?preference=" + nodeId);
        Result train = perform(nodeClient, "POST", path, body);
        if (train.status != 200) {
            return "train request " + train;
        }
        for (int attempt = 0; attempt < ATTEMPTS; attempt++) {
            Result get = perform(nodeClient, "GET", "/_plugins/_knn/models/" + modelId, null);
            if (get.status != 200) {
                return "get while training " + get;
            }
            Map<String, Object> model = createParser(MediaTypeRegistry.getDefaultMediaType().xContent(), get.body).map();
            String state = (String) model.get(MODEL_STATE);
            if (ModelState.FAILED.getName().equals(state)) {
                return state + ": " + model.get(MODEL_ERROR);
            }
            if (!ModelState.TRAINING.getName().equals(state)) {
                return state;
            }
            Thread.sleep(1000);
        }
        return "training after " + ATTEMPTS + " seconds";
    }

    private String clusterManagerNodeId() throws IOException {
        return (String) entityAsMap(client().performRequest(new Request("GET", "/_cluster/state/cluster_manager_node"))).get(
            "cluster_manager_node"
        );
    }

    @SuppressWarnings("unchecked")
    private Map<String, Map<String, Object>> nodes() throws IOException {
        return (Map<String, Map<String, Object>>) entityAsMap(client().performRequest(new Request("GET", "/_nodes/http"))).get("nodes");
    }

    private RestClient nodeClient(Map<String, Object> node) throws IOException {
        return buildClient(restClientSettings(), new HttpHost[] { httpHost(node) });
    }

    @SuppressWarnings("unchecked")
    private HttpHost httpHost(Map<String, Object> node) {
        String address = (String) ((Map<String, Object>) node.get("http")).get("publish_address");
        int colon = address.lastIndexOf(':');
        // An IPv6 publish address is written in brackets, which HttpHost does not accept in a host name.
        String host = address.substring(0, colon).replace("[", "").replace("]", "");
        return new HttpHost(getProtocol(), host, Integer.parseInt(address.substring(colon + 1)));
    }

    private static Result perform(RestClient nodeClient, String method, String path, String body) throws IOException {
        Request request = new Request(method, path);
        if (body != null) {
            request.setJsonEntity(body);
        }
        Response response;
        try {
            response = nodeClient.performRequest(request);
        } catch (ResponseException e) {
            response = e.getResponse();
        }
        try {
            String entity = response.getEntity() == null ? "" : EntityUtils.toString(response.getEntity());
            return new Result(response.getStatusLine().getStatusCode(), entity);
        } catch (ParseException e) {
            throw new IOException(e);
        }
    }

    private record Result(int status, String body) {
        @Override
        public String toString() {
            return status + " " + body;
        }
    }
}
