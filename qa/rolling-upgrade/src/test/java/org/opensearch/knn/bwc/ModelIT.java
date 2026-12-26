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
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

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
import static org.opensearch.knn.index.KNNSettings.MODEL_INDEX_NUMBER_OF_REPLICAS;

/**
 * Trains, reads, searches and deletes models through every node in each mixed and upgraded round of the rolling
 * upgrade. Each model is trained on the node that receives the request, so in a mixed cluster the model index writes
 * and the model metadata updates start on old and on upgraded nodes, with the cluster manager on either version.
 * The old cluster round creates no model, so the first mixed round can create the model index from an upgraded node
 * while the cluster manager is still on the BWC version.
 */
public class ModelIT extends AbstractRollingUpgradeTestCase {
    private static final String TRAINING_INDEX = KNN_BWC_PREFIX + "model-training";
    private static final String TRAINING_FIELD = "train-field";
    private static final String INDEX_CREATING_MODEL = "bwc-model-creates-the-model-index";
    private static final String OLD_NODE_MODEL = "bwc-model-from-an-old-node";
    private static final List<String> ROUNDS = List.of("mixed-first", "mixed-second", "upgraded");
    private static final int DIMENSION = 4;
    private static final int NUM_DOCS = 100;

    public void testModelApisThroughEveryNode() throws Exception {
        List<String> failures = new ArrayList<>();
        switch (getClusterType()) {
            case OLD:
                createBasicKnnIndex(TRAINING_INDEX, TRAINING_FIELD, DIMENSION);
                bulkIngestRandomVectors(TRAINING_INDEX, TRAINING_FIELD, NUM_DOCS, DIMENSION);
                break;
            case MIXED:
                if (isFirstMixedRound()) {
                    createModelIndexFromAnUpgradedNode(failures);
                    assertModelApisThroughEveryNode(ROUNDS.get(0), failures);
                } else {
                    assertModelApisThroughEveryNode(ROUNDS.get(1), failures);
                }
                break;
            case UPGRADED:
                assertModelApisThroughEveryNode(ROUNDS.get(2), failures);
                deleteAllModels(failures);
                deleteKNNIndex(TRAINING_INDEX);
                break;
        }
        assertTrue(String.join("\n", failures), failures.isEmpty());
    }

    /**
     * Trains the first model of the cluster through the upgraded node, so that node creates the model index while the
     * cluster manager is on the BWC version. Then trains a model through an old node for the later get checks.
     */
    private void createModelIndexFromAnUpgradedNode(List<String> failures) throws Exception {
        Map<String, Map<String, Object>> nodes = nodes();
        Map<String, Object> clusterManager = nodes.get(clusterManagerNodeId());
        // Only one node is upgraded, and it rejoins after the other nodes have chosen the cluster manager.
        assertEquals("cluster manager " + clusterManager.get("name"), bwcVersion(), clusterManager.get("version"));
        Map.Entry<String, Map<String, Object>> upgraded = nodes.entrySet()
            .stream()
            .filter(node -> !bwcVersion().equals(node.getValue().get("version")))
            .findFirst()
            .orElseThrow();
        Map.Entry<String, Map<String, Object>> old = nodes.entrySet()
            .stream()
            .filter(node -> bwcVersion().equals(node.getValue().get("version")))
            .findFirst()
            .orElseThrow();
        // A primary on the upgraded node cannot get a replica on an older node, so the model index is created without
        // a replica, and the other tests of this round still find the cluster green.
        updateClusterSettings(MODEL_INDEX_NUMBER_OF_REPLICAS, 0);
        try (RestClient upgradedClient = nodeClient(upgraded.getValue())) {
            String state = train(upgradedClient, INDEX_CREATING_MODEL, upgraded.getKey());
            if (!ModelState.CREATED.getName().equals(state)) {
                failures.add(
                    "mixed-first round, model index created through " + upgraded.getValue().get("name") + ": train ended with " + state
                );
            }
        } finally {
            updateClusterSettings(MODEL_INDEX_NUMBER_OF_REPLICAS, null);
        }
        try (RestClient oldClient = nodeClient(old.getValue())) {
            assertEquals(OLD_NODE_MODEL, ModelState.CREATED.getName(), train(oldClient, OLD_NODE_MODEL, old.getKey()));
        }
    }

    /**
     * Runs the model APIs through each node and adds one entry to {@code failures} for each operation that failed, so
     * a single run shows which operations fail through which node versions.
     */
    private void assertModelApisThroughEveryNode(String round, List<String> failures) throws Exception {
        Map<String, Map<String, Object>> nodes = nodes();
        String clusterManagerId = clusterManagerNodeId();
        Map<String, Object> clusterManager = nodes.get(clusterManagerId);
        try (RestClient managerClient = nodeClient(clusterManager)) {
            for (Map.Entry<String, Map<String, Object>> node : nodes.entrySet()) {
                String name = nodeName(node.getValue());
                String where = String.format(
                    Locale.ROOT,
                    "%s round, node %s on %s, cluster manager %s on %s",
                    round,
                    name,
                    node.getValue().get("version"),
                    clusterManager.get("name"),
                    clusterManager.get("version")
                );
                // Trained on the cluster manager, so the delete through this node is checked even if training through it fails.
                String setup = train(managerClient, deletedModel(round, name), clusterManagerId);
                List<String> nodeFailures;
                try (RestClient nodeClient = nodeClient(node.getValue())) {
                    nodeFailures = modelApiFailures(nodeClient, node.getKey(), round, name, ModelState.CREATED.getName().equals(setup));
                }
                if (!ModelState.CREATED.getName().equals(setup)) {
                    nodeFailures.add(0, "training the model to delete through the cluster manager ended with " + setup);
                }
                logger.info("{}: {}", where, nodeFailures.isEmpty() ? "train, get, search and delete passed" : nodeFailures);
                nodeFailures.forEach(failure -> failures.add(where + ": " + failure));
            }
        }
    }

    /** Deletes every model that this test trained; a model whose training failed earlier is already reported. */
    private void deleteAllModels(List<String> failures) throws Exception {
        List<String> modelIds = new ArrayList<>(List.of(INDEX_CREATING_MODEL, OLD_NODE_MODEL));
        for (Map<String, Object> node : nodes().values()) {
            ROUNDS.forEach(round -> modelIds.add(trainedModel(round, nodeName(node))));
        }
        for (String modelId : modelIds) {
            Result delete = perform(client(), "DELETE", "/_plugins/_knn/models/" + modelId, null);
            if (delete.status != 200 && delete.status != 404) {
                failures.add("cleanup: delete of " + modelId + " returned " + delete);
            }
        }
    }

    /**
     * Trains a model on the node behind the client, gets the model from an old node, searches the models and deletes a
     * model through that node.
     *
     * @param deletable false when the model to delete could not be trained, so the search and delete checks are skipped
     * @return one entry for each operation that failed, with its response
     */
    private List<String> modelApiFailures(RestClient nodeClient, String nodeId, String round, String name, boolean deletable)
        throws Exception {
        List<String> failures = new ArrayList<>();
        String state = train(nodeClient, trainedModel(round, name), nodeId);
        if (!ModelState.CREATED.getName().equals(state)) {
            failures.add("train ended with " + state);
        }
        Result get = perform(nodeClient, "GET", "/_plugins/_knn/models/" + OLD_NODE_MODEL, null);
        if (get.status != 200) {
            failures.add("get of the model from an old node returned " + get);
        }
        if (!deletable) {
            return failures;
        }
        String deletedModel = deletedModel(round, name);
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
        AtomicReference<String> result = new AtomicReference<>();
        try {
            assertBusy(() -> {
                Result get = perform(nodeClient, "GET", "/_plugins/_knn/models/" + modelId, null);
                if (get.status != 200) {
                    result.set("get while training " + get);
                    return;
                }
                Map<String, Object> model = createParser(MediaTypeRegistry.getDefaultMediaType().xContent(), get.body).map();
                String state = (String) model.get(MODEL_STATE);
                assertNotEquals("still training", ModelState.TRAINING.getName(), state);
                result.set(ModelState.FAILED.getName().equals(state) ? state + ": " + model.get(MODEL_ERROR) : state);
            }, 60, TimeUnit.SECONDS);
        } catch (AssertionError e) {
            return "training after 60 seconds";
        }
        return result.get();
    }

    private static String trainedModel(String round, String name) {
        return "bwc-model-" + round + "-trained-through-" + name;
    }

    private static String deletedModel(String round, String name) {
        return "bwc-model-" + round + "-deleted-through-" + name;
    }

    private static String nodeName(Map<String, Object> node) {
        return ((String) node.get("name")).toLowerCase(Locale.ROOT);
    }

    /** The OpenSearch version of the old nodes, as the nodes API reports it. */
    private String bwcVersion() {
        return getBWCVersion().orElseThrow().replace("-SNAPSHOT", "");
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
