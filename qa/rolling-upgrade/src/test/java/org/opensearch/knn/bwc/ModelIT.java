/*
 *  Copyright OpenSearch Contributors
 *  SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.bwc;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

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
import static org.opensearch.knn.common.KNNConstants.DIMENSION;
import static org.opensearch.knn.common.KNNConstants.KNN_METHOD;
import static org.opensearch.knn.common.KNNConstants.MODEL_DESCRIPTION;
import static org.opensearch.knn.common.KNNConstants.MODEL_ERROR;
import static org.opensearch.knn.common.KNNConstants.MODEL_STATE;
import static org.opensearch.knn.common.KNNConstants.TRAIN_FIELD_PARAMETER;
import static org.opensearch.knn.common.KNNConstants.TRAIN_INDEX_PARAMETER;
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
    private static final String MIXED_FIRST = "mixed-first";
    private static final String MIXED_SECOND = "mixed-second";
    private static final String UPGRADED = "upgraded";
    private static final List<String> ROUNDS = List.of(MIXED_FIRST, MIXED_SECOND, UPGRADED);
    private static final int DIMENSION_VALUE = 4;
    private static final int NUM_DOCS = 100;

    private String trainBody;

    public void testModelApisThroughEveryNode() throws Exception {
        List<String> failures = new ArrayList<>();
        trainBody = buildTrainBody();
        switch (getClusterType()) {
            case OLD:
                createBasicKnnIndex(TRAINING_INDEX, TRAINING_FIELD, DIMENSION_VALUE);
                bulkIngestRandomVectors(TRAINING_INDEX, TRAINING_FIELD, NUM_DOCS, DIMENSION_VALUE);
                break;
            case MIXED:
                if (isFirstMixedRound()) {
                    createModelIndexFromAnUpgradedNode(failures);
                    assertModelApisThroughEveryNode(MIXED_FIRST, failures);
                } else {
                    assertModelApisThroughEveryNode(MIXED_SECOND, failures);
                }
                break;
            case UPGRADED:
                assertModelApisThroughEveryNode(UPGRADED, failures);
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
        Map<Boolean, List<String>> nodeIdsByOld = nodes.entrySet()
            .stream()
            .collect(
                Collectors.partitioningBy(
                    node -> bwcVersion().equals(node.getValue().get("version")),
                    Collectors.mapping(Map.Entry::getKey, Collectors.toList())
                )
            );
        String upgradedId = nodeIdsByOld.get(false).get(0);
        String oldId = nodeIdsByOld.get(true).get(0);
        // A primary on the upgraded node cannot get a replica on an older node, so the model index is created without
        // a replica, and the other tests of this round still find the cluster green.
        // The model index keeps 0 replicas for the rest of the run, which no later round needs.
        updateClusterSettings(MODEL_INDEX_NUMBER_OF_REPLICAS, 0);
        try (RestClient upgradedClient = nodeClient(nodes.get(upgradedId))) {
            String state = trainAndWait(upgradedClient, INDEX_CREATING_MODEL, upgradedId);
            if (!created(state)) {
                failures.add(MIXED_FIRST + " round, model index created through " + nodes.get(upgradedId).get("name") + ": " + state);
            }
        } finally {
            updateClusterSettings(MODEL_INDEX_NUMBER_OF_REPLICAS, null);
        }
        try (RestClient oldClient = nodeClient(nodes.get(oldId))) {
            assertEquals(OLD_NODE_MODEL, ModelState.CREATED.getName(), trainAndWait(oldClient, OLD_NODE_MODEL, oldId));
        }
    }

    /**
     * Runs the model APIs through each node and adds one entry to {@code failures} for each operation that failed, so
     * a single run shows which operations fail through which node versions.
     * <p>
     * k-NN trains one model at a time on a node, so each node trains one model, all at once. Each node then deletes
     * the model of the next node, so the delete through a node does not depend on training through that node.
     */
    private void assertModelApisThroughEveryNode(String round, List<String> failures) throws Exception {
        Map<String, Map<String, Object>> nodes = nodes();
        Map<String, Object> clusterManager = nodes.get(clusterManagerNodeId());
        List<String> nodeIds = new ArrayList<>(nodes.keySet());
        Map<String, RestClient> clients = new LinkedHashMap<>();
        try {
            for (String nodeId : nodeIds) {
                clients.put(nodeId, nodeClient(nodes.get(nodeId)));
            }
            Map<String, String> states = new HashMap<>();
            for (String nodeId : nodeIds) {
                String modelId = trainedModel(round, nodeName(nodes.get(nodeId)));
                Result train = startTraining(clients.get(nodeId), modelId, nodeId);
                if (train.status != 200) {
                    states.put(modelId, "train request " + train);
                }
            }
            awaitTraining(clients, nodes, round, states);

            for (int i = 0; i < nodeIds.size(); i++) {
                String nodeId = nodeIds.get(i);
                String name = nodeName(nodes.get(nodeId));
                String where = String.format(
                    Locale.ROOT,
                    "%s round, node %s on %s, cluster manager %s on %s",
                    round,
                    name,
                    nodes.get(nodeId).get("version"),
                    clusterManager.get("name"),
                    clusterManager.get("version")
                );
                String trained = trainedModel(round, name);
                String deleteTarget = trainedModel(round, nodeName(nodes.get(nodeIds.get((i + 1) % nodeIds.size()))));
                List<String> nodeFailures = modelApiFailures(
                    clients.get(nodeId),
                    states.get(trained),
                    deleteTarget,
                    created(states.get(deleteTarget))
                );
                logger.info("{}: {}", where, nodeFailures.isEmpty() ? "train, get, search and delete passed" : nodeFailures);
                nodeFailures.forEach(failure -> failures.add(where + ": " + failure));
            }
        } finally {
            for (RestClient client : clients.values()) {
                client.close();
            }
        }
    }

    /**
     * Checks the training result of the node behind the client, then gets the model from an old node, searches for
     * the delete target and deletes it through that node.
     *
     * @param trainedState the final state of the model trained through this node, or why it failed
     * @param deletable false when the delete target could not be trained; its failure is reported for its own node
     * @return one entry for each operation that failed, with its response
     */
    private List<String> modelApiFailures(RestClient nodeClient, String trainedState, String deleteTarget, boolean deletable)
        throws Exception {
        List<String> failures = new ArrayList<>();
        if (!created(trainedState)) {
            failures.add("train ended with " + trainedState);
        }
        Result get = perform(nodeClient, "GET", "/_plugins/_knn/models/" + OLD_NODE_MODEL, null);
        if (get.status != 200) {
            failures.add("get of the model from an old node returned " + get);
        }
        if (!deletable) {
            return failures;
        }
        String byId = "{\"query\":{\"ids\":{\"values\":[\"" + deleteTarget + "\"]}}}";
        Result search = perform(nodeClient, "POST", "/_plugins/_knn/models/_search", byId);
        if (search.status != 200 || !search.body.contains("\"_id\":\"" + deleteTarget + "\"")) {
            failures.add("search returned " + search);
        }
        Result delete = perform(nodeClient, "DELETE", "/_plugins/_knn/models/" + deleteTarget, null);
        if (delete.status != 200) {
            failures.add("delete returned " + delete);
        } else {
            Result deleted = perform(nodeClient, "GET", "/_plugins/_knn/models/" + deleteTarget, null);
            if (deleted.status != 404) {
                failures.add("get after delete returned " + deleted);
            }
        }
        return failures;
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
     * Waits in one assertBusy until no model of this round is still training, and records the final state of each,
     * or why it could not be read.
     */
    private void awaitTraining(
        Map<String, RestClient> clients,
        Map<String, Map<String, Object>> nodes,
        String round,
        Map<String, String> states
    ) throws Exception {
        try {
            assertBusy(() -> {
                for (Map.Entry<String, RestClient> client : clients.entrySet()) {
                    String modelId = trainedModel(round, nodeName(nodes.get(client.getKey())));
                    if (states.containsKey(modelId)) {
                        continue;
                    }
                    String state = finalState(client.getValue(), modelId);
                    assertNotNull(modelId + " is still training", state);
                    states.put(modelId, state);
                }
            }, 60, TimeUnit.SECONDS);
        } catch (AssertionError e) {
            for (Map<String, Object> node : nodes.values()) {
                states.putIfAbsent(trainedModel(round, nodeName(node)), "training after 60 seconds");
            }
        }
    }

    /** Trains a model on the given node and waits until training ends. */
    private String trainAndWait(RestClient nodeClient, String modelId, String nodeId) throws Exception {
        Result train = startTraining(nodeClient, modelId, nodeId);
        if (train.status != 200) {
            return "train request " + train;
        }
        String[] state = new String[1];
        try {
            assertBusy(() -> {
                state[0] = finalState(nodeClient, modelId);
                assertNotNull(modelId + " is still training", state[0]);
            }, 60, TimeUnit.SECONDS);
        } catch (AssertionError e) {
            return "training after 60 seconds";
        }
        return state[0];
    }

    private Result startTraining(RestClient nodeClient, String modelId, String nodeId) throws IOException {
        return perform(nodeClient, "POST", "/_plugins/_knn/models/" + modelId + "/_train?preference=" + nodeId, trainBody);
    }

    /** Returns the final state of the model, the failure that ended training or reading it, or null while it trains. */
    private String finalState(RestClient nodeClient, String modelId) throws IOException {
        Result get = perform(nodeClient, "GET", "/_plugins/_knn/models/" + modelId, null);
        if (get.status != 200) {
            return "get while training " + get;
        }
        Map<String, Object> model = createParser(MediaTypeRegistry.getDefaultMediaType().xContent(), get.body).map();
        String state = (String) model.get(MODEL_STATE);
        if (ModelState.TRAINING.getName().equals(state)) {
            return null;
        }
        return ModelState.FAILED.getName().equals(state) ? state + ": " + model.get(MODEL_ERROR) : state;
    }

    private String buildTrainBody() throws IOException {
        return XContentFactory.jsonBuilder()
            .startObject()
            .field(TRAIN_INDEX_PARAMETER, TRAINING_INDEX)
            .field(TRAIN_FIELD_PARAMETER, TRAINING_FIELD)
            .field(DIMENSION, DIMENSION_VALUE)
            .field(MODEL_DESCRIPTION, "rolling upgrade model test")
            .field(KNN_METHOD, xContentBuilderToMap(getModelMethodBuilder()))
            .endObject()
            .toString();
    }

    private static boolean created(String state) {
        return ModelState.CREATED.getName().equals(state);
    }

    private static String trainedModel(String round, String name) {
        return "bwc-model-" + round + "-trained-through-" + name;
    }

    private static String nodeName(Map<String, Object> node) {
        return ((String) node.get("name")).toLowerCase(Locale.ROOT);
    }

    /** The OpenSearch version of the old nodes, as the nodes API reports it. */
    private String bwcVersion() {
        return getBWCVersion().orElseThrow().replace("-SNAPSHOT", "");
    }

    private String clusterManagerNodeId() throws IOException {
        return (String) getAsMap("/_cluster/state/cluster_manager_node").get("cluster_manager_node");
    }

    @SuppressWarnings("unchecked")
    private Map<String, Map<String, Object>> nodes() throws IOException {
        return (Map<String, Map<String, Object>>) getAsMap("/_nodes/http").get("nodes");
    }

    @SuppressWarnings("unchecked")
    private RestClient nodeClient(Map<String, Object> node) throws IOException {
        String address = (String) ((Map<String, Object>) node.get("http")).get("publish_address");
        int colon = address.lastIndexOf(':');
        // An IPv6 publish address is written in brackets, which HttpHost does not accept in a host name.
        String host = address.substring(0, colon).replace("[", "").replace("]", "");
        return buildClient(restClientSettings(), new HttpHost[] { buildHttpHost(host, Integer.parseInt(address.substring(colon + 1))) });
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
