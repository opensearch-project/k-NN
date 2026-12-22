/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index;

import java.nio.charset.StandardCharsets;

import lombok.SneakyThrows;
import org.opensearch.action.admin.cluster.settings.ClusterUpdateSettingsRequest;
import org.opensearch.action.admin.cluster.state.ClusterStateRequest;
import org.opensearch.action.admin.indices.create.CreateIndexRequest;
import org.opensearch.action.admin.indices.settings.put.UpdateSettingsRequest;
import org.opensearch.cluster.ClusterName;
import org.opensearch.cluster.service.ClusterService;
import org.opensearch.common.network.NetworkModule;
import org.opensearch.common.settings.Settings;
import org.opensearch.core.common.unit.ByteSizeValue;
import org.opensearch.env.Environment;
import org.opensearch.index.IndexModule;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.common.featureflags.KNNFeatureFlags;
import org.opensearch.knn.index.store.DirectIOReadProfile;
import org.opensearch.knn.plugin.KNNPlugin;
import org.opensearch.node.MockNode;
import org.opensearch.node.Node;
import org.opensearch.Version;
import org.opensearch.plugins.Plugin;
import org.opensearch.plugins.PluginInfo;
import org.opensearch.test.InternalTestCluster;
import org.opensearch.test.MockHttpTransport;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

import static org.opensearch.test.NodeRoles.dataNode;

public class KNNSettingsTests extends KNNTestCase {

    private static final String INDEX_NAME = "myindex";

    @SneakyThrows
    public void testGetSettingValueFromConfig() {
        long expectedKNNCircuitBreakerLimit = 13;
        Node mockNode = createMockNode(
            Map.of(KNNSettings.KNN_MEMORY_CIRCUIT_BREAKER_CLUSTER_LIMIT, "\"" + expectedKNNCircuitBreakerLimit + "kb\"")
        );
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        KNNSettings.state().setClusterService(clusterService);
        long actualKNNCircuitBreakerLimit = ((ByteSizeValue) KNNSettings.state()
            .getSettingValue(KNNSettings.KNN_MEMORY_CIRCUIT_BREAKER_CLUSTER_LIMIT)).getKb();
        mockNode.close();
        assertEquals(expectedKNNCircuitBreakerLimit, actualKNNCircuitBreakerLimit);
    }

    @SneakyThrows
    public void testPrefetchEnabled_whenNodeSettingAndClusterSettingUpdates_thenCachedFlagFollows() {
        Node mockNode = createMockNode(Map.of(KNNFeatureFlags.KNN_PREFETCH_ENABLED_SETTING.getKey(), false));
        try {
            mockNode.start();
            // Initial value is picked up from the node settings
            assertFalse(KNNFeatureFlags.isPrefetchEnabled());

            updatePrefetchClusterSetting(mockNode, true);
            assertTrue(KNNFeatureFlags.isPrefetchEnabled());

            updatePrefetchClusterSetting(mockNode, false);
            assertFalse(KNNFeatureFlags.isPrefetchEnabled());

            updatePrefetchClusterSetting(mockNode, true);
            assertTrue(KNNFeatureFlags.isPrefetchEnabled());
        } finally {
            mockNode.close();
        }
    }

    @SneakyThrows
    public void testPrefetchEnabled_whenSettingUnset_thenDefault() {
        Node mockNode = createMockNode(Collections.emptyMap());
        try {
            mockNode.start();
            assertTrue(KNNFeatureFlags.isPrefetchEnabled());

            updatePrefetchClusterSetting(mockNode, false);
            assertFalse(KNNFeatureFlags.isPrefetchEnabled());

            // Resetting the setting falls back to the default
            mockNode.client()
                .admin()
                .cluster()
                .updateSettings(
                    new ClusterUpdateSettingsRequest().persistentSettings(
                        Settings.builder().putNull(KNNFeatureFlags.KNN_PREFETCH_ENABLED_SETTING.getKey())
                    )
                )
                .actionGet();
            assertTrue(KNNFeatureFlags.isPrefetchEnabled());
        } finally {
            mockNode.close();
        }
    }

    private static void updatePrefetchClusterSetting(final Node node, final boolean enabled) {
        node.client()
            .admin()
            .cluster()
            .updateSettings(
                new ClusterUpdateSettingsRequest().persistentSettings(
                    Settings.builder().put(KNNFeatureFlags.KNN_PREFETCH_ENABLED_SETTING.getKey(), enabled)
                )
            )
            .actionGet();
    }

    @SneakyThrows
    public void testGetSettingValueDefault() {
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        KNNSettings.state().setClusterService(clusterService);
        long actualKNNCircuitBreakerLimit = ((ByteSizeValue) KNNSettings.state()
            .getSettingValue(KNNSettings.KNN_MEMORY_CIRCUIT_BREAKER_CLUSTER_LIMIT)).getKb();
        mockNode.close();
        assertEquals(
            ((ByteSizeValue) KNNSettings.dynamicCacheSettings.get(KNNSettings.KNN_MEMORY_CIRCUIT_BREAKER_CLUSTER_LIMIT)
                .getDefault(Settings.EMPTY)).getKb(),
            actualKNNCircuitBreakerLimit

        );
    }

    @SneakyThrows
    public void testFilteredSearchAdvanceSetting_whenNoValuesProvidedByUsers_thenDefaultSettingsUsed() {
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        mockNode.client().admin().cluster().state(new ClusterStateRequest()).actionGet();
        mockNode.client().admin().indices().create(new CreateIndexRequest(INDEX_NAME)).actionGet();
        KNNSettings.state().setClusterService(clusterService);

        Integer filteredSearchThreshold = KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME);
        mockNode.close();
        assertEquals(KNNSettings.ADVANCED_FILTERED_EXACT_SEARCH_THRESHOLD_DEFAULT_VALUE, filteredSearchThreshold);
    }

    @SneakyThrows
    public void testFilteredSearchAdvanceSetting_whenValuesProvidedByUsers_thenValidateSameValues() {
        int userDefinedThreshold = 1000;
        int userDefinedThresholdMinValue = 0;
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        mockNode.client().admin().cluster().state(new ClusterStateRequest()).actionGet();
        mockNode.client().admin().indices().create(new CreateIndexRequest(INDEX_NAME)).actionGet();
        KNNSettings.state().setClusterService(clusterService);

        final Settings filteredSearchAdvanceSettings = Settings.builder()
            .put(KNNSettings.ADVANCED_FILTERED_EXACT_SEARCH_THRESHOLD, userDefinedThreshold)
            .build();

        mockNode.client()
            .admin()
            .indices()
            .updateSettings(new UpdateSettingsRequest(filteredSearchAdvanceSettings, INDEX_NAME))
            .actionGet();

        int filteredSearchThreshold = KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME);

        // validate if we are able to set MinValues for the setting
        final Settings filteredSearchAdvanceSettingsWithMinValues = Settings.builder()
            .put(KNNSettings.ADVANCED_FILTERED_EXACT_SEARCH_THRESHOLD, userDefinedThresholdMinValue)
            .build();

        mockNode.client()
            .admin()
            .indices()
            .updateSettings(new UpdateSettingsRequest(filteredSearchAdvanceSettingsWithMinValues, INDEX_NAME))
            .actionGet();

        int filteredSearchThresholdMinValue = KNNSettings.getFilteredExactSearchThreshold(INDEX_NAME);

        mockNode.close();
        assertEquals(userDefinedThreshold, filteredSearchThreshold);
        assertEquals(userDefinedThresholdMinValue, filteredSearchThresholdMinValue);
    }

    @SneakyThrows
    public void testGetEfSearch_whenNoValuesProvidedByUsers_thenDefaultSettingsUsed() {
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        mockNode.client().admin().cluster().state(new ClusterStateRequest()).actionGet();
        mockNode.client().admin().indices().create(new CreateIndexRequest(INDEX_NAME)).actionGet();
        KNNSettings.state().setClusterService(clusterService);

        Integer efSearchValue = KNNSettings.getEfSearchParam(INDEX_NAME);
        mockNode.close();
        assertEquals(KNNSettings.INDEX_KNN_DEFAULT_ALGO_PARAM_EF_SEARCH, efSearchValue);
    }

    @SneakyThrows
    public void testGetEfSearch_whenEFSearchValueSetByUser_thenReturnValue() {
        int userProvidedEfSearch = 300;
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        mockNode.client().admin().cluster().state(new ClusterStateRequest()).actionGet();
        final Settings settings = Settings.builder()
            .put(KNNSettings.KNN_ALGO_PARAM_EF_SEARCH, userProvidedEfSearch)
            .put(KNNSettings.KNN_INDEX, true)
            .build();
        mockNode.client().admin().indices().create(new CreateIndexRequest(INDEX_NAME, settings)).actionGet();
        KNNSettings.state().setClusterService(clusterService);

        int efSearchValue = KNNSettings.getEfSearchParam(INDEX_NAME);
        mockNode.close();
        assertEquals(userProvidedEfSearch, efSearchValue);
    }

    @SneakyThrows
    public void testShardLevelRescoringDisabled_whenNoValuesProvidedByUser_thenDefaultSettingsUsed() {
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        mockNode.client().admin().cluster().state(new ClusterStateRequest()).actionGet();
        mockNode.client().admin().indices().create(new CreateIndexRequest(INDEX_NAME)).actionGet();
        KNNSettings.state().setClusterService(clusterService);

        boolean shardLevelRescoringDisabled = KNNSettings.isShardLevelRescoringDisabledForDiskBasedVector(INDEX_NAME);
        mockNode.close();
        assertFalse(shardLevelRescoringDisabled);
    }

    @SneakyThrows
    public void testShardLevelRescoringDisabled_whenValueProvidedByUser_thenSettingApplied() {
        boolean userDefinedRescoringDisabled = true;
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        mockNode.client().admin().cluster().state(new ClusterStateRequest()).actionGet();
        mockNode.client().admin().indices().create(new CreateIndexRequest(INDEX_NAME)).actionGet();
        KNNSettings.state().setClusterService(clusterService);

        final Settings rescoringDisabledSetting = Settings.builder()
            .put(KNNSettings.KNN_DISK_VECTOR_SHARD_LEVEL_RESCORING_DISABLED, userDefinedRescoringDisabled)
            .build();

        mockNode.client().admin().indices().updateSettings(new UpdateSettingsRequest(rescoringDisabledSetting, INDEX_NAME)).actionGet();

        boolean shardLevelRescoringDisabled = KNNSettings.isShardLevelRescoringDisabledForDiskBasedVector(INDEX_NAME);
        mockNode.close();
        assertEquals(userDefinedRescoringDisabled, shardLevelRescoringDisabled);
    }

    @SneakyThrows
    public void testIsWarmIndex_thenFollowsIndexWarmSetting() {
        final String warmIndexName = INDEX_NAME + "-warm";
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        mockNode.client().admin().cluster().state(new ClusterStateRequest()).actionGet();
        mockNode.client().admin().indices().create(new CreateIndexRequest(INDEX_NAME)).actionGet();
        final Settings warmSettings = Settings.builder().put(IndexModule.IS_WARM_INDEX_SETTING.getKey(), true).build();
        mockNode.client().admin().indices().create(new CreateIndexRequest(warmIndexName, warmSettings)).actionGet();
        KNNSettings.state().setClusterService(clusterService);

        boolean plainIndexIsWarm = KNNSettings.isWarmIndex(INDEX_NAME);
        boolean warmIndexIsWarm = KNNSettings.isWarmIndex(warmIndexName);
        mockNode.close();
        assertFalse(plainIndexIsWarm);
        assertTrue(warmIndexIsWarm);
    }

    @SneakyThrows
    public void testGetFaissAVX2DisabledSettingValueFromConfig_enableSetting_thenValidateAndSucceed() {
        boolean expectedKNNFaissAVX2Disabled = true;
        Node mockNode = createMockNode(Map.of(KNNSettings.KNN_FAISS_AVX2_DISABLED, expectedKNNFaissAVX2Disabled));
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        KNNSettings.state().setClusterService(clusterService);
        boolean actualKNNFaissAVX2Disabled = KNNSettings.state().getSettingValue(KNNSettings.KNN_FAISS_AVX2_DISABLED);
        mockNode.close();
        assertEquals(expectedKNNFaissAVX2Disabled, actualKNNFaissAVX2Disabled);
    }

    @SneakyThrows
    public void testGetIndexThreadQty_WithDifferentValues_thenSuccess() {
        Node mockNode = createMockNode(Map.of(KNNSettings.KNN_ALGO_PARAM_INDEX_THREAD_QTY, 3));
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        KNNSettings.state().setClusterService(clusterService);
        int threadQty = KNNSettings.getIndexThreadQty();
        mockNode.close();
        assertEquals(3, threadQty);
    }

    private Node createMockNode(Map<String, Object> configSettings) throws IOException {
        Path configDir = createTempDir();
        File configFile = configDir.resolve("opensearch.yml").toFile();
        FileWriter configFileWriter = new FileWriter(configFile, StandardCharsets.UTF_8);

        for (Map.Entry<String, Object> setting : configSettings.entrySet()) {
            configFileWriter.write("\"" + setting.getKey() + "\": " + setting.getValue());
        }
        configFileWriter.close();
        Collection<PluginInfo> plugins = basePlugins().stream()
            .map(
                p -> new PluginInfo(
                    p.getName(),
                    "classpath plugin",
                    "NA",
                    Version.CURRENT,
                    "1.8",
                    p.getName(),
                    null,
                    Collections.emptyList(),
                    false
                )
            )
            .collect(Collectors.toList());
        return new MockNode(baseSettings().build(), plugins, configDir, true);
    }

    private List<Class<? extends Plugin>> basePlugins() {
        List<Class<? extends Plugin>> plugins = new ArrayList<>();
        plugins.add(getTestTransportPlugin());
        plugins.add(MockHttpTransport.TestPlugin.class);
        plugins.add(KNNPlugin.class);
        return plugins;
    }

    private static Settings.Builder baseSettings() {
        final Path tempDir = createTempDir();
        return Settings.builder()
            .put(ClusterName.CLUSTER_NAME_SETTING.getKey(), InternalTestCluster.clusterName("single-node-cluster", randomLong()))
            .put(Environment.PATH_HOME_SETTING.getKey(), tempDir)
            .put(NetworkModule.TRANSPORT_TYPE_KEY, getTestTransportType())
            .put(dataNode());
    }

    @SneakyThrows
    public void testIndexThreadQty_thenUseDefaultValue() {
        // Create a mock node with no user-defined settings
        Node mockNode = createMockNode(Collections.emptyMap());
        mockNode.start();

        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        KNNSettings.state().setClusterService(clusterService);

        int availableProcessors = Runtime.getRuntime().availableProcessors();
        int expectedThreadQty = (availableProcessors < 32) ? 1 : 4;
        int actualThreadQty = KNNSettings.getHardwareDefaultIndexThreadQty(Settings.EMPTY);

        assertEquals(expectedThreadQty, actualThreadQty);

        mockNode.close();
    }

    @SneakyThrows
    public void testIndexThreadQty_thenUseUserValue() {
        int userDefinedThreadQty = 12;
        Node mockNode = createMockNode(Map.of(KNNSettings.KNN_ALGO_PARAM_INDEX_THREAD_QTY, Integer.toString(userDefinedThreadQty)));
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        KNNSettings.state().setClusterService(clusterService);
        int actualThreadQty = KNNSettings.getIndexThreadQty();
        assertEquals(userDefinedThreadQty, actualThreadQty);
        mockNode.close();
    }

    public void testGetHardwareDefaultIndexThreadQty_ProcessorLimits() {
        // Test with settings that limit processors
        Settings settingsWithLimit = Settings.builder().put("processors", 16).build();
        int threadQtyWithLimit = KNNSettings.getHardwareDefaultIndexThreadQty(settingsWithLimit);
        assertEquals(1, threadQtyWithLimit); // 16 < 32, should return 1

        // Test with settings that have high processor count
        Settings settingsWithHighLimit = Settings.builder().put("processors", 64).build();
        int threadQtyWithHighLimit = KNNSettings.getHardwareDefaultIndexThreadQty(settingsWithHighLimit);
        assertEquals(4, threadQtyWithHighLimit); // 64 >= 32, should return 4

        // Test with empty settings (should use system default)
        Settings emptySettings = Settings.EMPTY;
        int threadQtyWithEmpty = KNNSettings.getHardwareDefaultIndexThreadQty(emptySettings);
        int availableProcessors = Runtime.getRuntime().availableProcessors();
        int expected = (availableProcessors >= 32) ? 4 : 1;
        assertEquals(expected, threadQtyWithEmpty);
    }

    public void testDirectIORescoreEnabledDefaultsToFalse() {
        assertFalse(KNNSettings.INDEX_KNN_DIRECT_IO_RESCORE_ENABLED_DEFAULT_VALUE);
        assertFalse(KNNSettings.INDEX_KNN_DIRECT_IO_RESCORE_ENABLED_SETTING.getDefault(Settings.EMPTY));
        assertTrue(
            "the key must be registered, or an index could not carry it",
            new KNNPlugin().getSettings().contains(KNNSettings.INDEX_KNN_DIRECT_IO_RESCORE_ENABLED_SETTING)
        );
    }

    public void testDirectIORescoreEnabledRejectsANonBoolean() {
        expectThrows(
            IllegalArgumentException.class,
            () -> KNNSettings.INDEX_KNN_DIRECT_IO_RESCORE_ENABLED_SETTING.get(
                Settings.builder().put(KNNSettings.INDEX_KNN_DIRECT_IO_RESCORE_ENABLED, "not-a-boolean").build()
            )
        );
    }

    public void testDirectIORescoreReadProfileDefaultsToOps() {
        assertEquals(DirectIOReadProfile.OPS, KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_DEFAULT_VALUE);
        assertEquals(DirectIOReadProfile.OPS, KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING.getDefault(Settings.EMPTY));
        // KNNTestCase gives KNNSettings a cluster service with empty node settings.
        assertEquals(DirectIOReadProfile.OPS, KNNSettings.getDirectIORescoreReadProfile());
    }

    @SneakyThrows
    public void testDirectIORescoreReadProfileIsReadFromTheNodeSettings() {
        Node mockNode = createMockNode(Map.of(KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE, "bytes"));
        mockNode.start();
        ClusterService clusterService = mockNode.injector().getInstance(ClusterService.class);
        KNNSettings.state().setClusterService(clusterService);
        DirectIOReadProfile readProfile = KNNSettings.getDirectIORescoreReadProfile();
        mockNode.close();
        assertEquals(DirectIOReadProfile.BYTES, readProfile);
    }

    public void testDirectIORescoreReadProfileRejectsAnUnknownValueNamingBoth() {
        for (String value : List.of("ops", "bytes")) {
            assertEquals(
                value,
                KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING.get(
                    Settings.builder().put(KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE, value).build()
                ).getValue()
            );
        }
        for (String value : List.of("blocks", "OPS", "")) {
            IllegalArgumentException e = expectThrows(
                IllegalArgumentException.class,
                () -> KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING.get(
                    Settings.builder().put(KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE, value).build()
                )
            );
            assertTrue(e.getMessage(), e.getMessage().contains("ops"));
            assertTrue(e.getMessage(), e.getMessage().contains("bytes"));
        }
    }

    public void testDirectIORescoreReadProfileIsARegisteredNodeSettingThatIsNotDynamic() {
        assertEquals("knn.direct_io.rescore.read_profile", KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING.getKey());
        assertTrue(KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING.hasNodeScope());
        assertFalse(KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING.isDynamic());
        assertTrue(
            "the key must be registered, or a node could not start with it",
            new KNNPlugin().getSettings().contains(KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING)
        );
    }

    public void testExcludeVectorsFromSourceDefaultsToTrueAndIsRegisteredAsDynamicClusterSetting() {
        assertTrue(KNNSettings.KNN_EXCLUDE_VECTORS_FROM_SOURCE_ENABLED_DEFAULT_VALUE);
        assertTrue(KNNSettings.KNN_EXCLUDE_VECTORS_FROM_SOURCE_ENABLED_SETTING.getDefault(Settings.EMPTY));
        assertTrue(KNNSettings.KNN_EXCLUDE_VECTORS_FROM_SOURCE_ENABLED_SETTING.hasNodeScope());
        assertTrue(KNNSettings.KNN_EXCLUDE_VECTORS_FROM_SOURCE_ENABLED_SETTING.isDynamic());
        assertTrue(
            "the key must be registered, or the cluster could not carry it",
            new KNNPlugin().getSettings().contains(KNNSettings.KNN_EXCLUDE_VECTORS_FROM_SOURCE_ENABLED_SETTING)
        );
    }
}
