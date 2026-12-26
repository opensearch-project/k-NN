/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.plugin;

import org.opensearch.Version;
import org.opensearch.cluster.ClusterName;
import org.opensearch.cluster.ClusterState;
import org.opensearch.cluster.metadata.IndexNameExpressionResolver;
import org.opensearch.cluster.node.DiscoveryNode;
import org.opensearch.cluster.node.DiscoveryNodeRole;
import org.opensearch.cluster.node.DiscoveryNodes;
import org.opensearch.cluster.service.ClusterService;
import org.opensearch.core.common.transport.TransportAddress;
import org.opensearch.knn.index.util.KNNClusterUtil;
import org.opensearch.common.settings.Setting;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.xcontent.yaml.YamlXContent;
import org.opensearch.core.xcontent.DeprecationHandler;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.query.KNNQueryBuilder;
import org.opensearch.knn.plugin.transport.RemoveModelFromCacheAction;
import org.opensearch.knn.plugin.transport.UpdateModelGraveyardAction;
import org.opensearch.knn.plugin.transport.UpdateModelMetadataAction;
import org.opensearch.knn.search.processor.mmr.MMRKnnQueryTransformer;
import org.opensearch.knn.search.processor.mmr.MMRQueryTransformer;
import org.opensearch.plugins.ExtensiblePlugin;
import org.opensearch.threadpool.ExecutorBuilder;

import org.opensearch.action.search.ClearScrollAction;
import org.opensearch.action.search.SearchScrollAction;

import java.io.InputStream;
import java.lang.reflect.Field;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

public class KNNPluginTests extends KNNTestCase {
    private KNNPlugin knnPlugin;

    @Override
    public void setUp() throws Exception {
        super.setUp();
        knnPlugin = new KNNPlugin();
    }

    public void testModelOperationsRunAsThePluginSubjectOnlyWhenEveryNodeIsOn3_11() {
        KNNClusterUtil.instance().initialize(clusterWithNodes(Version.V_3_10_0, Version.V_3_11_0), mock(IndexNameExpressionResolver.class));
        assertFalse("a 3.10 node grants the plugin subject nothing", KNNPlugin.everyNodeRunsThePluginSubject());

        KNNClusterUtil.instance().initialize(clusterWithNodes(Version.V_3_11_0, Version.V_3_11_0), mock(IndexNameExpressionResolver.class));
        assertTrue("every node is on 3.11", KNNPlugin.everyNodeRunsThePluginSubject());
    }

    private static ClusterService clusterWithNodes(Version... versions) {
        DiscoveryNodes.Builder nodes = DiscoveryNodes.builder();
        for (int i = 0; i < versions.length; i++) {
            nodes.add(
                new DiscoveryNode(
                    "node-" + i,
                    new TransportAddress(TransportAddress.META_ADDRESS, 9300 + i),
                    Map.of(),
                    DiscoveryNodeRole.BUILT_IN_ROLES,
                    versions[i]
                )
            );
        }
        ClusterService clusterService = mock(ClusterService.class);
        when(clusterService.state()).thenReturn(ClusterState.builder(ClusterName.DEFAULT).nodes(nodes).build());
        return clusterService;
    }

    public void testLoadExtensions_whenSuccess() throws Exception {
        MMRQueryTransformer<?> transformer = mock(MMRQueryTransformer.class);
        when(transformer.getQueryName()).thenReturn("test_query");

        ExtensiblePlugin.ExtensionLoader loader = new ExtensiblePlugin.ExtensionLoader() {
            @SuppressWarnings("unchecked")
            @Override
            public <T> List<T> loadExtensions(Class<T> extensionPointType) {
                if (extensionPointType.equals(MMRQueryTransformer.class)) {
                    return (List<T>) List.of(transformer);
                }
                return List.of();
            }
        };

        knnPlugin.loadExtensions(loader);

        Map<String, MMRQueryTransformer<?>> map = getMmrQueryTransformers();
        assertEquals(transformer, map.get("test_query"));
        assertTrue(map.get(KNNQueryBuilder.NAME) instanceof MMRKnnQueryTransformer);
    }

    public void testLoadExtensions_whenDuplicatedThenException() throws Exception {
        MMRQueryTransformer<?> transformerA = mock(MMRQueryTransformer.class);
        when(transformerA.getQueryName()).thenReturn("test_query");
        MMRQueryTransformer<?> transformerB = mock(MMRQueryTransformer.class);
        when(transformerB.getQueryName()).thenReturn("test_query");

        ExtensiblePlugin.ExtensionLoader loader = new ExtensiblePlugin.ExtensionLoader() {
            @SuppressWarnings("unchecked")
            @Override
            public <T> List<T> loadExtensions(Class<T> extensionPointType) {
                if (extensionPointType.equals(MMRQueryTransformer.class)) {
                    return (List<T>) List.of(transformerA, transformerB);
                }
                return List.of();
            }
        };

        IllegalStateException exception = assertThrows(IllegalStateException.class, () -> knnPlugin.loadExtensions(loader));

        String expectedError = "Already load the MMR query transformer";
        assertTrue(exception.getMessage().contains(expectedError));
    }

    public void testPluginAdditionalPermissionsGrantTheModelActionsModelDaoRunsAsThePluginSubject() throws Exception {
        // The security plugin reads this file through the plugin's own class loader and grants only the
        // literal action names listed, so a renamed action would fail closed without this check.
        try (
            InputStream in = Objects.requireNonNull(
                KNNPlugin.class.getClassLoader().getResourceAsStream("plugin-additional-permissions.yml"),
                "plugin-additional-permissions.yml must be on the plugin classpath"
            );
            XContentParser parser = YamlXContent.yamlXContent.createParser(
                NamedXContentRegistry.EMPTY,
                DeprecationHandler.THROW_UNSUPPORTED_OPERATION,
                in
            )
        ) {
            Map<String, Object> permissions = parser.map();
            assertEquals(Set.of("cluster_permissions"), permissions.keySet());
            assertEquals(
                Set.of(
                    UpdateModelMetadataAction.NAME,
                    UpdateModelGraveyardAction.NAME,
                    RemoveModelFromCacheAction.NAME,
                    SearchScrollAction.NAME,
                    ClearScrollAction.NAME
                ),
                Set.copyOf((List<?>) permissions.get("cluster_permissions"))
            );
        }
    }

    public void testGetExecutorBuilders_thenTrainingAndDirectIOReadPools() {
        List<ExecutorBuilder<?>> builders = knnPlugin.getExecutorBuilders(Settings.EMPTY);
        Set<String> keys = builders.stream()
            .flatMap(builder -> builder.getRegisteredSettings().stream())
            .map(Setting::getKey)
            .collect(Collectors.toSet());

        assertEquals(2, builders.size());
        assertEquals(
            Set.of("knn.size", "knn.queue_size", "thread_pool.knn_direct_io_read.size", "thread_pool.knn_direct_io_read.queue_size"),
            keys
        );
        assertTrue(knnPlugin.getSettings().stream().noneMatch(setting -> setting.getKey().contains("direct_io_read")));
    }

    @SuppressWarnings("unchecked")
    private Map<String, MMRQueryTransformer<?>> getMmrQueryTransformers() throws Exception {
        Field field = KNNPlugin.class.getDeclaredField("mmrQueryTransformers");
        field.setAccessible(true);
        return (Map<String, MMRQueryTransformer<?>>) field.get(knnPlugin);
    }
}
