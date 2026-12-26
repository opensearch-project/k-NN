/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.util;

import org.apache.logging.log4j.Level;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.core.LogEvent;
import org.apache.logging.log4j.core.Logger;
import org.apache.logging.log4j.core.appender.AbstractAppender;
import org.apache.logging.log4j.core.config.Property;
import org.opensearch.common.logging.Loggers;
import java.util.ArrayList;
import java.util.List;
import org.opensearch.Version;
import org.opensearch.cluster.ClusterState;
import org.opensearch.cluster.metadata.IndexNameExpressionResolver;
import org.opensearch.cluster.service.ClusterService;
import org.opensearch.common.settings.ClusterSettings;
import org.opensearch.common.settings.Settings;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.search.pipeline.SearchPipelineService;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.opensearch.knn.index.KNNClusterTestUtils.mockClusterService;

public class KNNClusterUtilTests extends KNNTestCase {

    public void testSingleNodeCluster() {
        ClusterService clusterService = mockClusterService(Version.V_2_4_0);

        final KNNClusterUtil knnClusterUtil = KNNClusterUtil.instance();
        knnClusterUtil.initialize(clusterService, mock(IndexNameExpressionResolver.class));

        final Version minVersion = knnClusterUtil.getClusterMinVersion();

        assertTrue(Version.V_2_4_0.equals(minVersion));
    }

    public void testMultipleNodesCluster() {
        ClusterService clusterService = mockClusterService(Version.V_2_3_0);

        final KNNClusterUtil knnClusterUtil = KNNClusterUtil.instance();
        knnClusterUtil.initialize(clusterService, mock(IndexNameExpressionResolver.class));

        final Version minVersion = knnClusterUtil.getClusterMinVersion();

        assertTrue(Version.V_2_3_0.equals(minVersion));
    }

    public void testWhenErrorOnClusterStateDiscover() {
        ClusterService clusterService = mock(ClusterService.class);
        when(clusterService.getClusterSettings()).thenReturn(
            new ClusterSettings(Settings.EMPTY, ClusterSettings.BUILT_IN_CLUSTER_SETTINGS)
        );
        when(clusterService.state()).thenThrow(new RuntimeException("Cluster state is not ready"));

        final KNNClusterUtil knnClusterUtil = KNNClusterUtil.instance();
        knnClusterUtil.initialize(clusterService, mock(IndexNameExpressionResolver.class));

        final Version minVersion = knnClusterUtil.getClusterMinVersion();

        assertTrue(Version.CURRENT.equals(minVersion));
    }

    public void testLogsWarnOncePerPeriodOfFailures() {
        ClusterService clusterService = mock(ClusterService.class);
        RuntimeException notReady = new RuntimeException("Cluster state is not ready");
        ClusterState ready = mockClusterService(Version.V_3_10_0).state();
        // The first read succeeds, so a WARN from an earlier test in this JVM does not count for this one.
        when(clusterService.state()).thenReturn(ready).thenThrow(notReady).thenThrow(notReady).thenReturn(ready).thenThrow(notReady);
        KNNClusterUtil knnClusterUtil = KNNClusterUtil.instance();
        knnClusterUtil.initialize(clusterService, mock(IndexNameExpressionResolver.class));

        List<LogEvent> warnings = new ArrayList<>();
        Logger logger = (Logger) LogManager.getLogger(KNNClusterUtil.class);
        AbstractAppender appender = new AbstractAppender("knn-cluster-util-test", null, null, true, Property.EMPTY_ARRAY) {
            @Override
            public void append(LogEvent event) {
                if (event.getLevel() == Level.WARN) {
                    warnings.add(event.toImmutable());
                }
            }
        };
        appender.start();
        Loggers.addAppender(logger, appender);
        try {
            assertEquals(Version.V_3_10_0, knnClusterUtil.getClusterMinVersion());
            assertEquals(Version.CURRENT, knnClusterUtil.getClusterMinVersion());
            assertEquals(Version.CURRENT, knnClusterUtil.getClusterMinVersion());
            assertEquals(1, warnings.size());
            assertSame("the WARN keeps the stack trace", notReady, warnings.get(0).getThrown());

            assertEquals(Version.V_3_10_0, knnClusterUtil.getClusterMinVersion());
            assertEquals(Version.CURRENT, knnClusterUtil.getClusterMinVersion());
            assertEquals("a failure after a successful read logs WARN again", 2, warnings.size());
        } finally {
            Loggers.removeAppender(logger, appender);
            appender.stop();
        }
    }

    public void testIsSystemGeneratedSearchFactoryEnabled_whenSearchPipelineServiceNotInitialized_thenException() {
        KNNClusterUtil.instance().setSearchPipelineService(null);
        IllegalStateException exception = assertThrows(
            IllegalStateException.class,
            () -> KNNClusterUtil.instance().isSystemGeneratedSearchFactoryEnabled("dummy")
        );
        assertEquals("search pipeline service is not initialized in the KNN cluster util.", exception.getMessage());
    }

    public void testIsSystemGeneratedSearchFactoryEnabled_whenEnabled_thenTrue() {
        SearchPipelineService searchPipelineService = mock(SearchPipelineService.class);
        KNNClusterUtil.instance().setSearchPipelineService(searchPipelineService);
        when(searchPipelineService.isSystemGeneratedFactoryEnabled("dummy")).thenReturn(true);
        assertTrue(KNNClusterUtil.instance().isSystemGeneratedSearchFactoryEnabled("dummy"));
    }

    public void testIsSystemGeneratedSearchFactoryEnabled_whenDisabled_thenFalse() {
        SearchPipelineService searchPipelineService = mock(SearchPipelineService.class);
        KNNClusterUtil.instance().setSearchPipelineService(searchPipelineService);
        when(searchPipelineService.isSystemGeneratedFactoryEnabled("dummy")).thenReturn(false);
        assertFalse(KNNClusterUtil.instance().isSystemGeneratedSearchFactoryEnabled("dummy"));
    }
}
