/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.integ;

import java.io.IOException;

import org.apache.hc.client5.http.impl.nio.PoolingAsyncClientConnectionManagerBuilder;
import org.apache.hc.client5.http.ssl.ClientTlsStrategyBuilder;
import org.apache.hc.client5.http.ssl.NoopHostnameVerifier;
import org.apache.hc.core5.http.HttpHost;
import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.apache.hc.core5.reactor.ssl.TlsDetails;
import org.apache.hc.core5.ssl.SSLContextBuilder;
import org.opensearch.client.Request;
import org.opensearch.client.ResponseException;
import org.opensearch.client.RestClient;
import org.opensearch.knn.KNNRestTestCase;

/**
 * Checks that the test cluster runs the Security plugin exactly when the tests connect to it over HTTPS, and when the
 * secure cluster workflow requires it. The tests that need the Security plugin skip when HTTPS is off, so this test
 * fails a run whose cluster and test settings do not agree, instead of letting those tests skip.
 */
public class SecureClusterIT extends KNNRestTestCase {

    public void testSecurityPluginIsInstalledWhenHttpsIsOn() throws Exception {
        final boolean securityInstalled = isSecurityPluginInstalled();
        assertEquals("the Security plugin is installed: " + securityInstalled, isHttps(), securityInstalled);
    }

    public void testSecurityPluginIsInstalledWhenTheWorkflowRequiresIt() throws Exception {
        assumeTrue("only the secure cluster workflow requires the Security plugin", Boolean.getBoolean("tests.security.required"));
        assertTrue("tests.security.required is set, but the cluster has no Security plugin", isSecurityPluginInstalled());
    }

    public void testRequestWithoutCredentialsIsRejected() throws Exception {
        assumeTrue("the cluster accepts requests without credentials when the Security plugin is not installed", isHttps());
        try (RestClient anonymous = clientWithoutCredentials()) {
            ResponseException e = expectThrows(ResponseException.class, () -> anonymous.performRequest(new Request("GET", "/")));
            assertEquals(401, e.getResponse().getStatusLine().getStatusCode());
        }
    }

    private boolean isSecurityPluginInstalled() throws Exception {
        final Request request = new Request("GET", "/_cat/plugins");
        request.addParameter("h", "component");
        final String components = EntityUtils.toString(client().performRequest(request).getEntity());
        return components.lines().map(String::trim).anyMatch("opensearch-security"::equals);
    }

    private RestClient clientWithoutCredentials() throws IOException {
        return RestClient.builder(getClusterHosts().toArray(new HttpHost[0])).setHttpClientConfigCallback(httpClientBuilder -> {
            try {
                return httpClientBuilder.setConnectionManager(
                    PoolingAsyncClientConnectionManagerBuilder.create()
                        .setTlsStrategy(
                            ClientTlsStrategyBuilder.create()
                                .setHostnameVerifier(NoopHostnameVerifier.INSTANCE)
                                .setSslContext(SSLContextBuilder.create().loadTrustMaterial(null, (chains, authType) -> true).build())
                                .setTlsDetailsFactory(
                                    sslEngine -> new TlsDetails(sslEngine.getSession(), sslEngine.getApplicationProtocol())
                                )
                                .build()
                        )
                        .build()
                );
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        }).build();
    }
}
