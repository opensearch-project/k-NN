/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.integ;

import org.apache.hc.core5.http.io.entity.EntityUtils;
import org.opensearch.client.Request;
import org.opensearch.knn.KNNRestTestCase;

/**
 * Checks that the test cluster runs the Security plugin exactly when the tests connect to it over HTTPS.
 * The tests that need the Security plugin skip when HTTPS is off, so this test fails a run whose cluster and
 * test settings do not agree, instead of letting those tests skip.
 */
public class SecureClusterIT extends KNNRestTestCase {

    public void testSecurityPluginIsInstalledWhenHttpsIsOn() throws Exception {
        final Request request = new Request("GET", "/_cat/plugins");
        request.addParameter("h", "component");
        final String components = EntityUtils.toString(client().performRequest(request).getEntity());
        final boolean securityInstalled = components.lines().map(String::trim).anyMatch("opensearch-security"::equals);
        assertEquals("installed plugins: " + components, isHttps(), securityInstalled);
    }
}
