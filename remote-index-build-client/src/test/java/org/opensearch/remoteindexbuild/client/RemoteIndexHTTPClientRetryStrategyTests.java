/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.remoteindexbuild.client;

import org.apache.hc.core5.http.HttpResponse;
import org.apache.hc.core5.http.Method;
import org.apache.hc.core5.http.message.BasicHttpRequest;
import org.apache.hc.core5.http.message.BasicHttpResponse;
import org.apache.hc.core5.http.protocol.HttpCoreContext;
import org.opensearch.test.OpenSearchTestCase;

public class RemoteIndexHTTPClientRetryStrategyTests extends OpenSearchTestCase {
    private final RemoteIndexHTTPClientRetryStrategy strategy = new RemoteIndexHTTPClientRetryStrategy();

    public void testThrottledStatusPoll_isNotRetried() {
        assertFalse(strategy.retryRequest(response(429), 1, context(Method.GET, "/_status/job")));
    }

    public void testThrottledSubmission_isRetried() {
        assertTrue(strategy.retryRequest(response(429), 1, context(Method.POST, "/_build")));
    }

    public void testServerErrorOnStatusPoll_isStillRetried() {
        assertTrue(strategy.retryRequest(response(503), 1, context(Method.GET, "/_status/job")));
        assertTrue(strategy.retryRequest(response(500), 1, context(Method.GET, "/_status/job")));
    }

    public void testRetryLimit_isUnchanged() {
        assertFalse(strategy.retryRequest(response(500), 2, context(Method.GET, "/_status/job")));
    }

    private static HttpResponse response(int code) {
        return new BasicHttpResponse(code);
    }

    private static HttpCoreContext context(Method method, String path) {
        HttpCoreContext context = HttpCoreContext.create();
        context.setRequest(new BasicHttpRequest(method, path));
        return context;
    }
}
