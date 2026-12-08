/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.remoteindexbuild.client;

import lombok.Getter;
import lombok.extern.log4j.Log4j2;
import org.apache.hc.core5.http.Header;
import org.apache.hc.core5.http.HttpResponse;

import java.io.IOException;

import static org.apache.hc.core5.http.HttpStatus.SC_TOO_MANY_REQUESTS;

/**
 * Thrown when the remote build service throttles a request (HTTP 429). Carries the server's Retry-After, if any, so
 * the caller knows how long to wait before retrying. Other 5xx responses are not throttling: they say nothing about
 * the job and keep the regular failure path.
 */
@Log4j2
@Getter
public class RemoteIndexThrottledException extends IOException {
    public static final String RETRY_AFTER_HEADER = "Retry-After";

    private final int statusCode;
    /** Server-suggested delay from the Retry-After header in milliseconds, or null if the header was absent or unparseable. */
    private final Long retryAfterMillis;

    /**
     * Builds the exception from a throttled HTTP response, reading its Retry-After header if present (delay-seconds
     * form only).
     */
    public RemoteIndexThrottledException(HttpResponse response) {
        this(response.getCode(), retryAfterMillis(response));
    }

    public RemoteIndexThrottledException(int statusCode, Long retryAfterMillis) {
        super("Remote build service throttled the request, got status code: " + statusCode);
        this.statusCode = statusCode;
        this.retryAfterMillis = retryAfterMillis;
    }

    /**
     * @return true if the status code means the request was throttled: the job is fine, the caller polls too fast
     */
    public static boolean isThrottled(int statusCode) {
        return statusCode == SC_TOO_MANY_REQUESTS;
    }

    private static Long retryAfterMillis(HttpResponse response) {
        Header header = response.getFirstHeader(RETRY_AFTER_HEADER);
        if (header == null || header.getValue() == null) {
            return null;
        }
        try {
            return Long.parseLong(header.getValue().trim()) * 1000L;
        } catch (NumberFormatException e) {
            // HTTP-date form is not supported; fall back to client-side backoff
            log.debug("Ignoring unparseable {} header [{}]", RETRY_AFTER_HEADER, header.getValue());
            return null;
        }
    }
}
