/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.remote;

import java.util.Locale;

import lombok.Setter;
import lombok.extern.log4j.Log4j2;
import org.apache.commons.lang3.StringUtils;
import org.opensearch.action.bulk.BackoffPolicy;
import org.opensearch.common.unit.TimeValue;
import org.opensearch.knn.index.codec.nativeindex.IndexBuildAbortedException;
import org.opensearch.remoteindexbuild.client.RemoteIndexClient;
import org.opensearch.remoteindexbuild.client.RemoteIndexThrottledException;
import org.opensearch.remoteindexbuild.model.RemoteBuildStatusRequest;
import org.opensearch.remoteindexbuild.model.RemoteBuildStatusResponse;

import java.io.IOException;
import java.time.Duration;
import java.util.Iterator;
import java.util.Random;
import java.util.function.Supplier;

import static org.opensearch.knn.index.KNNSettings.getRemoteBuildClientPollInterval;
import static org.opensearch.knn.index.KNNSettings.getRemoteBuildClientTimeout;
import static org.opensearch.knn.plugin.stats.KNNRemoteIndexBuildValue.STATUS_REQUEST_FAILURE_COUNT;
import static org.opensearch.knn.plugin.stats.KNNRemoteIndexBuildValue.STATUS_REQUEST_SUCCESS_COUNT;
import static org.opensearch.knn.plugin.stats.KNNRemoteIndexBuildValue.STATUS_REQUEST_THROTTLED_COUNT;

/**
 * Implementation of a {@link RemoteIndexWaiter} that awaits the vector build by polling.
 * <p>
 * While the build is running the poller asks for status every {@code pollInterval}. If the service throttles a status
 * request (HTTP 429, surfaced as {@link RemoteIndexThrottledException}) the poller waits the server's Retry-After
 * if one was sent, otherwise follows {@link BackoffPolicy#exponentialEqualJitterBackoff} from the poll interval up to
 * {@code maxBackoffInterval}, and then polls again. A successful status response resets the backoff. Polling ends at
 * the client timeout.
 */
@Log4j2
public class RemoteIndexPoller implements RemoteIndexWaiter {
    // The poller waits KNN_REMOTE_BUILD_CLIENT_POLL_INTERVAL * INITIAL_DELAY_FACTOR before sending the first status request
    private static final int INITIAL_DELAY_FACTOR = 3;
    private static final double JITTER_LOWER = 0.8;
    private static final double JITTER_UPPER = 1.2;
    /** Upper bound of the backed-off poll interval; the usual largest Retry-After a service asks for. */
    static final long MAX_BACKOFF_INTERVAL_MILLIS = 60_000;
    public static final String TASK_STATUS = "task_status";
    public static final String FILE_NAME = "file_name";
    public static final String RUNNING_INDEX_BUILD = "RUNNING_INDEX_BUILD";
    public static final String COMPLETED_INDEX_BUILD = "COMPLETED_INDEX_BUILD";
    public static final String FAILED_INDEX_BUILD = "FAILED_INDEX_BUILD";

    private final RemoteIndexClient client;
    /** Supplier that returns true if the current merge operation has been aborted. Checked each poll iteration. */
    private final Supplier<Boolean> isMergeAborted;
    private final Random random;
    @Setter
    private long timeout; // Timeout in nanoseconds, to use same units as System.nanoTime().
    @Setter
    private long pollInterval; // Poll interval in milliseconds
    private final long maxBackoffInterval; // Upper bound of the backed-off poll interval in milliseconds
    private final BackoffPolicy backoffPolicy;

    /**
     * @param client         the remote index client used to check build status
     * @param isMergeAborted supplier indicating whether the merge has been aborted; in production this is
     *                       typically {@code MergeAbortChecker::isMergeAborted}
     */
    RemoteIndexPoller(RemoteIndexClient client, Supplier<Boolean> isMergeAborted) {
        this.client = client;
        this.isMergeAborted = isMergeAborted;
        this.random = new Random();
        this.timeout = getRemoteBuildClientTimeout().getNanos();
        this.pollInterval = getRemoteBuildClientPollInterval().getMillis();
        this.maxBackoffInterval = Math.max(this.pollInterval, MAX_BACKOFF_INTERVAL_MILLIS);
        this.backoffPolicy = BackoffPolicy.exponentialEqualJitterBackoff(this.pollInterval, this.maxBackoffInterval);
    }

    /**
     * Polls the remote endpoint for the status of the build job until timeout.
     * On each iteration, checks whether the merge has been aborted via the {@code isMergeAborted} supplier.
     * If aborted, throws {@link IndexBuildAbortedException} to terminate the build early.
     *
     * @param remoteBuildStatusRequest The response from the initial build request
     * @return RemoteBuildStatusResponse containing the path of the completed build job
     * @throws InterruptedException if the thread is interrupted while polling or the build fails/times out
     * @throws IOException if an I/O error occurs
     * @throws IndexBuildAbortedException if the merge is aborted during polling
     */
    public RemoteBuildStatusResponse awaitVectorBuild(RemoteBuildStatusRequest remoteBuildStatusRequest) throws InterruptedException,
        IOException {
        long startTime = System.nanoTime();

        // Initial delay to allow build service to process the job and store the ID before getting its status.
        // TODO tune default based on benchmarking
        sleepWithJitter(pollInterval * INITIAL_DELAY_FACTOR);

        Iterator<TimeValue> backoffDelays = backoffPolicy.iterator();
        while (System.nanoTime() - startTime < timeout) {
            if (isMergeAborted.get()) {
                throw new IndexBuildAbortedException("Merge aborted during remote index build");
            }
            RemoteBuildStatusResponse remoteBuildStatusResponse;
            try {
                remoteBuildStatusResponse = client.getBuildStatus(remoteBuildStatusRequest);
            } catch (RemoteIndexThrottledException e) {
                // The job is still queued or running on the service; wait and poll again
                backOff(e, remoteBuildStatusRequest.getJobId(), backoffDelays);
                continue;
            } catch (IOException e) {
                STATUS_REQUEST_FAILURE_COUNT.increment();
                throw e;
            }
            STATUS_REQUEST_SUCCESS_COUNT.increment();
            backoffDelays = backoffPolicy.iterator();
            String taskStatus = remoteBuildStatusResponse.getTaskStatus();
            if (StringUtils.isBlank(taskStatus)) {
                throw new IOException(String.format(Locale.ROOT, "Invalid response format, missing %s", TASK_STATUS));
            }
            switch (taskStatus) {
                case COMPLETED_INDEX_BUILD -> {
                    if (StringUtils.isBlank(remoteBuildStatusResponse.getFileName())) {
                        throw new IOException(
                            String.format(Locale.ROOT, "Invalid response format, missing %s for %s status", FILE_NAME, taskStatus)
                        );
                    }
                    return remoteBuildStatusResponse;
                }
                case FAILED_INDEX_BUILD -> {
                    String errorMessage = remoteBuildStatusResponse.getErrorMessage();
                    Duration d = Duration.ofNanos(System.nanoTime() - startTime);
                    throw new InterruptedException(
                        String.format(Locale.ROOT, "Remote index build failed after %d minutes. %s", d.toMinutes(), errorMessage)
                    );
                }
                case RUNNING_INDEX_BUILD -> sleepWithJitter(pollInterval);
                default -> throw new IOException(String.format(Locale.ROOT, "Server returned invalid task status %s", taskStatus));
            }
        }
        Duration waitedDuration = Duration.ofNanos(System.nanoTime() - startTime);
        Duration timeoutDuration = Duration.ofNanos(timeout);
        throw new InterruptedException(
            String.format(
                Locale.ROOT,
                "Remote index build timed out after %d minutes, timeout is set to %d minutes. Falling back to CPU build",
                waitedDuration.toMinutes(),
                timeoutDuration.toMinutes()
            )
        );
    }

    /**
     * Counts a throttled status response and sleeps before the next one: the server's Retry-After if it sent one,
     * otherwise the next step of the exponential backoff. Either way the delay stays between the poll interval and
     * {@code maxBackoffInterval}.
     * <p>
     * The exponential steps are already jittered by {@link BackoffPolicy}. A Retry-After is jittered upwards only
     * (1.0x to {@value #JITTER_UPPER}x) so that merges throttled together do not wake together, and none of them
     * retries before the server asked.
     */
    private void backOff(RemoteIndexThrottledException e, String jobId, Iterator<TimeValue> backoffDelays) throws InterruptedException {
        STATUS_REQUEST_THROTTLED_COUNT.increment();
        long delay = e.getRetryAfterMillis() != null ? jitterUpwards(e.getRetryAfterMillis()) : backoffDelays.next().millis();
        delay = Math.max(pollInterval, Math.min(delay, maxBackoffInterval));
        log.debug("Status request for job {} throttled ({}), backing off for {} ms", jobId, e.getStatusCode(), delay);
        Thread.sleep(delay);
    }

    /**
     * Spreads a server-provided delay between 1.0x and {@value #JITTER_UPPER}x so that merges throttled together do
     * not wake together, without ever retrying before the server asked.
     */
    private long jitterUpwards(long delayMillis) {
        double factor = 1 + random.nextDouble() * (JITTER_UPPER - 1);
        return (long) (delayMillis * factor);
    }

    /**
     * Sleeps for the given {@code baseInterval} with jitter. Example with {@code baseInterval} = 5000ms (5 seconds)
     * <p>
     * If random.nextDouble() = 0.2, sleep for 4.4 seconds
     * <p>
     * If random.nextDouble() = 0.5, sleep for 5 seconds
     * <p>
     * If random.nextDouble() = 0.8, sleep for 5.6 seconds
     * <p>
     * The result will always be between {@code baseInterval * JITTER_LOWER} (inclusive) and {@code baseInterval * JITTER_UPPER} (exclusive)
     *
     * @param baseInterval The base interval in milliseconds
     * @throws InterruptedException if the thread is interrupted while sleeping
     */
    private void sleepWithJitter(long baseInterval) throws InterruptedException {
        long intervalWithJitter = (long) (baseInterval * (JITTER_LOWER + (random.nextDouble() * (JITTER_UPPER - JITTER_LOWER))));
        Thread.sleep(intervalWithJitter);
    }
}
