/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

/**
 * The values of the static node setting {@code knn.direct_io.rescore.read_profile}, which picks how a Direct I/O input
 * groups a batch of vector reads.
 */
public enum DirectIOReadProfile {
    /** The read profile that keeps the fewest device reads. */
    OPS("ops"),
    /** The read profile that also skips a whole block holding none of the batch's vectors. */
    BYTES("bytes");

    private final String value;

    DirectIOReadProfile(final String value) {
        this.value = value;
    }

    /**
     * Returns the setting value that names this profile.
     *
     * @return {@code ops} or {@code bytes}
     */
    public String getValue() {
        return value;
    }
}
