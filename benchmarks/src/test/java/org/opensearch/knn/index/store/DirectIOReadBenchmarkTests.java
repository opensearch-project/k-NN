/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.util.Constants;
import org.opensearch.test.OpenSearchTestCase;
import org.openjdk.jmh.infra.ThreadParams;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class DirectIOReadBenchmarkTests extends OpenSearchTestCase {

    // 12 MiB at 768 dimensions: Direct I/O declines files under 10 MiB.
    private static final int COUNT = 4096;
    private static final int ITERATIONS = 2;
    private static final int OPERATIONS = 40;
    private static final int SCANS = 4;
    private static final ThreadParams ONE_THREAD = new ThreadParams(0, 1, 0, 1, 0, 1, 0, 1, 0, 1);
    // mmap scores a vector in place and the other paths score a copy, so a score may differ in rounding, at most about
    // 1e-7 for a 768-term sum. Scores here are about 0.002, and the scores of two random vectors differ by about 1e-4.
    private static final float SCORE_DELTA = 1e-6f;

    @Override
    public void setUp() throws Exception {
        super.setUp();
        assumeTrue("the benchmark's mmap needs madvise, which Lucene has only on Linux and macOS", MMapDirectory.supportsMadvise());
    }

    public void testMmapColdMatchesMmapWarm() throws IOException {
        assumeTrue("a cold iteration drops the file with GNU dd, so it runs only on Linux", Constants.LINUX);
        assertSameResults(run("mmap", "warm", "ops"), run("mmap", "cold", "ops"), "mmap cold");
    }

    public void testNiofsMatchesMmap() throws IOException {
        final Results expected = run("mmap", "warm", "ops");
        for (String budget : budgets()) {
            assertSameResults(expected, run("niofs", budget, "ops"), "niofs " + budget);
        }
    }

    public void testDirectIOMatchesMmap() throws IOException {
        assumeTrue("Direct I/O needs a file system with O_DIRECT under java.io.tmpdir", directIOSupported());
        final Results expected = run("mmap", "warm", "ops");
        for (String budget : budgets()) {
            for (String readProfile : List.of("ops", "bytes")) {
                assertSameResults(expected, run("dio", budget, readProfile), "dio " + budget + " " + readProfile);
            }
        }
    }

    private static List<String> budgets() {
        return Constants.LINUX ? List.of("warm", "cold") : List.of("warm");
    }

    // Runs every benchmark method as JMH would for one thread, over two iterations, and keeps what each call returns.
    private static Results run(final String readPath, final String budget, final String readProfile) throws IOException {
        final DirectIOReadBenchmark benchmark = new DirectIOReadBenchmark();
        final DirectIOReadBenchmark.VectorData data = new DirectIOReadBenchmark.VectorData();
        data.readPath = readPath;
        data.budget = budget;
        data.mmapAdvice = "random";
        data.readProfile = readProfile;
        data.poolSize = "default";
        data.poolQueue = "default";
        data.dimension = 768;
        data.count = COUNT;
        data.setUp();
        try {
            final List<DirectIOReadBenchmark.Searcher> searchers = new ArrayList<>();
            for (String source : List.of("uniform", "filtered10")) {
                final DirectIOReadBenchmark.Queries queries = new DirectIOReadBenchmark.Queries();
                queries.source = source;
                queries.setUp(data);
                final DirectIOReadBenchmark.Searcher searcher = new DirectIOReadBenchmark.Searcher();
                searcher.setUp(data, queries, ONE_THREAD);
                searchers.add(searcher);
            }
            final DirectIOReadBenchmark.Reader singleReader = reader(data);
            final DirectIOReadBenchmark.Reader scanReader = reader(data);
            final Results results = new Results(new ArrayList<>(), new ArrayList<>(), new ArrayList<>());
            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                data.setUpIteration();
                for (DirectIOReadBenchmark.Searcher searcher : searchers) {
                    searcher.setUpIteration();
                    for (int i = 0; i < OPERATIONS; i++) {
                        results.batches().add(benchmark.batch(searcher).clone());
                    }
                }
                singleReader.setUpIteration();
                for (int i = 0; i < OPERATIONS; i++) {
                    results.vectors().add(benchmark.single(singleReader).clone());
                }
                scanReader.setUpIteration();
                for (int i = 0; i < SCANS; i++) {
                    results.scans().add(benchmark.scan(scanReader));
                }
            }
            return results;
        } finally {
            data.tearDown();
        }
    }

    private static DirectIOReadBenchmark.Reader reader(final DirectIOReadBenchmark.VectorData data) {
        final DirectIOReadBenchmark.Reader reader = new DirectIOReadBenchmark.Reader();
        reader.setUp(data, ONE_THREAD);
        return reader;
    }

    private static void assertSameResults(final Results expected, final Results actual, final String config) {
        assertEquals(config + ", batches", expected.batches().size(), actual.batches().size());
        for (int i = 0; i < expected.batches().size(); i++) {
            assertArrayEquals(config + ", batch " + i, expected.batches().get(i), actual.batches().get(i), SCORE_DELTA);
        }
        assertEquals(config + ", single reads", expected.vectors().size(), actual.vectors().size());
        for (int i = 0; i < expected.vectors().size(); i++) {
            assertArrayEquals(config + ", single read " + i, expected.vectors().get(i), actual.vectors().get(i), 0f);
        }
        assertEquals(config + ", scans", expected.scans(), actual.scans());
    }

    // DirectIOTestUtils' probe. The test directory is under java.io.tmpdir, where the benchmark writes its file.
    private static boolean directIOSupported() {
        if (DirectIOFile.DIRECT_OPEN_OPTION == null) {
            return false;
        }
        try {
            final Path probe = Files.write(createTempDir("direct-io-probe").resolve("probe"), new byte[8192]);
            DirectIOFile.DEFAULT_CHANNEL_FACTORY.open(probe).close();
            return true;
        } catch (IOException | RuntimeException e) {
            return false;
        }
    }

    private record Results(List<float[]> batches, List<float[]> vectors, List<Float> scans) {
    }
}
