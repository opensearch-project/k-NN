/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.store;

import org.apache.lucene.codecs.hnsw.FlatVectorScorerUtil;
import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.lucene95.OffHeapFloatVectorValues;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.DataAccessHint;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FileDataHint;
import org.apache.lucene.store.FileTypeHint;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.store.NIOFSDirectory;
import org.apache.lucene.util.IOUtils;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.opensearch.cluster.service.ClusterService;
import org.opensearch.common.settings.ClusterSettings;
import org.opensearch.common.settings.Setting;
import org.opensearch.common.settings.Settings;
import org.opensearch.knn.index.KNNSettings;
import org.opensearch.knn.index.codec.scorer.PrefetchableFlatVectorScorer;
import org.opensearch.threadpool.ThreadPool;
import org.opensearch.threadpool.ThreadPoolStats;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.infra.ThreadParams;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.concurrent.TimeUnit;

import static org.opensearch.knn.common.KNNConstants.DIRECT_IO_READ_THREAD_POOL;

/**
 * Reads full-precision vectors the way rescoring and exact search read them: Lucene's dense off-heap vector values over
 * a vector data file, scored in batches of 64 through k-NN's prefetching scorer, with the file opened through mmap, NIOFS
 * or the k-NN Direct I/O directory and its read pool. The benchmark sits in the Direct I/O directory's package to call
 * its package-private constructor, as OpenSearch's {@code LuceneChangesSnapshotBenchmark} sits in the package of the
 * class it measures.
 *
 * <p>Each trial writes {@code count} random vectors to a new directory under {@code java.io.tmpdir}, which must be on a
 * file system that supports O_DIRECT, such as ext4 or XFS. Run one configuration with, for example:
 * <pre>
 * ./gradlew -p benchmarks run --args ' DirectIOReadBenchmark.batch -p readPath=dio -p source=uniform -t 16'
 * </pre>
 */
@BenchmarkMode(Mode.SampleTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
// The first one or two iterations of a trial can run up to 10% faster than later ones.
@Warmup(iterations = 2, time = 10)
@Measurement(iterations = 5, time = 10)
// OpenSearch's flags for mmap and the vector API, a fixed heap, and the direct memory OpenSearch allows, half the heap.
// They are prepended, so -jvmArgsAppend on the command line adds flags such as -Djava.io.tmpdir instead of replacing these.
@Fork(value = 2, jvmArgsPrepend = {
    "--enable-native-access=ALL-UNNAMED",
    "--add-modules=jdk.incubator.vector",
    "-Dorg.apache.lucene.store.MMapDirectory.sharedArenaMaxPermits=1",
    "-Xms4g",
    "-Xmx4g",
    "-XX:+AlwaysPreTouch",
    "-XX:MaxDirectMemorySize=2g" })
public class DirectIOReadBenchmark {

    /** The ordinals one bulk score call takes, as Lucene's {@code VectorScorer.Bulk} passes them. */
    static final int BATCH = 64;
    /** L2, the default space of faiss fields. */
    static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.EUCLIDEAN;
    /** The vectors one scan reads: 3 MiB at 768 dimensions. */
    static final int SCAN_VECTORS = 1024;

    // A flat vectors writer starts a field's vectors after the codec header, on a 64-byte boundary. From byte 128, three
    // 768-dimension vectors in four straddle a 4 KiB block, as in a real file.
    private static final int DATA_OFFSET = 128;
    private static final String FILE = "vectors.vec";
    private static final long SEED = 42L;
    private static final int TARGETS = 256;
    private static final int UNIFORM_QUERIES = 20_000;
    private static final int UNIFORM_CANDIDATES = 200;
    private static final int FILTERED_QUERIES = 2_000;
    private static final int FILTERED_MATCHES = 1_000;

    /** The vector file, opened through the read path under test, and the node's read pool. */
    @State(Scope.Benchmark)
    public static class VectorData {

        /** {@code mmap}, {@code niofs}, or {@code dio}: the Direct I/O directory over mmap, as a node puts it over hybridfs. */
        @Param({ "mmap", "niofs", "dio" })
        public String readPath;

        /**
         * {@code cold}, the default: the file leaves the page cache before every iteration. {@code warm}, with
         * {@code -p budget=warm}: all of it stays there. Direct I/O reads the device either way.
         */
        @Param({ "cold" })
        public String budget;

        /** mmap's advice: {@code random}, as scalar quantized fields open vector data, or {@code normal}, as fp32 fields do. */
        @Param({ "random" })
        public String mmapAdvice;

        /** The node's Direct I/O read profile: {@code ops} or {@code bytes}. */
        @Param({ "ops" })
        public String readProfile;

        /** The read pool's size, or {@code default} for the node's: twice its processors, from 8 to 32. */
        @Param({ "default" })
        public String poolSize;

        /** The read pool's queue size, or {@code default} for the node's: 16 per thread, at least 256. */
        @Param({ "default" })
        public String poolQueue;

        /** The floats per vector. */
        @Param({ "768" })
        public int dimension;

        /** The number of vectors. */
        @Param({ "1000000" })
        public int count;

        FlatVectorsScorer scorer;
        volatile FloatVectorValues values;
        volatile FloatVectorValues sequentialValues;

        private IOContext randomContext;
        private ThreadPool threadPool;
        private Path dir;
        private Directory below;
        private Directory directory;
        private IndexInput randomInput;
        private IndexInput sequentialInput;

        /**
         * Starts the read pool, writes the vectors and opens them through the read path.
         *
         * @throws IOException if the file cannot be written or opened
         */
        @Setup(Level.Trial)
        public void setUp() throws IOException {
            if (Set.of("mmap", "niofs", "dio").contains(readPath) == false) {
                throw new IllegalArgumentException("readPath must be mmap, niofs or dio: " + readPath);
            }
            if (Set.of("cold", "warm").contains(budget) == false) {
                throw new IllegalArgumentException("budget must be cold or warm: " + budget);
            }
            randomContext = switch (mmapAdvice) {
                case "random" -> IOContext.DEFAULT.withHints(FileTypeHint.DATA, FileDataHint.KNN_VECTORS, DataAccessHint.RANDOM);
                case "normal" -> IOContext.DEFAULT.withHints(FileTypeHint.DATA, FileDataHint.KNN_VECTORS);
                default -> throw new IllegalArgumentException("mmapAdvice must be random or normal: " + mmapAdvice);
            };
            try {
                startReadPool();
                dir = Files.createTempDirectory("DirectIOReadBenchmark");
                below = "niofs".equals(readPath) ? new NIOFSDirectory(dir) : mmap(dir);
                writeVectors(below, count, dimension);
                directory = "dio".equals(readPath) ? new KNNDirectIODirectory(below, () -> true) : below;
                scorer = new PrefetchableFlatVectorScorer(FlatVectorScorerUtil.getLucene99FlatVectorsScorer());
                openInputs();
                if ("warm".equals(budget)) {
                    // Writing may have pushed part of the file out of the page cache.
                    try (InputStream in = Files.newInputStream(dir.resolve(FILE))) {
                        in.transferTo(OutputStream.nullOutputStream());
                    }
                }
            } catch (IOException | RuntimeException e) {
                // JMH skips the teardown of a state whose setup failed, and the file can be gigabytes.
                try {
                    tearDown();
                } catch (IOException | RuntimeException suppressed) {
                    e.addSuppressed(suppressed);
                }
                throw e;
            }
        }

        /**
         * In a cold trial, drops the file from the page cache.
         *
         * @throws IOException if the file cannot be dropped or reopened
         */
        @Setup(Level.Iteration)
        public void setUpIteration() throws IOException {
            if ("cold".equals(budget)) {
                // The kernel keeps pages that are mapped, so the inputs close first.
                IOUtils.close(sequentialInput, randomInput);
                dropFromPageCache(dir.resolve(FILE));
                openInputs();
            }
        }

        /**
         * Closes the file and the read pool, and deletes the file.
         *
         * @throws IOException if closing or deleting fails
         */
        @TearDown(Level.Trial)
        public void tearDown() throws IOException {
            try {
                if (threadPool != null && "dio".equals(readPath)) {
                    printReadPool();
                }
                // The Direct I/O directory closes nothing below it.
                IOUtils.close(sequentialInput, randomInput, below);
            } finally {
                sequentialInput = randomInput = null;
                below = directory = null;
                if (threadPool != null) {
                    ThreadPool.terminate(threadPool, 10, TimeUnit.SECONDS);
                    threadPool = null;
                }
                if (dir != null) {
                    IOUtils.rm(dir);
                    dir = null;
                }
            }
        }

        private void startReadPool() {
            final Settings.Builder builder = Settings.builder()
                .put("node.name", "knn-jmh")
                .put(KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE, readProfile);
            if ("default".equals(poolSize) == false) {
                builder.put("thread_pool." + DIRECT_IO_READ_THREAD_POOL + ".size", Integer.parseInt(poolSize));
            }
            if ("default".equals(poolQueue) == false) {
                builder.put("thread_pool." + DIRECT_IO_READ_THREAD_POOL + ".queue_size", Integer.parseInt(poolQueue));
            }
            final Settings settings = builder.build();
            final DirectIOReadProfile profile = KNNSettings.KNN_DIRECT_IO_RESCORE_READ_PROFILE_SETTING.get(settings);
            threadPool = new ThreadPool(settings, DirectIOPrefetchExecutor.builder(settings));
            DirectIOPrefetchExecutor.initialize(threadPool);
            // A Direct I/O file reads the node's read profile from KNNSettings when it opens, so KNNSettings gets the
            // node's cluster service, as on a node.
            final Set<Setting<?>> registered = new HashSet<>(ClusterSettings.BUILT_IN_CLUSTER_SETTINGS);
            KNNSettings.state().getSettings().stream().filter(Setting::hasNodeScope).forEach(registered::add);
            KNNSettings.state().setClusterService(new ClusterService(settings, new ClusterSettings(settings, registered), threadPool));
            if (KNNSettings.getDirectIORescoreReadProfile() != profile) {
                throw new IllegalStateException("Direct I/O files would not read the read profile " + readProfile + " from KNNSettings");
            }
        }

        private void openInputs() throws IOException {
            randomInput = directory.openInput(FILE, randomContext);
            values = vectorValues(randomInput);
            sequentialInput = directory.openInput(
                FILE,
                IOContext.DEFAULT.withHints(FileTypeHint.DATA, FileDataHint.KNN_VECTORS, DataAccessHint.SEQUENTIAL)
            );
            sequentialValues = vectorValues(sequentialInput);
        }

        private FloatVectorValues vectorValues(final IndexInput input) throws IOException {
            final int byteSize = dimension * Float.BYTES;
            final IndexInput slice = input.slice("vector data", DATA_OFFSET, (long) count * byteSize);
            if ("dio".equals(readPath) && (slice instanceof DirectIOVectorIndexInput) == false) {
                throw new IllegalStateException(
                    "Direct I/O declined "
                        + dir.resolve(FILE)
                        + ": it needs a file of at least 10 MiB on a file system that supports O_DIRECT, such as ext4 or XFS"
                );
            }
            return new OffHeapFloatVectorValues.DenseOffHeapVectorValues(dimension, count, slice, byteSize, scorer, SIMILARITY);
        }

        private void printReadPool() {
            long rejected = 0;
            for (final ThreadPoolStats.Stats stats : threadPool.stats()) {
                if (DIRECT_IO_READ_THREAD_POOL.equals(stats.getName())) {
                    rejected = stats.getRejected();
                }
            }
            final ThreadPool.Info info = threadPool.info(DIRECT_IO_READ_THREAD_POOL);
            // A rejected range is read on the search thread when the scorer reaches it. The line break moves the line off
            // the "Iteration N:" prefix JMH has already printed.
            System.out.println();
            System.out.println(
                "# Read pool: "
                    + info.getMax()
                    + " threads, a queue of "
                    + info.getQueueSize().singles()
                    + ", "
                    + rejected
                    + " ranges rejected in the trial"
            );
        }
    }

    /** The queries {@code batch} reads: each a sorted set of candidate ordinals, scored against one of 256 targets. */
    @State(Scope.Benchmark)
    public static class Queries {

        /**
         * {@code uniform}: 20,000 queries of 200 ordinals drawn from the whole file. {@code filteredNN}, such as
         * {@code filtered10}: 2,000 queries, each the first 1,000 vectors that an NN% filter passes, walking up from a
         * random vector.
         */
        @Param({ "uniform", "filtered10" })
        public String source;

        int[][] ordinals;
        float[][] targets;

        /**
         * Draws the queries and their targets.
         *
         * @param data the vector file, for its shape
         */
        @Setup(Level.Trial)
        public void setUp(final VectorData data) {
            if ("uniform".equals(source)) {
                ordinals = uniform(data.count);
            } else if (source.startsWith("filtered")) {
                ordinals = filtered(data.count, Integer.parseInt(source.substring("filtered".length())));
            } else {
                throw new IllegalArgumentException("source must be uniform or filteredNN, such as filtered10: " + source);
            }
            final SplittableRandom random = new SplittableRandom(SEED + 3);
            targets = new float[TARGETS][data.dimension];
            for (final float[] target : targets) {
                for (int d = 0; d < target.length; d++) {
                    target[d] = random.nextFloat() * 2 - 1;
                }
            }
        }

        private static int[][] uniform(final int count) {
            final SplittableRandom random = new SplittableRandom(SEED + 1);
            final int[][] queries = new int[UNIFORM_QUERIES][];
            for (int q = 0; q < queries.length; q++) {
                queries[q] = random.ints(0, count).distinct().limit(Math.min(UNIFORM_CANDIDATES, count)).sorted().toArray();
            }
            return queries;
        }

        private static int[][] filtered(final int count, final int percent) {
            if (percent < 1 || percent > 100) {
                throw new IllegalArgumentException("a filter passes from 1% to 100% of the vectors, not " + percent + "%");
            }
            final SplittableRandom random = new SplittableRandom(SEED + 2);
            final int[][] queries = new int[FILTERED_QUERIES][];
            for (int q = 0; q < queries.length; q++) {
                final int start = random.nextInt(count);
                final int[] matches = new int[Math.min(FILTERED_MATCHES, count)];
                int n = 0;
                for (int step = 0; step < count && n < matches.length; step++) {
                    if (random.nextInt(100) < percent) {
                        matches[n++] = (start + step) % count;
                    }
                }
                if (n == 0) {
                    throw new IllegalArgumentException("a " + percent + "% filter passed none of " + count + " vectors");
                }
                queries[q] = Arrays.copyOf(matches, n);
                Arrays.sort(queries[q]);
            }
            return queries;
        }
    }

    /** One search thread: its query, its next batch, and the query's copy of the vector values and scorer. */
    @State(Scope.Thread)
    public static class Searcher {
        VectorData data;
        Queries queries;
        int query;
        int batch;
        FloatVectorValues values;
        RandomVectorScorer scorer;
        final int[] nodes = new int[BATCH];
        final float[] scores = new float[BATCH];

        /**
         * Spreads the threads evenly over the queries, so that no two read the same candidates at once.
         *
         * @param data the vector file
         * @param queries the queries
         * @param thread this thread's place among the benchmark's threads
         */
        @Setup(Level.Trial)
        public void setUp(final VectorData data, final Queries queries, final ThreadParams thread) {
            this.data = data;
            this.queries = queries;
            query = (int) ((long) thread.getThreadIndex() * queries.ordinals.length / thread.getThreadCount());
        }

        /** Starts a query afresh, since a cold iteration reopens the file. */
        @Setup(Level.Iteration)
        public void setUpIteration() {
            batch = 0;
            values = null;
            scorer = null;
        }
    }

    /** One thread of single reads or scans: its random ordinals and its copies of the vector values. */
    @State(Scope.Thread)
    public static class Reader {
        VectorData data;
        SplittableRandom random;
        FloatVectorValues values;
        FloatVectorValues sequentialValues;

        /**
         * Seeds this thread's ordinals.
         *
         * @param data the vector file
         * @param thread this thread's place among the benchmark's threads
         */
        @Setup(Level.Trial)
        public void setUp(final VectorData data, final ThreadParams thread) {
            this.data = data;
            random = new SplittableRandom(SEED + thread.getThreadIndex());
        }

        /** Takes new copies of the vector values on the next read, since a cold iteration reopens the file. */
        @Setup(Level.Iteration)
        public void setUpIteration() {
            values = null;
            sequentialValues = null;
        }
    }

    /**
     * Scores the next batch of up to 64 of a query's candidates with one bulk score call, which prefetches them first, as
     * rescoring and exact search do. A query's first batch takes a new copy of the vector values and a scorer for the
     * query's target, as each query does on a node.
     *
     * @param searcher this thread's searcher
     * @return the batch's scores, in the order of its candidates
     * @throws IOException if a read fails
     */
    @Benchmark
    public float[] batch(final Searcher searcher) throws IOException {
        final int[] candidates = searcher.queries.ordinals[searcher.query];
        if (searcher.batch == 0) {
            searcher.values = searcher.data.values.copy();
            searcher.scorer = searcher.data.scorer.getRandomVectorScorer(
                SIMILARITY,
                searcher.values,
                searcher.queries.targets[searcher.query % TARGETS]
            );
        }
        final int from = searcher.batch * BATCH;
        final int n = Math.min(BATCH, candidates.length - from);
        System.arraycopy(candidates, from, searcher.nodes, 0, n);
        searcher.scorer.bulkScore(searcher.nodes, searcher.scores, n);
        if (from + n == candidates.length) {
            searcher.query = (searcher.query + 1) % searcher.queries.ordinals.length;
            searcher.batch = 0;
        } else {
            searcher.batch++;
        }
        return searcher.scores;
    }

    /**
     * Reads one vector at a random ordinal, with no prefetch: a read path's cost for one isolated read.
     *
     * @param reader this thread's reader
     * @return the vector
     * @throws IOException if the read fails
     */
    @Benchmark
    public float[] single(final Reader reader) throws IOException {
        if (reader.values == null) {
            reader.values = reader.data.values.copy();
        }
        return reader.values.vectorValue(reader.random.nextInt(reader.data.count));
    }

    /**
     * Reads 1,024 consecutive vectors from an input opened for sequential reads, which Direct I/O reads through its
     * 256 KiB sequential buffer and mmap with sequential advice.
     *
     * @param reader this thread's reader
     * @return the sum of the vectors' first floats
     * @throws IOException if a read fails
     */
    @Benchmark
    public float scan(final Reader reader) throws IOException {
        if (reader.sequentialValues == null) {
            reader.sequentialValues = reader.data.sequentialValues.copy();
        }
        final int start = reader.random.nextInt(reader.data.count / SCAN_VECTORS) * SCAN_VECTORS;
        float sum = 0;
        for (int ord = start; ord < start + SCAN_VECTORS; ord++) {
            sum += reader.sequentialValues.vectorValue(ord)[0];
        }
        return sum;
    }

    private static MMapDirectory mmap(final Path dir) throws IOException {
        final MMapDirectory mmap = new MMapDirectory(dir);
        // As OpenSearch's hybridfs and mmapfs stores set it, so the inputs' hints become madvise calls.
        mmap.setReadAdvice(MMapDirectory.ADVISE_BY_CONTEXT);
        if (MMapDirectory.supportsMadvise() == false) {
            mmap.close();
            throw new IllegalStateException("mmap would ignore its read advice: madvise needs --enable-native-access=ALL-UNNAMED");
        }
        return mmap;
    }

    private static void writeVectors(final Directory directory, final int count, final int dimension) throws IOException {
        final SplittableRandom random = new SplittableRandom(SEED);
        final byte[] bytes = new byte[dimension * Float.BYTES];
        final FloatBuffer floats = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
        try (IndexOutput out = directory.createOutput(FILE, IOContext.DEFAULT)) {
            out.writeBytes(new byte[DATA_OFFSET], DATA_OFFSET);
            for (int v = 0; v < count; v++) {
                for (int d = 0; d < dimension; d++) {
                    floats.put(d, random.nextFloat() * 2 - 1);
                }
                out.writeBytes(bytes, bytes.length);
            }
        }
        // Synced, so the kernel writes nothing back during the iterations, and a cold drop can evict every page.
        directory.sync(List.of(FILE));
    }

    // Java has no call that drops a file's pages, so dd's nocache flag asks the kernel to (POSIX_FADV_DONTNEED).
    private static void dropFromPageCache(final Path file) throws IOException {
        final Process dd = new ProcessBuilder("dd", "if=" + file, "iflag=nocache", "count=0").redirectErrorStream(true).start();
        final String output;
        try (InputStream in = dd.getInputStream()) {
            output = new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
        try {
            if (dd.waitFor() != 0) {
                throw new IOException("dd could not drop " + file + " from the page cache: " + output);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("interrupted while dropping " + file + " from the page cache", e);
        }
    }
}
