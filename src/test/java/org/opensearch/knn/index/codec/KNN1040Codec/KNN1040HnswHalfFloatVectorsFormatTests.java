/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.KNN1040Codec;

import lombok.SneakyThrows;
import org.apache.lucene.codecs.KnnVectorsReader;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.CodecReader;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.NoMergePolicy;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.DataAccessHint;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FilterDirectory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.MMapDirectory;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.codec.util.UnitTestCodec;
import org.opensearch.knn.index.engine.KNNEngine;

import java.util.Arrays;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class KNN1040HnswHalfFloatVectorsFormatTests extends KNNTestCase {

    public void testConstructor_whenDefault_thenSucceeds() {
        KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat();
        assertNotNull(format);
        assertEquals("KNN1040HnswHalfFloatVectorsFormat", format.getName());
    }

    public void testConstructor_whenMaxConnAndBeamWidthProvided_thenSucceeds() {
        KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat(32, 200, 1, null);
        assertNotNull(format);
        assertEquals("KNN1040HnswHalfFloatVectorsFormat", format.getName());
        assertEquals(KNNEngine.getMaxDimensionByEngine(KNNEngine.LUCENE), format.getMaxDimensions("any_field"));
    }

    public void testGetMaxDimensions_whenCalled_thenReturnsLuceneMax() {
        KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat();
        assertEquals(KNNEngine.getMaxDimensionByEngine(KNNEngine.LUCENE), format.getMaxDimensions("any_field"));
    }

    public void testToString_whenCalled_thenContainsParams() {
        KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat(32, 200, 1, null, 500);
        String str = format.toString();
        assertTrue(str.contains("KNN1040HnswHalfFloatVectorsFormat"));
        assertTrue(str.contains("maxConn=32"));
        assertTrue(str.contains("beamWidth=200"));
        assertTrue(str.contains("numMergeWorkers=1"));
        assertTrue(str.contains("mergeExec=null"));
        assertTrue(str.contains("tinySegmentsThreshold=500"));
        assertTrue(str.contains("KNN1040HalfFloatFlatVectorsFormat"));
    }

    public void testConstructor_whenInvalidMaxConn_thenThrows() {
        expectThrows(IllegalArgumentException.class, () -> new KNN1040HnswHalfFloatVectorsFormat(0, 100, 1, null));
    }

    public void testConstructor_whenMaxConnExceedsMaximum_thenThrows() {
        expectThrows(IllegalArgumentException.class, () -> new KNN1040HnswHalfFloatVectorsFormat(513, 100, 1, null));
    }

    public void testConstructor_whenInvalidBeamWidth_thenThrows() {
        expectThrows(IllegalArgumentException.class, () -> new KNN1040HnswHalfFloatVectorsFormat(16, 0, 1, null));
    }

    public void testConstructor_whenBeamWidthExceedsMaximum_thenThrows() {
        expectThrows(IllegalArgumentException.class, () -> new KNN1040HnswHalfFloatVectorsFormat(16, 3201, 1, null));
    }

    public void testConstructor_whenSingleWorkerWithExecutor_thenThrows() {
        ExecutorService mergeExec = Executors.newFixedThreadPool(1);
        try {
            expectThrows(IllegalArgumentException.class, () -> new KNN1040HnswHalfFloatVectorsFormat(16, 100, 1, mergeExec));
        } finally {
            mergeExec.shutdownNow();
        }
    }

    public void testConstructor_whenMultipleWorkersWithExecutor_thenSucceeds() {
        ExecutorService mergeExec = Executors.newFixedThreadPool(2);
        try {
            KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat(16, 100, 2, mergeExec);
            assertNotNull(format);
            assertEquals("KNN1040HnswHalfFloatVectorsFormat", format.getName());
        } finally {
            mergeExec.shutdownNow();
        }
    }

    public void testConstructor_whenCustomTinySegmentsThreshold_thenSucceeds() {
        KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat(16, 100, 1, null, 500);
        assertNotNull(format);
        assertEquals("KNN1040HnswHalfFloatVectorsFormat", format.getName());
    }

    public void testConstructor_whenZeroTinySegmentsThreshold_thenSucceeds() {
        KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat(16, 100, 1, null, 0);
        assertNotNull(format);
        assertEquals("KNN1040HnswHalfFloatVectorsFormat", format.getName());
    }

    public void testConstructor_whenMaxValueTinySegmentsThreshold_thenSucceeds() {
        KNN1040HnswHalfFloatVectorsFormat format = new KNN1040HnswHalfFloatVectorsFormat(16, 100, 1, null, Integer.MAX_VALUE);
        assertNotNull(format);
        assertEquals("KNN1040HnswHalfFloatVectorsFormat", format.getName());
    }

    @SneakyThrows
    public void testOpenReader_thenHalfFloatVectorsAdvisedRandomForSearchAndSequentialForMerge() {
        final int dim = 128;
        final int numDocs = 512; // 128 KiB of FP16 vectors exceeds a 64 KiB OS page.
        try (MMapDirectory dir = new MMapDirectory(createTempDir())) {
            try (
                IndexWriter writer = new IndexWriter(
                    dir,
                    new IndexWriterConfig().setCodec(new UnitTestCodec(KNN1040HnswHalfFloatVectorsFormat::new))
                        .setUseCompoundFile(false)
                        .setMergePolicy(NoMergePolicy.INSTANCE)
                )
            ) {
                for (int i = 0; i < numDocs; i++) {
                    final float[] vec = new float[dim];
                    Arrays.fill(vec, i + 0.5f);
                    final Document doc = new Document();
                    doc.add(new KnnFloatVectorField("field", vec, VectorSimilarityFunction.EUCLIDEAN));
                    writer.addDocument(doc);
                }
                writer.commit();
            }

            dir.setReadAdvice(MMapDirectory.ADVISE_BY_CONTEXT);
            final Set<String> randomAccessOpens = ConcurrentHashMap.newKeySet();
            final Set<String> sequentialMergeOpens = ConcurrentHashMap.newKeySet();
            final Directory trackingDir = new FilterDirectory(dir) {
                @Override
                public IndexInput openInput(final String name, final IOContext context) throws java.io.IOException {
                    if (context.context() == IOContext.Context.MERGE && context.hints().contains(DataAccessHint.SEQUENTIAL)) {
                        sequentialMergeOpens.add(name);
                    } else if (context.hints().contains(DataAccessHint.RANDOM)) {
                        randomAccessOpens.add(name);
                    }
                    return super.openInput(name, context);
                }
            };

            try (DirectoryReader reader = DirectoryReader.open(trackingDir)) {
                assertTrue(randomAccessOpens.toString(), randomAccessOpens.stream().anyMatch(name -> name.endsWith(".vec")));
                assertTrue(sequentialMergeOpens.isEmpty());

                final CodecReader leaf = (CodecReader) reader.leaves().get(0).reader();
                final KnnVectorsReader mergeReader = leaf.getVectorReader().getMergeInstance();
                if (MMapDirectory.supportsMadvise()) {
                    assertTrue(
                        "Merge instance must reopen .vec with MERGE+SEQUENTIAL: " + sequentialMergeOpens,
                        sequentialMergeOpens.stream().anyMatch(name -> name.endsWith(".vec"))
                    );
                }
                mergeReader.checkIntegrity();
                assertEquals(numDocs, mergeReader.getFloatVectorValues("field").size());
                mergeReader.finishMerge();
            }
        }
    }
}
