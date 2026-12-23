/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.backward_codecs.KNN9120Codec;

import org.apache.lucene.index.FieldInfo;
import org.apache.lucene.index.StoredFieldVisitor;
import org.opensearch.index.fieldvisitor.FieldsVisitor;
import org.opensearch.index.mapper.RoutingFieldMapper;
import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.codec.KNNCodecTestUtil;

import java.io.IOException;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

public class KNN9120DerivedSourceStoredFieldVisitorTests extends KNNTestCase {

    private static final String TEST_ROUTING_VALUE = "company-1";
    private static final int TEST_DOC_ID = 0;

    public void testBinaryField() throws Exception {
        StoredFieldVisitor delegate = mock(StoredFieldVisitor.class);
        doAnswer(invocationOnMock -> null).when(delegate).binaryField(any(), (byte[]) any());
        DerivedSourceVectorInjector derivedSourceVectorInjector = mock(DerivedSourceVectorInjector.class);
        when(derivedSourceVectorInjector.injectVectors(anyInt(), any())).thenReturn(new byte[0]);
        KNN9120DerivedSourceStoredFieldVisitor derivedSourceStoredFieldVisitor = new KNN9120DerivedSourceStoredFieldVisitor(
            delegate,
            0,
            derivedSourceVectorInjector
        );

        // When field is not _source, then do not call the injector
        derivedSourceStoredFieldVisitor.binaryField(KNNCodecTestUtil.FieldInfoBuilder.builder("test").build(), (byte[]) null);
        verify(derivedSourceVectorInjector, times(0)).injectVectors(anyInt(), any());
        verify(delegate, times(1)).binaryField(any(), (byte[]) any());

        // When field is not _source, then do call the injector
        derivedSourceStoredFieldVisitor.binaryField(KNNCodecTestUtil.FieldInfoBuilder.builder("_source").build(), (byte[]) null);
        verify(derivedSourceVectorInjector, times(1)).injectVectors(anyInt(), any());
        verify(delegate, times(2)).binaryField(any(), (byte[]) any());
    }

    public void testStringField_whenRoutingField_delegatesToDelegate() throws IOException {
        StoredFieldVisitor delegate = mock(StoredFieldVisitor.class);
        DerivedSourceVectorInjector derivedSourceVectorInjector = mock(DerivedSourceVectorInjector.class);
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder(RoutingFieldMapper.NAME).build();

        KNN9120DerivedSourceStoredFieldVisitor visitor = new KNN9120DerivedSourceStoredFieldVisitor(
            delegate,
            TEST_DOC_ID,
            derivedSourceVectorInjector
        );

        visitor.stringField(fieldInfo, TEST_ROUTING_VALUE);

        verify(delegate).stringField(fieldInfo, TEST_ROUTING_VALUE);
        verifyNoInteractions(derivedSourceVectorInjector);
    }

    public void testStringField_whenRoutingField_populatesFieldsVisitor() throws IOException {
        FieldsVisitor fieldsVisitor = new FieldsVisitor(false);
        DerivedSourceVectorInjector derivedSourceVectorInjector = mock(DerivedSourceVectorInjector.class);
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder(RoutingFieldMapper.NAME).build();

        KNN9120DerivedSourceStoredFieldVisitor visitor = new KNN9120DerivedSourceStoredFieldVisitor(
            fieldsVisitor,
            TEST_DOC_ID,
            derivedSourceVectorInjector
        );

        visitor.stringField(fieldInfo, TEST_ROUTING_VALUE);

        assertEquals(TEST_ROUTING_VALUE, fieldsVisitor.routing());
    }

    public void testPrimitiveFields_delegateToDelegate() throws IOException {
        StoredFieldVisitor delegate = mock(StoredFieldVisitor.class);
        DerivedSourceVectorInjector derivedSourceVectorInjector = mock(DerivedSourceVectorInjector.class);
        FieldInfo fieldInfo = KNNCodecTestUtil.FieldInfoBuilder.builder("numeric_field").build();

        KNN9120DerivedSourceStoredFieldVisitor visitor = new KNN9120DerivedSourceStoredFieldVisitor(
            delegate,
            TEST_DOC_ID,
            derivedSourceVectorInjector
        );

        visitor.intField(fieldInfo, 1);
        visitor.longField(fieldInfo, 2L);
        visitor.floatField(fieldInfo, 3.0f);
        visitor.doubleField(fieldInfo, 4.0d);

        verify(delegate).intField(fieldInfo, 1);
        verify(delegate).longField(fieldInfo, 2L);
        verify(delegate).floatField(fieldInfo, 3.0f);
        verify(delegate).doubleField(fieldInfo, 4.0d);
        verifyNoInteractions(derivedSourceVectorInjector);
    }
}
