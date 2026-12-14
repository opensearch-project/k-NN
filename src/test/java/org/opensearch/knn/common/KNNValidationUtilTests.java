/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.common;

import org.opensearch.knn.KNNTestCase;
import org.opensearch.knn.index.VectorDataType;

import static org.hamcrest.Matchers.containsString;

public class KNNValidationUtilTests extends KNNTestCase {
    public void testValidateVectorDimension_whenBinary_thenVectorSizeShouldBeEightTimesLarger() {
        int vectorLength = randomInt(100) + 1;
        Exception ex = expectThrows(
            IllegalArgumentException.class,
            () -> KNNValidationUtil.validateVectorDimension(vectorLength, vectorLength, VectorDataType.BINARY)
        );
        assertThat(
            ex.getMessage(),
            containsString("The dimension of the binary vector must be 8 times the length of the provided vector.")
        );

        // Expect no exception
        KNNValidationUtil.validateVectorDimension(vectorLength * Byte.SIZE, vectorLength, VectorDataType.BINARY);
    }

    public void testValidateVectorDimension_whenNonBinary_thenVectorSizeShouldBeSameAsDimension() {
        int dimension = randomInt(100);
        VectorDataType vectorDataType = randomInt(1) == 0 ? VectorDataType.FLOAT : VectorDataType.BYTE;
        Exception ex = expectThrows(
            IllegalArgumentException.class,
            () -> KNNValidationUtil.validateVectorDimension(dimension, dimension + 1, vectorDataType)
        );
        assertThat(ex.getMessage(), containsString("Vector dimension mismatch"));

        // Expect no exception
        KNNValidationUtil.validateVectorDimension(dimension, dimension, vectorDataType);
    }

    public void testValidateHalfFloatVectorValue_whenValidValue_thenNoException() {
        KNNValidationUtil.validateHalfFloatVectorValue(0.0f);
        KNNValidationUtil.validateHalfFloatVectorValue(1.0f);
        KNNValidationUtil.validateHalfFloatVectorValue(-1.0f);
        KNNValidationUtil.validateHalfFloatVectorValue(65504.0f);
        KNNValidationUtil.validateHalfFloatVectorValue(-65504.0f);
    }

    public void testValidateHalfFloatVectorValue_whenValueTooLarge_thenThrowException() {
        Exception ex = expectThrows(IllegalArgumentException.class, () -> KNNValidationUtil.validateHalfFloatVectorValue(65505.0f));
        assertThat(ex.getMessage(), containsString("half_float range"));
    }

    public void testValidateHalfFloatVectorValue_whenValueTooSmall_thenThrowException() {
        Exception ex = expectThrows(IllegalArgumentException.class, () -> KNNValidationUtil.validateHalfFloatVectorValue(-65505.0f));
        assertThat(ex.getMessage(), containsString("half_float range"));
    }

    public void testValidateHalfFloatVectorValue_whenNaN_thenThrowException() {
        Exception ex = expectThrows(IllegalArgumentException.class, () -> KNNValidationUtil.validateHalfFloatVectorValue(Float.NaN));
        assertThat(ex.getMessage(), containsString("cannot be NaN"));
    }

    public void testValidateHalfFloatVectorValue_whenPositiveInfinity_thenThrowException() {
        Exception ex = expectThrows(
            IllegalArgumentException.class,
            () -> KNNValidationUtil.validateHalfFloatVectorValue(Float.POSITIVE_INFINITY)
        );
        assertThat(ex.getMessage(), containsString("cannot be infinity"));
    }

    public void testValidateHalfFloatVectorValue_whenNegativeInfinity_thenThrowException() {
        Exception ex = expectThrows(
            IllegalArgumentException.class,
            () -> KNNValidationUtil.validateHalfFloatVectorValue(Float.NEGATIVE_INFINITY)
        );
        assertThat(ex.getMessage(), containsString("cannot be infinity"));
    }

    public void testValidateFloatVectorValueArray_whenAllFinite_thenNoException() {
        KNNValidationUtil.validateFloatVectorValue(new float[] { 1.0f, -2.5f, 0.0f, 3.14f });
        KNNValidationUtil.validateFloatVectorValue((float[]) null); // null is a no-op
    }

    public void testValidateFloatVectorValueArray_whenContainsNaN_thenThrowException() {
        Exception ex = expectThrows(
            IllegalArgumentException.class,
            () -> KNNValidationUtil.validateFloatVectorValue(new float[] { 1.0f, Float.NaN, 3.0f })
        );
        assertThat(ex.getMessage(), containsString("cannot be NaN"));
    }

    public void testValidateFloatVectorValueArray_whenContainsInfinity_thenThrowException() {
        Exception ex = expectThrows(
            IllegalArgumentException.class,
            () -> KNNValidationUtil.validateFloatVectorValue(new float[] { 1.0f, Float.POSITIVE_INFINITY, 3.0f })
        );
        assertThat(ex.getMessage(), containsString("cannot be infinity"));
    }
}
