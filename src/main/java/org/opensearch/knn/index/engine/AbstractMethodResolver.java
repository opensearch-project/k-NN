/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.engine;

import org.opensearch.Version;
import org.opensearch.common.ValidationException;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.VectorDataType;
import org.opensearch.knn.index.mapper.CompressionLevel;
import org.opensearch.knn.index.mapper.Mode;

import java.util.HashMap;
import java.util.Locale;
import java.util.Objects;
import java.util.Map;
import java.util.Set;

import static org.opensearch.knn.common.KNNConstants.METHOD_ENCODER_PARAMETER;
import static org.opensearch.knn.common.KNNConstants.METHOD_PARAMETER_EF_SEARCH;

/**
 * Abstract {@link MethodResolver} with helpful utilitiy functions that can be shared across different
 * implementations
 */
public abstract class AbstractMethodResolver implements MethodResolver {

    /**
     * Utility method to get the compression level from the context
     *
     * @param resolvedKnnMethodContext Resolved method context. Should have an encoder set in the params if available
     * @return {@link CompressionLevel} Compression level that is configured with the {@link KNNMethodContext}
     */
    protected CompressionLevel resolveCompressionLevelFromMethodContext(
        KNNMethodContext resolvedKnnMethodContext,
        KNNMethodConfigContext knnMethodConfigContext,
        Map<String, Encoder> encoderMap
    ) {
        // If the context is null, the compression is not configured or the encoder is not defined, return not configured
        // because the method context does not contain this info
        if (isEncoderSpecified(resolvedKnnMethodContext) == false) {
            return CompressionLevel.x1;
        }
        Encoder encoder = encoderMap.get(getEncoderName(resolvedKnnMethodContext));
        if (encoder == null) {
            return CompressionLevel.NOT_CONFIGURED;
        }
        return encoder.calculateCompressionLevel(getEncoderComponentContext(resolvedKnnMethodContext), knnMethodConfigContext);
    }

    protected void resolveMethodParams(
        MethodComponentContext methodComponentContext,
        KNNMethodConfigContext knnMethodConfigContext,
        MethodComponent methodComponent
    ) {
        Map<String, Object> resolvedParams = MethodComponent.getParameterMapWithDefaultsAdded(
            methodComponentContext,
            methodComponent,
            knnMethodConfigContext
        );
        // Leave a defaulted ef_search out so search can tell it from one set in the mapping, which must win over
        // index.knn.algo_param.ef_search. The build still gets the default: the library indexing context fills it in again.
        if (methodComponentContext.getParameters().containsKey(METHOD_PARAMETER_EF_SEARCH) == false) {
            resolvedParams.remove(METHOD_PARAMETER_EF_SEARCH);
        }
        methodComponentContext.getParameters().putAll(resolvedParams);
    }

    protected KNNMethodContext initResolvedKNNMethodContext(
        KNNMethodContext originalMethodContext,
        KNNEngine knnEngine,
        SpaceType spaceType,
        String methodName
    ) {
        if (originalMethodContext == null) {
            return new KNNMethodContext(knnEngine, spaceType, new MethodComponentContext(methodName, new HashMap<>()));
        }
        return new KNNMethodContext(originalMethodContext);
    }

    protected String getEncoderName(KNNMethodContext knnMethodContext) {
        if (isEncoderSpecified(knnMethodContext) == false) {
            return null;
        }

        MethodComponentContext methodComponentContext = getEncoderComponentContext(knnMethodContext);
        if (methodComponentContext == null) {
            return null;
        }

        return methodComponentContext.getName();
    }

    protected MethodComponentContext getEncoderComponentContext(KNNMethodContext knnMethodContext) {
        if (isEncoderSpecified(knnMethodContext) == false) {
            return null;
        }

        return (MethodComponentContext) knnMethodContext.getMethodComponentContext().getParameters().get(METHOD_ENCODER_PARAMETER);
    }

    /**
     * Determine if the encoder parameter is specified
     *
     * @param knnMethodContext {@link KNNMethodContext}
     * @return true is the encoder is specified in the structure; false otherwise
     */
    protected boolean isEncoderSpecified(KNNMethodContext knnMethodContext) {
        return knnMethodContext != null
            && knnMethodContext.getMethodComponentContext().getParameters() != null
            && knnMethodContext.getMethodComponentContext().getParameters().containsKey(METHOD_ENCODER_PARAMETER);
    }

    protected boolean shouldEncoderBeResolved(KNNMethodContext knnMethodContext, KNNMethodConfigContext knnMethodConfigContext) {
        // The encoder should not be resolved if:
        // 1. The encoder is specified
        // 2. The compression is x1
        // 3. The compression is not specified and the mode is not disk-based
        // 4. The data type has no SQ path (only float and half_float do)
        if (isEncoderSpecified(knnMethodContext)) {
            return false;
        }

        if (knnMethodConfigContext.getCompressionLevel() == CompressionLevel.x1) {
            return false;
        }

        if (CompressionLevel.isConfigured(knnMethodConfigContext.getCompressionLevel()) == false
            && Mode.ON_DISK != knnMethodConfigContext.getMode()) {
            return false;
        }

        VectorDataType vectorDataType = knnMethodConfigContext.getVectorDataType();
        if (vectorDataType != VectorDataType.FLOAT && vectorDataType != VectorDataType.HALF_FLOAT) {
            return false;
        }

        return true;
    }

    protected ValidationException validateNotTrainingContext(
        boolean shouldRequireTraining,
        KNNEngine knnEngine,
        ValidationException validationException
    ) {
        if (shouldRequireTraining) {
            validationException = validationException == null ? new ValidationException() : validationException;
            validationException.addValidationError(
                String.format(Locale.ROOT, "Cannot use \"%s\" engine from training context", knnEngine.getName())
            );
        }

        return validationException;
    }

    /**
     * Rejects a compression level that is not in the supported set for the given engine.
     *
     * <p>{@code vectorDataType} is named in the error when known, because an engine can support a level for
     * one data type and not another -- lucene supports x4 for float but not for half_float -- and an
     * engine-only message would be misleading there. It may be null (see {@link KNNMethodConfigContext#EMPTY}),
     * in which case the message names only the engine.
     */
    protected ValidationException validateCompressionSupported(
        CompressionLevel compressionLevel,
        Set<CompressionLevel> supportedCompressionLevels,
        KNNEngine knnEngine,
        VectorDataType vectorDataType,
        ValidationException validationException
    ) {
        if (CompressionLevel.isConfigured(compressionLevel) && supportedCompressionLevels.contains(compressionLevel) == false) {
            validationException = validationException == null ? new ValidationException() : validationException;
            validationException.addValidationError(
                vectorDataType == null
                    ? String.format(
                        Locale.ROOT,
                        "\"%s\" does not support \"%s\" compression",
                        knnEngine.getName(),
                        compressionLevel.getName()
                    )
                    : String.format(
                        Locale.ROOT,
                        "\"%s\" with \"%s\" data type does not support \"%s\" compression",
                        knnEngine.getName(),
                        vectorDataType.getValue(),
                        compressionLevel.getName()
                    )
            );
        }
        return validationException;
    }

    protected ValidationException validateCompressionNotx1WhenOnDisk(
        KNNMethodConfigContext knnMethodConfigContext,
        ValidationException validationException
    ) {
        if (knnMethodConfigContext.getCompressionLevel() == CompressionLevel.x1 && knnMethodConfigContext.getMode() == Mode.ON_DISK) {
            validationException = validationException == null ? new ValidationException() : validationException;
            validationException.addValidationError(
                String.format(Locale.ROOT, "Cannot specify \"x1\" compression level when using \"%s\" mode", Mode.ON_DISK.getName())
            );
        }
        return validationException;
    }

    protected void validateCompressionConflicts(CompressionLevel originalCompressionLevel, CompressionLevel resolvedCompressionLevel) {
        if (CompressionLevel.isConfigured(originalCompressionLevel)
            && CompressionLevel.isConfigured(resolvedCompressionLevel)
            && resolvedCompressionLevel != originalCompressionLevel) {
            ValidationException validationException = new ValidationException();
            validationException.addValidationError("Cannot specify an encoder that conflicts with the provided compression level");
            throw validationException;
        }
    }

    /**
     * Resolves the default compression level from the config context. If the compression level is explicitly
     * configured, returns it directly. Otherwise, for ON_DISK mode on V_3_6_0+, returns the data type's SQ
     * 1-bit level (x32 for float, x16 for half_float; float when the context carries no data type); for
     * ON_DISK mode on earlier versions, returns the provided fallback; otherwise returns x1.
     *
     * @param knnMethodConfigContext the config context
     * @param priorVersionOnDiskDefault the default compression for ON_DISK mode before V_3_6_0
     * @return the resolved default compression level
     */
    protected CompressionLevel getDefaultCompressionLevel(
        KNNMethodConfigContext knnMethodConfigContext,
        CompressionLevel priorVersionOnDiskDefault
    ) {
        if (CompressionLevel.isConfigured(knnMethodConfigContext.getCompressionLevel())) {
            return knnMethodConfigContext.getCompressionLevel();
        }
        if (knnMethodConfigContext.getMode() != Mode.ON_DISK) {
            return CompressionLevel.x1;
        }
        Version version = knnMethodConfigContext.getVersionCreated();
        if (version != null && version.onOrAfter(Version.V_3_6_0)) {
            VectorDataType vectorDataType = Objects.requireNonNullElse(knnMethodConfigContext.getVectorDataType(), VectorDataType.DEFAULT);
            return CompressionLevel.forBits(Encoder.QuantizationBits.ONE, vectorDataType);
        }
        // Only reachable for float: half_float indices are all 3.6+.
        return priorVersionOnDiskDefault;
    }
}
