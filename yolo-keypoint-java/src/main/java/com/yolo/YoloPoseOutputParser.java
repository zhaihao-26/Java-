package com.yolo;

import java.util.Arrays;
import java.util.Optional;

/**
 * Parses Ultralytics YOLO pose ONNX output with embedded NMS.
 *
 * <p>Output shape {@code (1, max_det, 8)} for a single-keypoint pose model:
 * <pre>
 *   [x1, y1, x2, y2, confidence, class_id, keypoint_x, keypoint_y]
 * </pre>
 * Coordinates are in letterbox input space (e.g. 320x320).
 */
public final class YoloPoseOutputParser {
    private static final int BOX_FIELDS = 4;
    private static final int META_FIELDS = 2;
    private static final int KEYPOINT_FIELDS = 2;
    private static final int EXPECTED_FIELDS = BOX_FIELDS + META_FIELDS + KEYPOINT_FIELDS;

    private YoloPoseOutputParser() {
    }

    public static Optional<Detection> parse(float[] output, float confidenceThreshold) {
        if (output == null || output.length < EXPECTED_FIELDS) {
            return Optional.empty();
        }

        float confidence = output[4];
        if (confidence < confidenceThreshold) {
            return Optional.empty();
        }

        float keypointX = output[6];
        float keypointY = output[7];
        if (keypointX <= 0.0f && keypointY <= 0.0f) {
            return Optional.empty();
        }

        return Optional.of(new Detection(
                output[0],
                output[1],
                output[2],
                output[3],
                confidence,
                (int) output[5],
                keypointX,
                keypointY
        ));
    }

    /**
     * Returns the first detection row from ONNX output, or empty when NMS found no boxes.
     */
    public static Optional<float[]> firstDetectionRow(Object onnxValue) {
        if (onnxValue instanceof float[][][] tensor) {
            if (tensor.length == 0 || tensor[0].length == 0) {
                return Optional.empty();
            }
            return Optional.of(tensor[0][0]);
        }
        if (onnxValue instanceof float[][] tensor) {
            if (tensor.length == 0) {
                return Optional.empty();
            }
            return Optional.of(tensor[0]);
        }
        if (onnxValue instanceof float[] tensor) {
            if (tensor.length == 0) {
                return Optional.empty();
            }
            return Optional.of(tensor);
        }
        throw new IllegalArgumentException("Unsupported ONNX output type: " + onnxValue.getClass().getName());
    }

    public static float[] flattenOutput(Object onnxValue) {
        return firstDetectionRow(onnxValue).orElse(new float[0]);
    }

    public record Detection(
            float x1,
            float y1,
            float x2,
            float y2,
            float confidence,
            int classId,
            float keypointX,
            float keypointY
    ) {
        @Override
        public String toString() {
            return "Detection{"
                    + "box=[" + x1 + ", " + y1 + ", " + x2 + ", " + y2 + "]"
                    + ", confidence=" + confidence
                    + ", classId=" + classId
                    + ", keypoint=[" + keypointX + ", " + keypointY + "]}";
        }
    }

    public static String describeRaw(float[] values) {
        return Arrays.toString(values);
    }
}
