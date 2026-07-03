package com.yolo;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.Collections;

/**
 * YOLO11 pose ONNX backend for spot (光斑) center detection.
 *
 * <p>Loads the model once and reuses the ONNX session across calls.
 * {@link OrtSession} is not thread-safe; concurrent {@code detect} calls are serialized.
 */
public final class SpotCenterDetector implements AutoCloseable {
    private static final int INPUT_SIZE = 320;

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;
    private final String outputName;
    private final float confidenceThreshold;

    public SpotCenterDetector(String modelPath) throws OrtException {
        this(modelPath, 0.1f);
    }

    public SpotCenterDetector(Path modelPath) throws OrtException {
        this(modelPath.toString(), 0.1f);
    }

    public SpotCenterDetector(String modelPath, float confidenceThreshold) throws OrtException {
        this.confidenceThreshold = confidenceThreshold;
        this.environment = OrtEnvironment.getEnvironment();
        this.session = environment.createSession(modelPath, new OrtSession.SessionOptions());
        this.inputName = session.getInputNames().iterator().next();
        this.outputName = session.getOutputNames().iterator().next();
    }

    public SpotCenterResult detect(BufferedImage image) {
        int originalWidth = image.getWidth();
        int originalHeight = image.getHeight();
        LetterboxTransform transform = new LetterboxTransform(originalWidth, originalHeight, INPUT_SIZE);
        float[] inputData = ImageUtils.toModelInput(image, INPUT_SIZE, transform);

        synchronized (session) {
            try {
                long[] inputShape = {1, 3, INPUT_SIZE, INPUT_SIZE};
                try (OnnxTensor inputTensor = OnnxTensor.createTensor(
                        environment, FloatBuffer.wrap(inputData), inputShape)) {
                    try (OrtSession.Result result = session.run(Collections.singletonMap(inputName, inputTensor))) {
                        return parseResult(result, transform);
                    } catch (OrtException exception) {
                        if (isEmptyDetectionFailure(exception)) {
                            return SpotCenterResult.notDetected();
                        }
                        throw new IllegalStateException("ONNX inference failed", exception);
                    }
                }
            } catch (OrtException exception) {
                throw new IllegalStateException("ONNX inference failed", exception);
            }
        }
    }

    public SpotCenterResult detect(byte[] imageBytes) throws IOException {
        return detect(ImageUtils.loadImage(imageBytes));
    }

    public SpotCenterResult detectSpotCenter(BufferedImage image) {
        return detect(image);
    }

    public SpotCenterResult detectSpotCenter(byte[] imageBytes) throws IOException {
        return detect(imageBytes);
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }

    private SpotCenterResult parseResult(OrtSession.Result result, LetterboxTransform transform) throws OrtException {
        Object outputValue = result.get(outputName).get().getValue();
        var detectionRow = YoloPoseOutputParser.firstDetectionRow(outputValue);
        if (detectionRow.isEmpty()) {
            return SpotCenterResult.notDetected();
        }

        var parsed = YoloPoseOutputParser.parse(detectionRow.get(), confidenceThreshold);
        if (parsed.isEmpty()) {
            return SpotCenterResult.notDetected();
        }

        YoloPoseOutputParser.Detection detection = parsed.get();
        float letterboxX = detection.keypointX();
        float letterboxY = detection.keypointY();
        if (letterboxX <= 1.0f && letterboxY <= 1.0f
                && detection.x2() <= 1.0f && detection.y2() <= 1.0f) {
            letterboxX *= INPUT_SIZE;
            letterboxY *= INPUT_SIZE;
        }

        double originalX = transform.toOriginalX(letterboxX);
        double originalY = transform.toOriginalY(letterboxY);
        return SpotCenterResult.of(originalX, originalY, detection.confidence());
    }

    private static boolean isEmptyDetectionFailure(OrtException exception) {
        String message = exception.getMessage();
        return message != null
                && message.contains("Reshape")
                && message.contains("{0,8}")
                && message.contains("{1,1,8}");
    }
}
