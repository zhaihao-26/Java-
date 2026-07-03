package com.yolo;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * Demo CLI: runs spot center detection and draws a crosshair on the input image.
 */
public final class KeypointVisualizer {
    private static final int CROSSHAIR_ARM_LENGTH = 30;

    private KeypointVisualizer() {
    }

    public static void main(String[] args) throws Exception {
        Path baseDir = args.length > 0 ? Paths.get(args[0]) : Paths.get("..").toAbsolutePath().normalize();
        Path modelPath = baseDir.resolve("best.onnx");
        Path imagePath = baseDir.resolve("test.PNG");
        Path outputPath = baseDir.resolve("test.PNG");

        System.out.println("Model : " + modelPath);
        System.out.println("Image : " + imagePath);
        System.out.println("Output: " + outputPath);

        BufferedImage image = ImageUtils.loadImage(imagePath);
        System.out.printf("Original image size: %dx%d%n", image.getWidth(), image.getHeight());

        try (SpotCenterDetector detector = new SpotCenterDetector(modelPath)) {
            SpotCenterResult result = detector.detect(image);
            if (!result.isDetected()) {
                System.out.println("No spot detected above confidence threshold.");
                return;
            }

            System.out.println("Detection result: " + result);
            int centerX = (int) Math.round(result.getX());
            int centerY = (int) Math.round(result.getY());
            System.out.printf("Draw crosshair at pixel: (%d, %d)%n", centerX, centerY);

            BufferedImage annotated = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_INT_RGB);
            Graphics2D graphics = annotated.createGraphics();
            graphics.drawImage(image, 0, 0, null);
            ImageUtils.drawCrosshair(graphics, centerX, centerY, CROSSHAIR_ARM_LENGTH, Color.GREEN);
            graphics.dispose();

            ImageUtils.saveImage(annotated, outputPath);
            System.out.println("Annotated image saved to: " + outputPath);
        }
    }
}
