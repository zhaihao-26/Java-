package com.yolo;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.awt.image.ColorConvertOp;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Path;
import javax.imageio.ImageIO;

public final class ImageUtils {
    private static final int LETTERBOX_COLOR = 114;

    private ImageUtils() {
    }

    public static BufferedImage loadImage(Path imagePath) throws IOException {
        BufferedImage image = ImageIO.read(imagePath.toFile());
        if (image == null) {
            throw new IOException("Failed to read image: " + imagePath);
        }
        return toRgbImage(image);
    }

    public static BufferedImage loadImage(byte[] imageBytes) throws IOException {
        BufferedImage image = ImageIO.read(new ByteArrayInputStream(imageBytes));
        if (image == null) {
            throw new IOException("Failed to read image from byte array");
        }
        return toRgbImage(image);
    }

    /**
     * Converts any decoded image to 8-bit sRGB, matching {@code PIL.Image.convert("RGB")}.
     * ImageIO often ignores embedded ICC profiles, which can shift colors enough for NMS to drop all boxes.
     */
    static BufferedImage toRgbImage(BufferedImage source) {
        if (source.getType() == BufferedImage.TYPE_INT_RGB
                && source.getColorModel().getColorSpace().isCS_sRGB()) {
            return source;
        }

        BufferedImage rgb = new BufferedImage(source.getWidth(), source.getHeight(), BufferedImage.TYPE_INT_RGB);
        ColorConvertOp convertToSrgb = new ColorConvertOp(null);
        convertToSrgb.filter(source, rgb);
        return rgb;
    }

    public static float[] toModelInput(BufferedImage image, int inputSize, LetterboxTransform transform) {
        BufferedImage letterboxed = letterbox(image, inputSize, transform);
        float[] input = new float[3 * inputSize * inputSize];
        int channelSize = inputSize * inputSize;

        for (int y = 0; y < inputSize; y++) {
            for (int x = 0; x < inputSize; x++) {
                int rgb = letterboxed.getRGB(x, y);
                int r = (rgb >> 16) & 0xFF;
                int g = (rgb >> 8) & 0xFF;
                int b = rgb & 0xFF;
                int index = y * inputSize + x;
                input[index] = r / 255.0f;
                input[channelSize + index] = g / 255.0f;
                input[(2 * channelSize) + index] = b / 255.0f;
            }
        }
        return input;
    }

    private static BufferedImage letterbox(BufferedImage source, int inputSize, LetterboxTransform transform) {
        int resizedWidth = transform.getResizedWidth();
        int resizedHeight = transform.getResizedHeight();

        BufferedImage resized = new BufferedImage(resizedWidth, resizedHeight, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = resized.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(source, 0, 0, resizedWidth, resizedHeight, null);
        g.dispose();

        BufferedImage canvas = new BufferedImage(inputSize, inputSize, BufferedImage.TYPE_INT_RGB);
        Graphics2D canvasGraphics = canvas.createGraphics();
        canvasGraphics.setColor(new Color(LETTERBOX_COLOR, LETTERBOX_COLOR, LETTERBOX_COLOR));
        canvasGraphics.fillRect(0, 0, inputSize, inputSize);
        canvasGraphics.drawImage(resized, transform.getPadX(), transform.getPadY(), null);
        canvasGraphics.dispose();
        return canvas;
    }

    public static void drawCrosshair(Graphics2D graphics, int centerX, int centerY, int armLength, Color color) {
        graphics.setColor(color);
        graphics.setStroke(new BasicStroke(2.0f));
        graphics.drawLine(centerX - armLength, centerY, centerX + armLength, centerY);
        graphics.drawLine(centerX, centerY - armLength, centerX, centerY + armLength);
        graphics.fillOval(centerX - 3, centerY - 3, 6, 6);
    }

    public static void saveImage(BufferedImage image, Path outputPath) throws IOException {
        String fileName = outputPath.getFileName().toString().toLowerCase();
        String format = fileName.endsWith(".png") ? "png" : "jpg";
        if (!ImageIO.write(image, format, outputPath.toFile())) {
            throw new IOException("No ImageIO writer available for: " + outputPath);
        }
    }
}
