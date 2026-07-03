package com.yolo;

/**
 * YOLO letterbox resize metadata for mapping coordinates back to the original image.
 */
public final class LetterboxTransform {
    private final int inputSize;
    private final int padX;
    private final int padY;
    private final int resizedWidth;
    private final int resizedHeight;
    private final double scale;

    public LetterboxTransform(int originalWidth, int originalHeight, int inputSize) {
        this.inputSize = inputSize;
        this.scale = Math.min((double) inputSize / originalWidth, (double) inputSize / originalHeight);
        // Match PIL/inspect_model.py: int(orig * scale) truncates toward zero.
        this.resizedWidth = (int) (originalWidth * scale);
        this.resizedHeight = (int) (originalHeight * scale);
        this.padX = (inputSize - resizedWidth) / 2;
        this.padY = (inputSize - resizedHeight) / 2;
    }

    public int getInputSize() {
        return inputSize;
    }

    public int getPadX() {
        return padX;
    }

    public int getPadY() {
        return padY;
    }

    public double getScale() {
        return scale;
    }

    public int getResizedWidth() {
        return resizedWidth;
    }

    public int getResizedHeight() {
        return resizedHeight;
    }

    public double toOriginalX(double letterboxX) {
        return (letterboxX - padX) / scale;
    }

    public double toOriginalY(double letterboxY) {
        return (letterboxY - padY) / scale;
    }
}
