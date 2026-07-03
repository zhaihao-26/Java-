package com.yolo;

/**
 * Spot (光斑) center detection result in original image coordinates.
 */
public final class SpotCenterResult {
    private final boolean detected;
    private final double x;
    private final double y;
    private final float confidence;

    private SpotCenterResult(boolean detected, double x, double y, float confidence) {
        this.detected = detected;
        this.x = x;
        this.y = y;
        this.confidence = confidence;
    }

    public static SpotCenterResult notDetected() {
        return new SpotCenterResult(false, 0.0, 0.0, 0.0f);
    }

    public static SpotCenterResult of(double x, double y, float confidence) {
        return new SpotCenterResult(true, x, y, confidence);
    }

    public boolean isDetected() {
        return detected;
    }

    public double getX() {
        return x;
    }

    public double getY() {
        return y;
    }

    public float getConfidence() {
        return confidence;
    }

    @Override
    public String toString() {
        if (!detected) {
            return "SpotCenterResult{detected=false}";
        }
        return "SpotCenterResult{detected=true, x=" + x + ", y=" + y + ", confidence=" + confidence + "}";
    }
}
