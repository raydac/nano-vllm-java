package com.igormaznitsa.nanollvm.tensor.kernels;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.tensor.LinearKernel;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime;

/**
 * Packed BitNet b1.58 ternary GEMV: reads one uint8 byte per 4 output rows and applies
 * {@code scale} once per output dot product instead of expanding to float32.
 */
public final class PackedTernaryLinearKernel implements LinearKernel {

  private static final float[] TRIT = {-1f, 0f, 1f, 2f};
  private static final int MIN_PARALLEL_PACKED_ROWS = 32;

  private final byte[] packed;
  private final int packedRows;
  private final int inFeatures;
  private final int outFeatures;
  private final float scale;
  private final String name;

  private PackedTernaryLinearKernel(
    final byte[] packed,
    final int packedRows,
    final int inFeatures,
    final float scale,
    final String name
  ) {
    this.packed = requireNonNull(packed, "packed");
    this.packedRows = packedRows;
    this.inFeatures = inFeatures;
    this.outFeatures = Math.multiplyExact(packedRows, 4);
    this.scale = scale;
    this.name = requireNonNull(name, "name");
  }

  public static PackedTernaryLinearKernel of(
    final byte[] packed,
    final int packedRows,
    final int inFeatures,
    final float scale,
    final String name
  ) {
    if (packedRows <= 0 || inFeatures <= 0) {
      throw new IllegalArgumentException("packed ternary shape must be positive");
    }
    if (packed.length != Math.multiplyExact(packedRows, inFeatures)) {
      throw new IllegalArgumentException("packed ternary length mismatch");
    }
    return new PackedTernaryLinearKernel(packed, packedRows, inFeatures, scale, name);
  }

  @Override
  public int inFeatures() {
    return this.inFeatures;
  }

  @Override
  public int outFeatures() {
    return this.outFeatures;
  }

  @Override
  public String name() {
    return this.name;
  }

  @Override
  public void apply(
    final float[] x, final int xOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int rows,
    final MatmulRuntime matmul
  ) {
    if (this.packedRows < MIN_PARALLEL_PACKED_ROWS || matmul.cpuThreads() <= 1) {
      this.applyRange(x, xOff, bias, y, yOff, rows, 0, this.packedRows);
      return;
    }
    matmul.parallelRanges(
      this.packedRows,
      (start, end) -> this.applyRange(x, xOff, bias, y, yOff, rows, start, end));
  }

  private void applyRange(
    final float[] x, final int xOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int rows,
    final int storedStart,
    final int storedEnd
  ) {
    byte[] bytes = this.packed;
    int cols = this.inFeatures;
    int stride = this.packedRows;
    int out = this.outFeatures;
    float s = this.scale;
    float[] trit = TRIT;
    for (int stored = storedStart; stored < storedEnd; stored++) {
      int rowBase = stored * cols;
      int o0 = stored;
      int o1 = o0 + stride;
      int o2 = o1 + stride;
      int o3 = o2 + stride;
      float b0 = bias != null ? bias[o0] : 0f;
      float b1 = bias != null ? bias[o1] : 0f;
      float b2 = bias != null ? bias[o2] : 0f;
      float b3 = bias != null ? bias[o3] : 0f;
      for (int r = 0; r < rows; r++) {
        int xRow = xOff + r * cols;
        float a0 = 0f;
        float a1 = 0f;
        float a2 = 0f;
        float a3 = 0f;
        for (int c = 0; c < cols; c++) {
          float xv = x[xRow + c];
          int bits = bytes[rowBase + c] & 0xFF;
          a0 += trit[bits & 3] * xv;
          a1 += trit[(bits >>> 2) & 3] * xv;
          a2 += trit[(bits >>> 4) & 3] * xv;
          a3 += trit[bits >>> 6] * xv;
        }
        int yRow = yOff + r * out;
        y[yRow + o0] = b0 + a0 * s;
        y[yRow + o1] = b1 + a1 * s;
        y[yRow + o2] = b2 + a2 * s;
        y[yRow + o3] = b3 + a3 * s;
      }
    }
  }
}
