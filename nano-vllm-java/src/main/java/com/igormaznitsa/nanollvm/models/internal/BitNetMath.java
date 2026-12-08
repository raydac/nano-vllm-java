package com.igormaznitsa.nanollvm.models.internal;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.tensor.Tensor;

/**
 * BitNet W1.58A8 activation quant and the squared-ReLU gate used by the chat MLP.
 */
public final class BitNetMath {

  private BitNetMath() {
  }

  /**
   * Per-row absmax fake-quant onto the int8 grid, then back to float.
   *
   * @param hidden rows along every axis but the last
   * @return same shape, quantized
   */
  public static Tensor quantize(final Tensor hidden) {
    requireNonNull(hidden, "hidden");
    int last = hidden.size(hidden.ndim() - 1);
    if (last <= 0 || hidden.numel() % last != 0) {
      throw new IllegalArgumentException("activation rank is empty");
    }
    int rows = hidden.numel() / last;
    float[] in = hidden.data();
    int off = hidden.offset();
    Tensor result = Tensor.uninitialized(hidden.shape());
    float[] out = result.data();
    for (int row = 0; row < rows; row++) {
      int base = off + row * last;
      float peak = 0f;
      for (int i = 0; i < last; i++) {
        float abs = Math.abs(in[base + i]);
        if (abs > peak) {
          peak = abs;
        }
      }
      float denom = Math.max(peak, 1e-5f);
      float scale = 127f / denom;
      float invScale = denom / 127f;
      int dest = row * last;
      for (int i = 0; i < last; i++) {
        float rounded = Math.round(in[base + i] * scale);
        out[dest + i] = Math.clamp(rounded, -128f, 127f) * invScale;
      }
    }
    return result;
  }

  /**
   * {@code relu(gate)² * up} with gate and up packed on the last axis.
   *
   * @param fused last dimension even; layout {@code […, gate | up]}
   * @return last dimension halved
   */
  public static Tensor reluSquaredAndMul(final Tensor fused) {
    requireNonNull(fused, "fused");
    int last = fused.size(fused.ndim() - 1);
    if ((last & 1) != 0) {
      throw new IllegalArgumentException("fused gate/up width must be even");
    }
    int half = last / 2;
    int rows = fused.numel() / last;
    float[] in = fused.data();
    int off = fused.offset();
    int[] shape = fused.shape();
    shape[shape.length - 1] = half;
    Tensor result = Tensor.uninitialized(shape);
    float[] out = result.data();
    for (int row = 0; row < rows; row++) {
      int base = off + row * last;
      int dest = row * half;
      for (int i = 0; i < half; i++) {
        float gate = in[base + i];
        float squared = gate > 0f ? gate * gate : 0f;
        out[dest + i] = squared * in[base + half + i];
      }
    }
    return result;
  }

  public static Tensor reluSquaredAndMul(final Tensor gate, final Tensor up) {
    requireNonNull(gate, "gate");
    requireNonNull(up, "up");
    if (gate.numel() != up.numel()) {
      throw new IllegalArgumentException("gate and up numel mismatch");
    }
    Tensor result = Tensor.uninitialized(gate.shape());
    float[] g = gate.data();
    float[] u = up.data();
    float[] out = result.data();
    int gOff = gate.offset();
    int uOff = up.offset();
    int n = gate.numel();
    for (int i = 0; i < n; i++) {
      float gv = g[gOff + i];
      out[i] = gv > 0f ? gv * gv * u[uOff + i] : 0f;
    }
    return result;
  }

  /**
   * Unpacks a transformers BitNet uint8 row-pack into {@code scale * {-1, 0, +1}}.
   * Four output rows share each stored byte, low bits first.
   *
   * @param packed     length {@code packedRows * columns}
   * @param packedRows stored rows ({@code out / 4})
   * @param columns    input features
   * @param scale      per-tensor {@code weight_scale}
   * @return matrix {@code [packedRows * 4, columns]}
   */
  public static Tensor unpackWeight(
    final byte[] packed,
    final int packedRows,
    final int columns,
    final float scale
  ) {
    requireNonNull(packed, "packed");
    if (packedRows <= 0 || columns <= 0) {
      throw new IllegalArgumentException("packed BitNet weight shape must be positive");
    }
    if (packed.length != Math.multiplyExact(packedRows, columns)) {
      throw new IllegalArgumentException(
        "packed length " + packed.length + " != " + packedRows + " * " + columns);
    }
    int rows = Math.multiplyExact(packedRows, 4);
    float[] out = new float[Math.multiplyExact(rows, columns)];
    for (int stored = 0; stored < packedRows; stored++) {
      int rowBase = stored * columns;
      for (int column = 0; column < columns; column++) {
        int bits = packed[rowBase + column] & 0xFF;
        for (int slot = 0; slot < 4; slot++) {
          int trit = ((bits >> (2 * slot)) & 3) - 1;
          out[(slot * packedRows + stored) * columns + column] = trit * scale;
        }
      }
    }
    return Tensor.of(out, rows, columns);
  }
}
