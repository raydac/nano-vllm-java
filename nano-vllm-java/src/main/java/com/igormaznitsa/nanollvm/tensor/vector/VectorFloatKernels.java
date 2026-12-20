package com.igormaznitsa.nanollvm.tensor.vector;

import static com.igormaznitsa.nanollvm.internal.GgufDequant.BLOCK_Q8_0;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.QK8_0;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.QK_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_Q4_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_Q6_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.blockScaleF16;

import com.igormaznitsa.nanollvm.models.internal.PackedWeight;
import com.igormaznitsa.nanollvm.tensor.FloatKernels;
import com.igormaznitsa.nanollvm.tensor.kernels.PackedLinearKernel;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * SIMD {@link FloatKernels} backend using the JDK incubator Vector API.
 *
 * <h2>Hard part — species, main loop, scalar tail</h2>
 * {@link FloatVector#SPECIES_PREFERRED} picks a lane width for the current CPU (e.g. 8 floats on
 * 256-bit AVX). Each kernel:
 * <ol>
 *   <li>Advances {@code i} by {@code SPECIES.length()} while {@code i < SPECIES.loopBound(n)}</li>
 *   <li>Loads vectors with {@link FloatVector#fromArray} at {@code offset + i}</li>
 *   <li>Finishes {@code i .. n-1} with a scalar loop (the <em>tail</em>)</li>
 * </ol>
 * Without the tail, the last {@code n % laneCount} elements would be skipped. Without correct
 * offsets, Vector loads would read from the wrong place in a {@link com.igormaznitsa.nanollvm.tensor.Tensor}
 * view’s backing array.
 *
 * <p>Requires {@code --add-modules jdk.incubator.vector} (see {@code .mvn/jvm.config} /
 * surefire {@code jvm.module.args}). Constructed via {@link com.igormaznitsa.nanollvm.tensor.FloatKernelsFactory}
 * when the module and this class are loadable.
 *
 * <p>FMA and reduction order can make results differ slightly from {@code ScalarFloatKernels};
 * that is expected.
 *
 * @see com.igormaznitsa.nanollvm.tensor.FloatKernelsFactory
 */
public final class VectorFloatKernels extends FloatKernels {

  private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
  private static final int LANE = SPECIES.length();
  private static final VectorSpecies<Byte> Q8_BYTES = switch (LANE) {
    case 16 -> ByteVector.SPECIES_128;
    case 32 -> ByteVector.SPECIES_256;
    default -> ByteVector.SPECIES_64;
  };
  private static final int UNROLL = 4;
  private static final int GEMV_PANEL = 8;
  private static final int GEMM_TILE_K = 256;
  private static final float GELU_K = 0.044715f;
  private static final float GELU_SQRT_2_OVER_PI = 0.7978846f;

  private static FloatVector geluTanhLanes(final FloatVector x) {
    FloatVector x3 = x.mul(x).mul(x);
    return x.mul(0.5f).mul(
      x.add(x3.mul(GELU_K)).mul(GELU_SQRT_2_OVER_PI).lanewise(VectorOperators.TANH).add(1.0f));
  }

  private static float geluPytorchTanh(final float x) {
    return 0.5f * x * (1.0f + (float) Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
  }

  @Override
  public String name() {
    return "Vector API %s (len=%d)".formatted(SPECIES, LANE);
  }

  @Override
  public float dot(final float[] a, final int aOffset, final float[] b, final int bOffset,
                   final int n) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    int unrollSpan = LANE * UNROLL;
    int unrollBound = upper - (upper % unrollSpan);
    FloatVector acc0 = FloatVector.zero(SPECIES);
    FloatVector acc1 = FloatVector.zero(SPECIES);
    FloatVector acc2 = FloatVector.zero(SPECIES);
    FloatVector acc3 = FloatVector.zero(SPECIES);
    for (; i < unrollBound; i += unrollSpan) {
      acc0 = FloatVector.fromArray(SPECIES, a, aOffset + i)
        .fma(FloatVector.fromArray(SPECIES, b, bOffset + i), acc0);
      acc1 = FloatVector.fromArray(SPECIES, a, aOffset + i + LANE)
        .fma(FloatVector.fromArray(SPECIES, b, bOffset + i + LANE), acc1);
      acc2 = FloatVector.fromArray(SPECIES, a, aOffset + i + LANE * 2)
        .fma(FloatVector.fromArray(SPECIES, b, bOffset + i + LANE * 2), acc2);
      acc3 = FloatVector.fromArray(SPECIES, a, aOffset + i + LANE * 3)
        .fma(FloatVector.fromArray(SPECIES, b, bOffset + i + LANE * 3), acc3);
    }
    for (; i < upper; i += LANE) {
      acc0 = FloatVector.fromArray(SPECIES, a, aOffset + i)
        .fma(FloatVector.fromArray(SPECIES, b, bOffset + i), acc0);
    }
    float sum = acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
    for (; i < n; i++) {
      sum += a[aOffset + i] * b[bOffset + i];
    }
    return sum;
  }

  @Override
  protected PackedLinearKernel packedLinear(final PackedWeight weight, final String name) {
    if ((LANE == 8 || LANE == 16) && weight.size(1) % QK_K == 0) {
      switch (weight.ggmlType()) {
        case TYPE_Q4_K:
          return VectorKQuant.q4Kernel(weight, name);
        case TYPE_Q6_K:
          return VectorKQuant.q6Kernel(weight, name);
      }
    }
    return super.packedLinear(weight, name);
  }

  private static FloatVector q8Weights(final byte[] packed, final int offset, final int lane) {
    return (FloatVector) ByteVector.fromArray(Q8_BYTES, packed, offset + BLOCK_Q8_0 - QK8_0 + lane)
      .convertShape(VectorOperators.B2F, SPECIES, 0);
  }

  @Override
  public void unpackQ8_0(final byte[] packed, final int offset, final int blocks,
                         final float[] dst, final int dstOff) {
    if (Q8_BYTES.length() != LANE) {
      super.unpackQ8_0(packed, offset, blocks, dst, dstOff);
      return;
    }

    int byteOffset = offset;
    int outputOffset = dstOff;
    for (int block = 0; block < blocks; block++) {
      float scale = blockScaleF16(packed, byteOffset);
      for (int lane = 0; lane < QK8_0; lane += LANE) {
        q8Weights(packed, byteOffset, lane).mul(scale).intoArray(dst, outputOffset + lane);
      }
      byteOffset += BLOCK_Q8_0;
      outputOffset += QK8_0;
    }
  }

  @Override
  public float dotQ8_0(final byte[] packed, final int offset, final int blocks,
                       final float[] x, final int xOff) {
    if (Q8_BYTES.length() != LANE) {
      return super.dotQ8_0(packed, offset, blocks, x, xOff);
    }

    FloatVector total = FloatVector.zero(SPECIES);
    int byteOffset = offset;
    int inputOffset = xOff;
    for (int block = 0; block < blocks; block++) {
      FloatVector subtotal = FloatVector.zero(SPECIES);
      for (int lane = 0; lane < QK8_0; lane += LANE) {
        subtotal = q8Weights(packed, byteOffset, lane)
          .fma(FloatVector.fromArray(SPECIES, x, inputOffset + lane), subtotal);
      }
      total = total.add(subtotal.mul(blockScaleF16(packed, byteOffset)));
      byteOffset += BLOCK_Q8_0;
      inputOffset += QK8_0;
    }
    return total.reduceLanes(VectorOperators.ADD);
  }

  @Override
  public float sumSquares(final float[] a, final int offset, final int n) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    int unrollSpan = LANE * UNROLL;
    int unrollBound = upper - (upper % unrollSpan);
    FloatVector acc0 = FloatVector.zero(SPECIES);
    FloatVector acc1 = FloatVector.zero(SPECIES);
    FloatVector acc2 = FloatVector.zero(SPECIES);
    FloatVector acc3 = FloatVector.zero(SPECIES);
    for (; i < unrollBound; i += unrollSpan) {
      FloatVector v0 = FloatVector.fromArray(SPECIES, a, offset + i);
      FloatVector v1 = FloatVector.fromArray(SPECIES, a, offset + i + LANE);
      FloatVector v2 = FloatVector.fromArray(SPECIES, a, offset + i + LANE * 2);
      FloatVector v3 = FloatVector.fromArray(SPECIES, a, offset + i + LANE * 3);
      acc0 = v0.fma(v0, acc0);
      acc1 = v1.fma(v1, acc1);
      acc2 = v2.fma(v2, acc2);
      acc3 = v3.fma(v3, acc3);
    }
    for (; i < upper; i += LANE) {
      FloatVector v = FloatVector.fromArray(SPECIES, a, offset + i);
      acc0 = v.fma(v, acc0);
    }
    float sum = acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
    for (; i < n; i++) {
      float v = a[offset + i];
      sum += v * v;
    }
    return sum;
  }

  @Override
  public void scaleAdd(
    final float[] src, final int srcOff, final float[] weight, final int wOff, final float scale,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    FloatVector vScale = FloatVector.broadcast(SPECIES, scale);
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector vs = FloatVector.fromArray(SPECIES, src, srcOff + i);
      FloatVector vw = FloatVector.fromArray(SPECIES, weight, wOff + i);
      vs.mul(vScale).mul(vw).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = src[srcOff + i] * scale * weight[wOff + i];
    }
  }

  @Override
  public void scaleAddOnePlus(
    final float[] src, final int srcOff, final float[] weight, final int wOff, final float scale,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    FloatVector vScale = FloatVector.broadcast(SPECIES, scale);
    FloatVector one = FloatVector.broadcast(SPECIES, 1.0f);
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector vs = FloatVector.fromArray(SPECIES, src, srcOff + i);
      FloatVector vw = FloatVector.fromArray(SPECIES, weight, wOff + i);
      vs.mul(vScale).mul(vw.add(one)).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = src[srcOff + i] * scale * (1.0f + weight[wOff + i]);
    }
  }

  @Override
  public void gemv(
    final float[] x, final int xOff,
    final float[] w, final int wOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int in, final int out0, final int out1
  ) {
    int o = out0;
    for (; o + GEMV_PANEL <= out1; o += GEMV_PANEL) {
      this.gemvPanel8(x, xOff, w, wOff, bias, y, yOff, in, o);
    }
    for (; o < out1; o++) {
      float sum = bias != null ? bias[o] : 0f;
      y[yOff + o] = sum + this.dot(x, xOff, w, wOff + o * in, in);
    }
  }

  @Override
  public void gemvRows(
    final float[] x, final int xOff,
    final float[] w, final int wOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int rows, final int in, final int rowStride,
    final int out0, final int out1
  ) {
    if (rows <= 1) {
      if (rows == 1) {
        this.gemv(x, xOff, w, wOff, bias, y, yOff, in, out0, out1);
      }
      return;
    }
    int o = out0;
    for (; o + 4 <= out1; o += 4) {
      if (in > GEMM_TILE_K && rows >= 4) {
        this.gemmPanel4Tiled(x, xOff, w, wOff, bias, y, yOff, rows, in, rowStride, o);
      } else {
        this.gemmPanel4(x, xOff, w, wOff, bias, y, yOff, rows, in, rowStride, o);
      }
    }
    if (o < out1) {
      int rowX = xOff;
      int rowY = yOff;
      for (int r = 0; r < rows; r++) {
        this.gemv(x, rowX, w, wOff, bias, y, rowY, in, o, out1);
        rowX += in;
        rowY += rowStride;
      }
    }
  }

  private void gemmPanel4(
    final float[] x, final int xOff,
    final float[] w, final int wOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int rows, final int in, final int rowStride, final int out0
  ) {
    int w0 = wOff + out0 * in;
    int w1 = w0 + in;
    int w2 = w1 + in;
    int w3 = w2 + in;
    float b0 = bias != null ? bias[out0] : 0f;
    float b1 = bias != null ? bias[out0 + 1] : 0f;
    float b2 = bias != null ? bias[out0 + 2] : 0f;
    float b3 = bias != null ? bias[out0 + 3] : 0f;
    int upper = SPECIES.loopBound(in);
    int r = 0;
    for (; r + 2 <= rows; r += 2) {
      int x0 = xOff + r * in;
      int x1 = x0 + in;
      FloatVector c00 = FloatVector.zero(SPECIES);
      FloatVector c01 = FloatVector.zero(SPECIES);
      FloatVector c02 = FloatVector.zero(SPECIES);
      FloatVector c03 = FloatVector.zero(SPECIES);
      FloatVector c10 = FloatVector.zero(SPECIES);
      FloatVector c11 = FloatVector.zero(SPECIES);
      FloatVector c12 = FloatVector.zero(SPECIES);
      FloatVector c13 = FloatVector.zero(SPECIES);
      int i = 0;
      for (; i < upper; i += LANE) {
        FloatVector vx0 = FloatVector.fromArray(SPECIES, x, x0 + i);
        FloatVector vx1 = FloatVector.fromArray(SPECIES, x, x1 + i);
        FloatVector vw0 = FloatVector.fromArray(SPECIES, w, w0 + i);
        FloatVector vw1 = FloatVector.fromArray(SPECIES, w, w1 + i);
        FloatVector vw2 = FloatVector.fromArray(SPECIES, w, w2 + i);
        FloatVector vw3 = FloatVector.fromArray(SPECIES, w, w3 + i);
        c00 = vx0.fma(vw0, c00);
        c10 = vx1.fma(vw0, c10);
        c01 = vx0.fma(vw1, c01);
        c11 = vx1.fma(vw1, c11);
        c02 = vx0.fma(vw2, c02);
        c12 = vx1.fma(vw2, c12);
        c03 = vx0.fma(vw3, c03);
        c13 = vx1.fma(vw3, c13);
      }
      float s00 = b0 + c00.reduceLanes(VectorOperators.ADD);
      float s01 = b1 + c01.reduceLanes(VectorOperators.ADD);
      float s02 = b2 + c02.reduceLanes(VectorOperators.ADD);
      float s03 = b3 + c03.reduceLanes(VectorOperators.ADD);
      float s10 = b0 + c10.reduceLanes(VectorOperators.ADD);
      float s11 = b1 + c11.reduceLanes(VectorOperators.ADD);
      float s12 = b2 + c12.reduceLanes(VectorOperators.ADD);
      float s13 = b3 + c13.reduceLanes(VectorOperators.ADD);
      for (; i < in; i++) {
        float xv0 = x[x0 + i];
        float xv1 = x[x1 + i];
        float wv0 = w[w0 + i];
        float wv1 = w[w1 + i];
        float wv2 = w[w2 + i];
        float wv3 = w[w3 + i];
        s00 += xv0 * wv0;
        s10 += xv1 * wv0;
        s01 += xv0 * wv1;
        s11 += xv1 * wv1;
        s02 += xv0 * wv2;
        s12 += xv1 * wv2;
        s03 += xv0 * wv3;
        s13 += xv1 * wv3;
      }
      int y0 = yOff + r * rowStride + out0;
      int y1 = y0 + rowStride;
      y[y0] = s00;
      y[y0 + 1] = s01;
      y[y0 + 2] = s02;
      y[y0 + 3] = s03;
      y[y1] = s10;
      y[y1 + 1] = s11;
      y[y1 + 2] = s12;
      y[y1 + 3] = s13;
    }
    if (r < rows) {
      this.gemvPanel4Single(x, xOff + r * in, w, w0, w1, w2, w3, b0, b1, b2, b3,
        y, yOff + r * rowStride + out0, in);
    }
  }

  private void gemmPanel4Tiled(
    final float[] x, final int xOff,
    final float[] w, final int wOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int rows, final int in, final int rowStride, final int out0
  ) {
    int w0 = wOff + out0 * in;
    int w1 = w0 + in;
    int w2 = w1 + in;
    int w3 = w2 + in;
    float b0 = bias != null ? bias[out0] : 0f;
    float b1 = bias != null ? bias[out0 + 1] : 0f;
    float b2 = bias != null ? bias[out0 + 2] : 0f;
    float b3 = bias != null ? bias[out0 + 3] : 0f;
    for (int r = 0; r < rows; r++) {
      int yr = yOff + r * rowStride + out0;
      y[yr] = b0;
      y[yr + 1] = b1;
      y[yr + 2] = b2;
      y[yr + 3] = b3;
    }
    for (int k0 = 0; k0 < in; k0 += GEMM_TILE_K) {
      int kEnd = Math.min(in, k0 + GEMM_TILE_K);
      int span = kEnd - k0;
      int kUpper = k0 + SPECIES.loopBound(span);
      int r = 0;
      for (; r + 2 <= rows; r += 2) {
        int x0 = xOff + r * in;
        int x1 = x0 + in;
        FloatVector c00 = FloatVector.zero(SPECIES);
        FloatVector c01 = FloatVector.zero(SPECIES);
        FloatVector c02 = FloatVector.zero(SPECIES);
        FloatVector c03 = FloatVector.zero(SPECIES);
        FloatVector c10 = FloatVector.zero(SPECIES);
        FloatVector c11 = FloatVector.zero(SPECIES);
        FloatVector c12 = FloatVector.zero(SPECIES);
        FloatVector c13 = FloatVector.zero(SPECIES);
        int i = k0;
        for (; i < kUpper; i += LANE) {
          FloatVector vx0 = FloatVector.fromArray(SPECIES, x, x0 + i);
          FloatVector vx1 = FloatVector.fromArray(SPECIES, x, x1 + i);
          FloatVector vw0 = FloatVector.fromArray(SPECIES, w, w0 + i);
          FloatVector vw1 = FloatVector.fromArray(SPECIES, w, w1 + i);
          FloatVector vw2 = FloatVector.fromArray(SPECIES, w, w2 + i);
          FloatVector vw3 = FloatVector.fromArray(SPECIES, w, w3 + i);
          c00 = vx0.fma(vw0, c00);
          c10 = vx1.fma(vw0, c10);
          c01 = vx0.fma(vw1, c01);
          c11 = vx1.fma(vw1, c11);
          c02 = vx0.fma(vw2, c02);
          c12 = vx1.fma(vw2, c12);
          c03 = vx0.fma(vw3, c03);
          c13 = vx1.fma(vw3, c13);
        }
        float s00 = c00.reduceLanes(VectorOperators.ADD);
        float s01 = c01.reduceLanes(VectorOperators.ADD);
        float s02 = c02.reduceLanes(VectorOperators.ADD);
        float s03 = c03.reduceLanes(VectorOperators.ADD);
        float s10 = c10.reduceLanes(VectorOperators.ADD);
        float s11 = c11.reduceLanes(VectorOperators.ADD);
        float s12 = c12.reduceLanes(VectorOperators.ADD);
        float s13 = c13.reduceLanes(VectorOperators.ADD);
        for (; i < kEnd; i++) {
          float xv0 = x[x0 + i];
          float xv1 = x[x1 + i];
          float wv0 = w[w0 + i];
          float wv1 = w[w1 + i];
          float wv2 = w[w2 + i];
          float wv3 = w[w3 + i];
          s00 += xv0 * wv0;
          s10 += xv1 * wv0;
          s01 += xv0 * wv1;
          s11 += xv1 * wv1;
          s02 += xv0 * wv2;
          s12 += xv1 * wv2;
          s03 += xv0 * wv3;
          s13 += xv1 * wv3;
        }
        int y0 = yOff + r * rowStride + out0;
        int y1 = y0 + rowStride;
        y[y0] += s00;
        y[y0 + 1] += s01;
        y[y0 + 2] += s02;
        y[y0 + 3] += s03;
        y[y1] += s10;
        y[y1 + 1] += s11;
        y[y1 + 2] += s12;
        y[y1 + 3] += s13;
      }
      if (r < rows) {
        int xr = xOff + r * in;
        FloatVector c0 = FloatVector.zero(SPECIES);
        FloatVector c1 = FloatVector.zero(SPECIES);
        FloatVector c2 = FloatVector.zero(SPECIES);
        FloatVector c3 = FloatVector.zero(SPECIES);
        int i = k0;
        for (; i < kUpper; i += LANE) {
          FloatVector vx = FloatVector.fromArray(SPECIES, x, xr + i);
          c0 = vx.fma(FloatVector.fromArray(SPECIES, w, w0 + i), c0);
          c1 = vx.fma(FloatVector.fromArray(SPECIES, w, w1 + i), c1);
          c2 = vx.fma(FloatVector.fromArray(SPECIES, w, w2 + i), c2);
          c3 = vx.fma(FloatVector.fromArray(SPECIES, w, w3 + i), c3);
        }
        float s0 = c0.reduceLanes(VectorOperators.ADD);
        float s1 = c1.reduceLanes(VectorOperators.ADD);
        float s2 = c2.reduceLanes(VectorOperators.ADD);
        float s3 = c3.reduceLanes(VectorOperators.ADD);
        for (; i < kEnd; i++) {
          float xv = x[xr + i];
          s0 += xv * w[w0 + i];
          s1 += xv * w[w1 + i];
          s2 += xv * w[w2 + i];
          s3 += xv * w[w3 + i];
        }
        int yr = yOff + r * rowStride + out0;
        y[yr] += s0;
        y[yr + 1] += s1;
        y[yr + 2] += s2;
        y[yr + 3] += s3;
      }
    }
  }

  private void gemvPanel4Single(
    final float[] x, final int xOff,
    final float[] w, final int w0, final int w1, final int w2, final int w3,
    final float b0, final float b1, final float b2, final float b3,
    final float[] y, final int yBase, final int in
  ) {
    FloatVector c0 = FloatVector.zero(SPECIES);
    FloatVector c1 = FloatVector.zero(SPECIES);
    FloatVector c2 = FloatVector.zero(SPECIES);
    FloatVector c3 = FloatVector.zero(SPECIES);
    int i = 0;
    int upper = SPECIES.loopBound(in);
    for (; i < upper; i += LANE) {
      FloatVector vx = FloatVector.fromArray(SPECIES, x, xOff + i);
      c0 = vx.fma(FloatVector.fromArray(SPECIES, w, w0 + i), c0);
      c1 = vx.fma(FloatVector.fromArray(SPECIES, w, w1 + i), c1);
      c2 = vx.fma(FloatVector.fromArray(SPECIES, w, w2 + i), c2);
      c3 = vx.fma(FloatVector.fromArray(SPECIES, w, w3 + i), c3);
    }
    float s0 = b0 + c0.reduceLanes(VectorOperators.ADD);
    float s1 = b1 + c1.reduceLanes(VectorOperators.ADD);
    float s2 = b2 + c2.reduceLanes(VectorOperators.ADD);
    float s3 = b3 + c3.reduceLanes(VectorOperators.ADD);
    for (; i < in; i++) {
      float xv = x[xOff + i];
      s0 += xv * w[w0 + i];
      s1 += xv * w[w1 + i];
      s2 += xv * w[w2 + i];
      s3 += xv * w[w3 + i];
    }
    y[yBase] = s0;
    y[yBase + 1] = s1;
    y[yBase + 2] = s2;
    y[yBase + 3] = s3;
  }

  private void gemvPanel8(
    final float[] x, final int xOff,
    final float[] w, final int wOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int in, final int out0
  ) {
    int w0 = wOff + out0 * in;
    int w1 = w0 + in;
    int w2 = w1 + in;
    int w3 = w2 + in;
    int w4 = w3 + in;
    int w5 = w4 + in;
    int w6 = w5 + in;
    int w7 = w6 + in;
    FloatVector acc0 = FloatVector.zero(SPECIES);
    FloatVector acc1 = FloatVector.zero(SPECIES);
    FloatVector acc2 = FloatVector.zero(SPECIES);
    FloatVector acc3 = FloatVector.zero(SPECIES);
    FloatVector acc4 = FloatVector.zero(SPECIES);
    FloatVector acc5 = FloatVector.zero(SPECIES);
    FloatVector acc6 = FloatVector.zero(SPECIES);
    FloatVector acc7 = FloatVector.zero(SPECIES);
    int i = 0;
    int upper = SPECIES.loopBound(in);
    for (; i < upper; i += LANE) {
      FloatVector vx = FloatVector.fromArray(SPECIES, x, xOff + i);
      acc0 = vx.fma(FloatVector.fromArray(SPECIES, w, w0 + i), acc0);
      acc1 = vx.fma(FloatVector.fromArray(SPECIES, w, w1 + i), acc1);
      acc2 = vx.fma(FloatVector.fromArray(SPECIES, w, w2 + i), acc2);
      acc3 = vx.fma(FloatVector.fromArray(SPECIES, w, w3 + i), acc3);
      acc4 = vx.fma(FloatVector.fromArray(SPECIES, w, w4 + i), acc4);
      acc5 = vx.fma(FloatVector.fromArray(SPECIES, w, w5 + i), acc5);
      acc6 = vx.fma(FloatVector.fromArray(SPECIES, w, w6 + i), acc6);
      acc7 = vx.fma(FloatVector.fromArray(SPECIES, w, w7 + i), acc7);
    }
    float s0 = acc0.reduceLanes(VectorOperators.ADD);
    float s1 = acc1.reduceLanes(VectorOperators.ADD);
    float s2 = acc2.reduceLanes(VectorOperators.ADD);
    float s3 = acc3.reduceLanes(VectorOperators.ADD);
    float s4 = acc4.reduceLanes(VectorOperators.ADD);
    float s5 = acc5.reduceLanes(VectorOperators.ADD);
    float s6 = acc6.reduceLanes(VectorOperators.ADD);
    float s7 = acc7.reduceLanes(VectorOperators.ADD);
    for (; i < in; i++) {
      float xv = x[xOff + i];
      s0 += xv * w[w0 + i];
      s1 += xv * w[w1 + i];
      s2 += xv * w[w2 + i];
      s3 += xv * w[w3 + i];
      s4 += xv * w[w4 + i];
      s5 += xv * w[w5 + i];
      s6 += xv * w[w6 + i];
      s7 += xv * w[w7 + i];
    }
    if (bias != null) {
      s0 += bias[out0];
      s1 += bias[out0 + 1];
      s2 += bias[out0 + 2];
      s3 += bias[out0 + 3];
      s4 += bias[out0 + 4];
      s5 += bias[out0 + 5];
      s6 += bias[out0 + 6];
      s7 += bias[out0 + 7];
    }
    y[yOff + out0] = s0;
    y[yOff + out0 + 1] = s1;
    y[yOff + out0 + 2] = s2;
    y[yOff + out0 + 3] = s3;
    y[yOff + out0 + 4] = s4;
    y[yOff + out0 + 5] = s5;
    y[yOff + out0 + 6] = s6;
    y[yOff + out0 + 7] = s7;
  }

  @Override
  public void add(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector.fromArray(SPECIES, a, aOff + i)
        .add(FloatVector.fromArray(SPECIES, b, bOff + i))
        .intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = a[aOff + i] + b[bOff + i];
    }
  }

  @Override
  public void mul(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector.fromArray(SPECIES, a, aOff + i)
        .mul(FloatVector.fromArray(SPECIES, b, bOff + i))
        .intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = a[aOff + i] * b[bOff + i];
    }
  }

  @Override
  public void scale(
    final float[] src, final int srcOff, final float factor,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    FloatVector vFactor = FloatVector.broadcast(SPECIES, factor);
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector.fromArray(SPECIES, src, srcOff + i).mul(vFactor).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = src[srcOff + i] * factor;
    }
  }

  @Override
  public void axpy(
    final float[] dst, final int dstOff, final float alpha,
    final float[] src, final int srcOff, final int n
  ) {
    int i = 0;
    FloatVector vAlpha = FloatVector.broadcast(SPECIES, alpha);
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector vd = FloatVector.fromArray(SPECIES, dst, dstOff + i);
      FloatVector vs = FloatVector.fromArray(SPECIES, src, srcOff + i);
      vs.fma(vAlpha, vd).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] += alpha * src[srcOff + i];
    }
  }

  @Override
  public float addSumSquares(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    int unrollSpan = LANE * UNROLL;
    int unrollBound = upper - (upper % unrollSpan);
    FloatVector acc0 = FloatVector.zero(SPECIES);
    FloatVector acc1 = FloatVector.zero(SPECIES);
    FloatVector acc2 = FloatVector.zero(SPECIES);
    FloatVector acc3 = FloatVector.zero(SPECIES);
    for (; i < unrollBound; i += unrollSpan) {
      FloatVector v0 = FloatVector.fromArray(SPECIES, a, aOff + i)
        .add(FloatVector.fromArray(SPECIES, b, bOff + i));
      FloatVector v1 = FloatVector.fromArray(SPECIES, a, aOff + i + LANE)
        .add(FloatVector.fromArray(SPECIES, b, bOff + i + LANE));
      FloatVector v2 = FloatVector.fromArray(SPECIES, a, aOff + i + LANE * 2)
        .add(FloatVector.fromArray(SPECIES, b, bOff + i + LANE * 2));
      FloatVector v3 = FloatVector.fromArray(SPECIES, a, aOff + i + LANE * 3)
        .add(FloatVector.fromArray(SPECIES, b, bOff + i + LANE * 3));
      v0.intoArray(dst, dstOff + i);
      v1.intoArray(dst, dstOff + i + LANE);
      v2.intoArray(dst, dstOff + i + LANE * 2);
      v3.intoArray(dst, dstOff + i + LANE * 3);
      acc0 = v0.fma(v0, acc0);
      acc1 = v1.fma(v1, acc1);
      acc2 = v2.fma(v2, acc2);
      acc3 = v3.fma(v3, acc3);
    }
    for (; i < upper; i += LANE) {
      FloatVector v = FloatVector.fromArray(SPECIES, a, aOff + i)
        .add(FloatVector.fromArray(SPECIES, b, bOff + i));
      v.intoArray(dst, dstOff + i);
      acc0 = v.fma(v, acc0);
    }
    float sum = acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
    for (; i < n; i++) {
      float v = a[aOff + i] + b[bOff + i];
      dst[dstOff + i] = v;
      sum += v * v;
    }
    return sum;
  }

  @Override
  public void siluMul(
    final float[] gate, final int gateOff, final float[] up, final int upOff,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    FloatVector one = FloatVector.broadcast(SPECIES, 1.0f);
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector g = FloatVector.fromArray(SPECIES, gate, gateOff + i);
      FloatVector u = FloatVector.fromArray(SPECIES, up, upOff + i);
      g.div(g.neg().lanewise(VectorOperators.EXP).add(one)).mul(u).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      float g = gate[gateOff + i];
      dst[dstOff + i] = (g / (1.0f + (float) Math.exp(-g))) * up[upOff + i];
    }
  }

  @Override
  public void geluTanh(
    final float[] src, final int srcOff, final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      geluTanhLanes(FloatVector.fromArray(SPECIES, src, srcOff + i)).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = geluPytorchTanh(src[srcOff + i]);
    }
  }

  @Override
  public void geluTanhMul(
    final float[] gate, final int gateOff, final float[] up, final int upOff,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      geluTanhLanes(FloatVector.fromArray(SPECIES, gate, gateOff + i))
        .mul(FloatVector.fromArray(SPECIES, up, upOff + i))
        .intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = geluPytorchTanh(gate[gateOff + i]) * up[upOff + i];
    }
  }

  @Override
  public void tanhSoftcap(
    final float[] src, final int srcOff, final float cap,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    FloatVector vCap = FloatVector.broadcast(SPECIES, cap);
    FloatVector vInvCap = FloatVector.broadcast(SPECIES, 1.0f / cap);
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector.fromArray(SPECIES, src, srcOff + i)
        .mul(vInvCap)
        .lanewise(VectorOperators.TANH)
        .mul(vCap)
        .intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = (float) Math.tanh(src[srcOff + i] / cap) * cap;
    }
  }

  @Override
  public void sigmoidMul(
    final float[] values, final int valOff, final float[] gate, final int gateOff,
    final float[] dst, final int dstOff, final int n
  ) {
    int i = 0;
    FloatVector one = FloatVector.broadcast(SPECIES, 1.0f);
    int upper = SPECIES.loopBound(n);
    for (; i < upper; i += LANE) {
      FloatVector v = FloatVector.fromArray(SPECIES, values, valOff + i);
      FloatVector g = FloatVector.fromArray(SPECIES, gate, gateOff + i);
      v.div(g.neg().lanewise(VectorOperators.EXP).add(one)).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = values[valOff + i] / (1.0f + (float) Math.exp(-gate[gateOff + i]));
    }
  }

  @Override
  public void layerNormRow(
    final float[] src, final int srcOff,
    final float[] weight, final int wOff,
    final float[] bias, final int bOff,
    final float eps,
    final float[] dst, final int dstOff,
    final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    FloatVector sumV = FloatVector.zero(SPECIES);
    for (; i < upper; i += LANE) {
      sumV = sumV.add(FloatVector.fromArray(SPECIES, src, srcOff + i));
    }
    float sum = sumV.reduceLanes(VectorOperators.ADD);
    for (; i < n; i++) {
      sum += src[srcOff + i];
    }
    float mean = sum / n;
    FloatVector meanV = FloatVector.broadcast(SPECIES, mean);
    FloatVector varV = FloatVector.zero(SPECIES);
    i = 0;
    for (; i < upper; i += LANE) {
      FloatVector d = FloatVector.fromArray(SPECIES, src, srcOff + i).sub(meanV);
      varV = d.fma(d, varV);
    }
    float var = varV.reduceLanes(VectorOperators.ADD);
    for (; i < n; i++) {
      float d = src[srcOff + i] - mean;
      var += d * d;
    }
    float inv = (float) (1.0 / Math.sqrt(var / n + eps));
    FloatVector invV = FloatVector.broadcast(SPECIES, inv);
    i = 0;
    for (; i < upper; i += LANE) {
      FloatVector norm = FloatVector.fromArray(SPECIES, src, srcOff + i).sub(meanV).mul(invV);
      FloatVector wv = FloatVector.fromArray(SPECIES, weight, wOff + i);
      FloatVector bv = FloatVector.fromArray(SPECIES, bias, bOff + i);
      norm.fma(wv, bv).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] = (src[srcOff + i] - mean) * inv * weight[wOff + i] + bias[bOff + i];
    }
  }

  @Override
  public void softmaxRow(
    final float[] src, final int srcOff,
    final float[] dst, final int dstOff,
    final int n
  ) {
    int upper = SPECIES.loopBound(n);
    FloatVector maxV = FloatVector.broadcast(SPECIES, Float.NEGATIVE_INFINITY);
    int i = 0;
    for (; i < upper; i += LANE) {
      maxV = maxV.max(FloatVector.fromArray(SPECIES, src, srcOff + i));
    }
    float max = maxV.reduceLanes(VectorOperators.MAX);
    for (; i < n; i++) {
      float v = src[srcOff + i];
      if (v > max) {
        max = v;
      }
    }
    if (max == Float.NEGATIVE_INFINITY) {
      java.util.Arrays.fill(dst, dstOff, dstOff + n, 0f);
      return;
    }
    FloatVector maxB = FloatVector.broadcast(SPECIES, max);
    FloatVector sumV = FloatVector.zero(SPECIES);
    i = 0;
    for (; i < upper; i += LANE) {
      FloatVector e = FloatVector.fromArray(SPECIES, src, srcOff + i)
        .sub(maxB)
        .lanewise(VectorOperators.EXP);
      e.intoArray(dst, dstOff + i);
      sumV = sumV.add(e);
    }
    float sum = sumV.reduceLanes(VectorOperators.ADD);
    for (; i < n; i++) {
      float e = (float) Math.exp(src[srcOff + i] - max);
      dst[dstOff + i] = e;
      sum += e;
    }
    float inv = sum == 0f ? 0f : 1.0f / sum;
    FloatVector invB = FloatVector.broadcast(SPECIES, inv);
    i = 0;
    for (; i < upper; i += LANE) {
      FloatVector.fromArray(SPECIES, dst, dstOff + i).mul(invB).intoArray(dst, dstOff + i);
    }
    for (; i < n; i++) {
      dst[dstOff + i] *= inv;
    }
  }

  @Override
  public void ropePair(
    final float[] in, final int inOff,
    final float[] cosSin, final int cBase,
    final float[] out, final int outOff,
    final int pairs
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(pairs);
    for (; i < upper; i += LANE) {
      FloatVector x1 = FloatVector.fromArray(SPECIES, in, inOff + i);
      FloatVector x2 = FloatVector.fromArray(SPECIES, in, inOff + pairs + i);
      FloatVector cos = FloatVector.fromArray(SPECIES, cosSin, cBase + i);
      FloatVector sin = FloatVector.fromArray(SPECIES, cosSin, cBase + pairs + i);
      x1.mul(cos).sub(x2.mul(sin)).intoArray(out, outOff + i);
      x2.fma(cos, x1.mul(sin)).intoArray(out, outOff + pairs + i);
    }
    for (; i < pairs; i++) {
      float x1 = in[inOff + i];
      float x2 = in[inOff + pairs + i];
      float cos = cosSin[cBase + i];
      float sin = cosSin[cBase + pairs + i];
      out[outOff + i] = x1 * cos - x2 * sin;
      out[outOff + pairs + i] = x2 * cos + x1 * sin;
    }
  }

  @Override
  public void scaleAndAxpy(
    final float[] state, final int stateOff,
    final float decayScale, final float keyVal,
    final float[] predicted, final int predOff,
    final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    FloatVector vDecay = FloatVector.broadcast(SPECIES, decayScale);
    FloatVector vKey = FloatVector.broadcast(SPECIES, keyVal);
    for (; i < upper; i += LANE) {
      FloatVector s = FloatVector.fromArray(SPECIES, state, stateOff + i).mul(vDecay);
      s.intoArray(state, stateOff + i);
      FloatVector p = FloatVector.fromArray(SPECIES, predicted, predOff + i);
      s.fma(vKey, p).intoArray(predicted, predOff + i);
    }
    for (; i < n; i++) {
      float decayed = state[stateOff + i] * decayScale;
      state[stateOff + i] = decayed;
      predicted[predOff + i] += decayed * keyVal;
    }
  }

  @Override
  public void rank1UpdateAndReadout(
    final float[] state, final int stateOff,
    final float keyVal, final float[] delta, final int deltaOff,
    final float queryVal, final float[] out, final int outOff,
    final int n
  ) {
    int i = 0;
    int upper = SPECIES.loopBound(n);
    FloatVector vKey = FloatVector.broadcast(SPECIES, keyVal);
    FloatVector vQuery = FloatVector.broadcast(SPECIES, queryVal);
    for (; i < upper; i += LANE) {
      FloatVector s = FloatVector.fromArray(SPECIES, state, stateOff + i);
      FloatVector d = FloatVector.fromArray(SPECIES, delta, deltaOff + i);
      FloatVector updated = d.fma(vKey, s);
      updated.intoArray(state, stateOff + i);
      FloatVector o = FloatVector.fromArray(SPECIES, out, outOff + i);
      updated.fma(vQuery, o).intoArray(out, outOff + i);
    }
    for (; i < n; i++) {
      float updated = state[stateOff + i] + keyVal * delta[deltaOff + i];
      state[stateOff + i] = updated;
      out[outOff + i] += updated * queryVal;
    }
  }
}
