package com.igormaznitsa.nanollvm.tensor;

/**
 * Stateless float primitives over {@link FloatKernels} for layer code and {@link Ops}.
 *
 * <p>Dense parallel matmul lives on a per-{@code LLM} {@link MatmulRuntime} (shared or custom
 * {@link java.util.concurrent.ExecutorService}). Call sites that need matmul use
 * {@link com.igormaznitsa.nanollvm.internal.Context#matmul()} or an explicit runtime.
 *
 * @see MatmulRuntime
 * @see FloatKernels
 * @see Ops
 */
public final class VectorMath {

  private static final FloatKernels KERNELS = FloatKernels.get();

  private VectorMath() {
  }

  public static float dot(final float[] a, final int aOffset, final float[] b, final int bOffset,
                          final int n) {
    return KERNELS.dot(a, aOffset, b, bOffset, n);
  }

  public static float sumSquares(final float[] a, final int offset, final int n) {
    return KERNELS.sumSquares(a, offset, n);
  }

  public static void scaleAdd(
    final float[] src, final int srcOff, final float[] weight, final int wOff, final float scale,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.scaleAdd(src, srcOff, weight, wOff, scale, dst, dstOff, n);
  }

  public static void scaleAddOnePlus(
    final float[] src, final int srcOff, final float[] weight, final int wOff, final float scale,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.scaleAddOnePlus(src, srcOff, weight, wOff, scale, dst, dstOff, n);
  }

  public static void add(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.add(a, aOff, b, bOff, dst, dstOff, n);
  }

  public static void mul(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.mul(a, aOff, b, bOff, dst, dstOff, n);
  }

  public static void scale(
    final float[] src, final int srcOff, final float factor,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.scale(src, srcOff, factor, dst, dstOff, n);
  }

  public static void axpy(
    final float[] dst, final int dstOff, final float alpha,
    final float[] src, final int srcOff, final int n
  ) {
    KERNELS.axpy(dst, dstOff, alpha, src, srcOff, n);
  }

  public static float addSumSquares(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  ) {
    return KERNELS.addSumSquares(a, aOff, b, bOff, dst, dstOff, n);
  }

  public static void siluMul(
    final float[] gate, final int gateOff, final float[] up, final int upOff,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.siluMul(gate, gateOff, up, upOff, dst, dstOff, n);
  }

  public static void geluTanh(
    final float[] src, final int srcOff, final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.geluTanh(src, srcOff, dst, dstOff, n);
  }

  public static void geluTanhMul(
    final float[] gate, final int gateOff, final float[] up, final int upOff,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.geluTanhMul(gate, gateOff, up, upOff, dst, dstOff, n);
  }

  public static void tanhSoftcap(
    final float[] src, final int srcOff, final float cap,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.tanhSoftcap(src, srcOff, cap, dst, dstOff, n);
  }

  public static void sigmoidMul(
    final float[] values, final int valOff, final float[] gate, final int gateOff,
    final float[] dst, final int dstOff, final int n
  ) {
    KERNELS.sigmoidMul(values, valOff, gate, gateOff, dst, dstOff, n);
  }

  public static void layerNormRow(
    final float[] src, final int srcOff,
    final float[] weight, final int wOff,
    final float[] bias, final int bOff,
    final float eps,
    final float[] dst, final int dstOff,
    final int n
  ) {
    KERNELS.layerNormRow(src, srcOff, weight, wOff, bias, bOff, eps, dst, dstOff, n);
  }

  public static void softmaxRow(
    final float[] src, final int srcOff,
    final float[] dst, final int dstOff,
    final int n
  ) {
    KERNELS.softmaxRow(src, srcOff, dst, dstOff, n);
  }

  public static void ropePair(
    final float[] in, final int inOff,
    final float[] cosSin, final int cBase,
    final float[] out, final int outOff,
    final int pairs
  ) {
    KERNELS.ropePair(in, inOff, cosSin, cBase, out, outOff, pairs);
  }

  public static void scaleAndAxpy(
    final float[] state, final int stateOff,
    final float decayScale, final float keyVal,
    final float[] predicted, final int predOff,
    final int n
  ) {
    KERNELS.scaleAndAxpy(state, stateOff, decayScale, keyVal, predicted, predOff, n);
  }

  public static void rank1UpdateAndReadout(
    final float[] state, final int stateOff,
    final float keyVal, final float[] delta, final int deltaOff,
    final float queryVal, final float[] out, final int outOff,
    final int n
  ) {
    KERNELS.rank1UpdateAndReadout(
      state, stateOff, keyVal, delta, deltaOff, queryVal, out, outOff, n);
  }

  public static boolean rmsNormRows(
    final float[] src, final int srcOff,
    final float[] weight, final int weightOff,
    final float eps, final boolean onePlusWeight,
    final float[] dst, final int dstOff,
    final int rows, final int last
  ) {
    return KERNELS.rmsNormRows(
      src, srcOff, weight, weightOff, eps, onePlusWeight, dst, dstOff, rows, last);
  }

  public static boolean addRmsNormRows(
    final float[] left, final int leftOff,
    final float[] right, final int rightOff,
    final float[] weight, final int weightOff,
    final float eps, final boolean onePlusWeight,
    final float[] summed, final int summedOff,
    final float[] normed, final int normedOff,
    final int rows, final int last
  ) {
    return KERNELS.addRmsNormRows(
      left, leftOff, right, rightOff, weight, weightOff, eps, onePlusWeight,
      summed, summedOff, normed, normedOff, rows, last);
  }

  public static boolean attend(
    final float[] query, final int queryOffset,
    final float[] key, final int keyOffset,
    final float[] value, final int valueOffset,
    final float[] result, final int resultOffset,
    final int queryStart, final int queryLength, final int keyIndexBase, final int keyLength,
    final int numHeads, final int numKvHeads, final int headDim,
    final float scale, final int slidingWindow,
    final boolean causal, final int[] keySlots
  ) {
    return KERNELS.attend(
      query, queryOffset, key, keyOffset, value, valueOffset, result, resultOffset,
      queryStart, queryLength, keyIndexBase, keyLength,
      numHeads, numKvHeads, headDim, scale, slidingWindow, causal, keySlots
    );
  }

  public static String backendInfo() {
    return KERNELS.name();
  }
}
