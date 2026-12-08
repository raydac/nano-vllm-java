package com.igormaznitsa.nanollvm.layers;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.engine.ConvStateArena;
import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.models.internal.PackedWeight;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import com.igormaznitsa.nanollvm.tensor.VectorMath;

/**
 * Gated short convolution: {@code in_proj → B,C,x → conv1d(B*x) → C*y → out_proj}.
 * LFM2 hybrid layers use this instead of attention on conv blocks.
 *
 * <p>{@code in_proj} emits {@code 3 * hidden} channels (gate B, gate C, value x). The depthwise
 * conv is causal with kernel width {@code >= 2}. Prefill writes the last {@code kernelSize - 1}
 * tokens into {@link ConvStateArena}; decode consumes that state one token at a time. When no
 * arena is bound, the conv still runs but state is not kept (stateless prefill).
 *
 * <p><strong>Thread safety:</strong> not concurrent-safe; used on the generate thread only.
 */
public final class ShortConv {

  private final Linear.Row inProj;
  private final Linear.Row outProj;
  private final float[] kernelT;
  private final int hiddenSize;
  private final int kernelSize;
  private final int layerIndex;

  /**
   * Dense float32 short-conv (HF / unpacked GGUF).
   *
   * @param inProjWeight  {@code [3*hidden, hidden]}
   * @param convWeight    depthwise kernel {@code [hidden, kernelSize]}
   * @param outProjWeight {@code [hidden, hidden]}
   * @param layerIndex    conv-arena layer this block writes
   * @throws IllegalArgumentException if {@code kernelSize < 2}
   */
  public ShortConv(
    final Tensor inProjWeight,
    final Tensor convWeight,
    final Tensor outProjWeight,
    final int layerIndex
  ) {
    this(
      new Linear.Row(inProjWeight),
      convWeight,
      new Linear.Row(outProjWeight),
      layerIndex);
  }

  /**
   * Packed in/out projections with a dense conv kernel (GGUF LFM2 default).
   *
   * @param inProjWeight  packed {@code [3*hidden, hidden]}
   * @param convWeight    depthwise kernel {@code [hidden, kernelSize]} (always dense)
   * @param outProjWeight packed {@code [hidden, hidden]}
   * @param layerIndex    conv-arena layer this block writes
   * @throws IllegalArgumentException if {@code kernelSize < 2}
   */
  public ShortConv(
    final PackedWeight inProjWeight,
    final Tensor convWeight,
    final PackedWeight outProjWeight,
    final int layerIndex
  ) {
    this(
      new Linear.Row(inProjWeight),
      convWeight,
      new Linear.Row(outProjWeight),
      layerIndex);
  }

  private ShortConv(
    final Linear.Row inProj,
    final Tensor convWeight,
    final Linear.Row outProj,
    final int layerIndex
  ) {
    this.inProj = requireNonNull(inProj, "inProj");
    this.outProj = requireNonNull(outProj, "outProj");
    requireNonNull(convWeight, "convWeight");
    this.hiddenSize = convWeight.size(0);
    this.kernelSize = convWeight.size(1);
    if (this.kernelSize < 2) {
      throw new IllegalArgumentException("shortconv kernel size must be >= 2");
    }
    float[] rawKernel = convWeight.toFloatArray();
    this.kernelT = new float[this.kernelSize * this.hiddenSize];
    for (int h = 0; h < this.hiddenSize; h++) {
      for (int k = 0; k < this.kernelSize; k++) {
        this.kernelT[k * this.hiddenSize + h] = rawKernel[h * this.kernelSize + k];
      }
    }
    this.layerIndex = layerIndex;
  }

  /**
   * One short-conv pass over a scheduled batch. Requires {@code ctx} (matmul + optional conv
   * arena / seq ids). Prefill uses {@link Context#cuSeqlensQ()}; decode uses one token per row.
   *
   * @param hiddenStates {@code [tokens, hidden]}
   * @param ctx          step context
   * @return {@code [tokens, hidden]}
   * @throws NullPointerException  if {@code ctx} is {@code null}
   * @throws IllegalStateException if {@code in_proj} width is not {@code 3 * hidden}
   */
  public Tensor forward(final Tensor hiddenStates, final Context ctx) {
    requireNonNull(ctx, "ctx");
    Tensor projected = this.inProj.forward(hiddenStates, ctx);
    int tokens = projected.size(0);
    int width = projected.size(1);
    if (width != 3 * this.hiddenSize) {
      throw new IllegalStateException(
        "shortconv in_proj width " + width + " != 3*" + this.hiddenSize);
    }

    float[] pd = projected.data();
    int pOff = projected.offset();
    Tensor bxTensor = Tensor.uninitialized(tokens, this.hiddenSize);
    Tensor gateCTensor = Tensor.uninitialized(tokens, this.hiddenSize);
    float[] bx = bxTensor.data();
    float[] gateC = gateCTensor.data();
    for (int t = 0; t < tokens; t++) {
      int base = pOff + t * width;
      int row = t * this.hiddenSize;
      VectorMath.mul(pd, base, pd, base + 2 * this.hiddenSize, bx, row, this.hiddenSize);
      System.arraycopy(pd, base + this.hiddenSize, gateC, row, this.hiddenSize);
    }

    Tensor convOut = this.causalConv(bx, tokens, ctx);
    VectorMath.mul(convOut.data(), 0, gateC, 0, convOut.data(), 0, convOut.numel());
    return this.outProj.forward(convOut, ctx);
  }

  /**
   * Causal depthwise conv of {@code B*x}. Prefill writes trailing window into the arena;
   * decode reads/updates one token. No arena → stateless range conv.
   */
  private Tensor causalConv(final float[] bx, final int tokens, final Context ctx) {
    ConvStateArena arena = ctx.convCache();
    int[] seqIds = ctx.seqIds();
    int stateLen = this.kernelSize - 1;
    Tensor outTensor = Tensor.uninitialized(tokens, this.hiddenSize);
    float[] out = outTensor.data();

    if (arena == null || seqIds == null) {
      this.prefillRange(bx, 0, tokens, out, null, stateLen);
      return outTensor;
    }

    if (ctx.isPrefill()) {
      int[] cuQ = ctx.cuSeqlensQ();
      for (int b = 0; b < cuQ.length - 1; b++) {
        int start = cuQ[b];
        int end = cuQ[b + 1];
        if (end <= start) {
          continue;
        }
        int seqId = seqIds[start];
        float[] state = arena.state(seqId, this.layerIndex);
        this.prefillRange(bx, start, end, out, state, stateLen);
      }
      return outTensor;
    }

    for (int t = 0; t < tokens; t++) {
      float[] state = arena.state(seqIds[t], this.layerIndex);
      this.decodeStep(bx, t, out, state, stateLen);
    }
    return outTensor;
  }

  /**
   * Convolves tokens {@code [start, end)} with left-padding from {@code stateOut} (or zeros).
   * When {@code stateOut} is non-null, writes the trailing {@code stateLen} tokens back.
   */
  private void prefillRange(
    final float[] bx,
    final int start,
    final int end,
    final float[] out,
    final float[] stateOut,
    final int stateLen
  ) {
    int seqTokens = end - start;
    int padded = stateLen + seqTokens;
    float[] window = new float[padded * this.hiddenSize];
    if (stateOut != null) {
      System.arraycopy(stateOut, 0, window, 0,
        Math.min(stateOut.length, stateLen * this.hiddenSize));
    }
    System.arraycopy(
      bx, start * this.hiddenSize,
      window, stateLen * this.hiddenSize,
      seqTokens * this.hiddenSize);
    for (int t = 0; t < seqTokens; t++) {
      this.convAt(window, stateLen + t, out, (start + t) * this.hiddenSize);
    }
    if (stateOut != null) {
      System.arraycopy(
        window, seqTokens * this.hiddenSize,
        stateOut, 0,
        stateLen * this.hiddenSize);
    }
  }

  /**
   * One decode token: convolve arena state + current sample directly and shift state in place.
   */
  private void decodeStep(
    final float[] bx,
    final int tokenIndex,
    final float[] out,
    final float[] state,
    final int stateLen
  ) {
    int h = this.hiddenSize;
    int outBase = tokenIndex * h;
    int bxBase = tokenIndex * h;
    VectorMath.mul(bx, bxBase, this.kernelT, stateLen * h, out, outBase, h);
    for (int k = 0; k < stateLen; k++) {
      int kOff = k * h;
      for (int i = 0; i < h; i++) {
        out[outBase + i] += state[kOff + i] * this.kernelT[kOff + i];
      }
    }
    if (stateLen > 1) {
      System.arraycopy(state, h, state, 0, (stateLen - 1) * h);
    }
    System.arraycopy(bx, bxBase, state, (stateLen - 1) * h, h);
  }

  /**
   * Depthwise dot of {@code kernelSize} window steps ending at {@code endIndexInclusive}.
   */
  private void convAt(
    final float[] window,
    final int endIndexInclusive,
    final float[] out,
    final int outBase
  ) {
    int h = this.hiddenSize;
    int start = endIndexInclusive - this.kernelSize + 1;
    VectorMath.mul(window, start * h, this.kernelT, 0, out, outBase, h);
    for (int k = 1; k < this.kernelSize; k++) {
      int wOff = (start + k) * h;
      int kOff = k * h;
      for (int i = 0; i < h; i++) {
        out[outBase + i] += window[wOff + i] * this.kernelT[kOff + i];
      }
    }
  }
}
