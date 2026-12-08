package com.igormaznitsa.nanollvm.layers;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.engine.DeltaNetStateArena;
import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime;
import com.igormaznitsa.nanollvm.tensor.Ops;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import com.igormaznitsa.nanollvm.tensor.VectorMath;
import java.util.Arrays;

/**
 * Qwen3.5 linear-attention block: causal depthwise conv, then a gated delta-rule recurrence,
 * then RMSNorm gated by SiLU. Full-attention layers in the same stack do not use this class.
 *
 * <p>Conv state is the last {@code kernel - 1} pre-activation channels. The recurrent state is
 * {@code [valueHeads, keyHeadDim, valueHeadDim]} and is updated in place on the bound
 * {@link DeltaNetStateArena}. A missing arena still runs the step from zeros and drops the result.
 *
 * <p><strong>Thread safety:</strong> not concurrent-safe; generate thread only.
 *
 * @since 1.5.0
 */
public final class GatedDeltaNet {

  private final Linear.Row qkvProj;
  private final Linear.Row zProj;
  private final Linear.Row betaProj;
  private final Linear.Row alphaProj;
  private final Linear.Row outProj;
  private final float[] convKernel;
  private final float[] negExpA;
  private final float[] dtBias;
  private final Tensor normWeight;
  private final int convDim;
  private final int kernelSize;
  private final int keyDim;
  private final int valueDim;
  private final int numKeyHeads;
  private final int numValueHeads;
  private final int keyHeadDim;
  private final int valueHeadDim;
  private final int headGroup;
  private final float queryScale;
  private final float normEps;
  private final int layerIndex;
  private final boolean tiledValueHeads;

  /**
   * @param qkvWeight     {@code [2 * keyDim + valueDim, hidden]}
   * @param zWeight       output gate {@code [valueDim, hidden]}
   * @param betaWeight    {@code [numValueHeads, hidden]}
   * @param alphaWeight   {@code [numValueHeads, hidden]}
   * @param convWeight    depthwise kernel {@code [convDim, kernel]} or {@code [convDim, 1, kernel]}
   * @param aLog          per-value-head log decay, length {@code numValueHeads}
   * @param dtBias        per-value-head bias added before softplus
   * @param normWeight    gated RMSNorm scale, length {@code valueHeadDim}
   * @param outWeight     {@code [hidden, valueDim]}
   * @param numKeyHeads   linear key heads
   * @param keyHeadDim    key head width
   * @param numValueHeads linear value heads (multiple of {@code numKeyHeads})
   * @param valueHeadDim  value head width
   * @param normEps       RMSNorm epsilon
   * @param layerIndex    delta-state arena layer
   */
  public GatedDeltaNet(
    final Tensor qkvWeight,
    final Tensor zWeight,
    final Tensor betaWeight,
    final Tensor alphaWeight,
    final Tensor convWeight,
    final Tensor aLog,
    final Tensor dtBias,
    final Tensor normWeight,
    final Tensor outWeight,
    final int numKeyHeads,
    final int keyHeadDim,
    final int numValueHeads,
    final int valueHeadDim,
    final float normEps,
    final int layerIndex
  ) {
    this(
      new Linear.Row(requireNonNull(qkvWeight, "qkvWeight")),
      new Linear.Row(requireNonNull(zWeight, "zWeight")),
      new Linear.Row(requireNonNull(betaWeight, "betaWeight")),
      new Linear.Row(requireNonNull(alphaWeight, "alphaWeight")),
      convWeight,
      aLog,
      dtBias,
      normWeight,
      new Linear.Row(requireNonNull(outWeight, "outWeight")),
      numKeyHeads,
      keyHeadDim,
      numValueHeads,
      valueHeadDim,
      normEps,
      layerIndex,
      false);
  }

  /**
   * @param tiledValueHeads GGUF stores value heads tiled, so head {@code h} reads key head
   *                        {@code h % numKeyHeads}. Hugging Face grouping uses {@code h / headGroup}.
   */
  public GatedDeltaNet(
    final Linear.Row qkvProj,
    final Linear.Row zProj,
    final Linear.Row betaProj,
    final Linear.Row alphaProj,
    final Tensor convWeight,
    final Tensor aLog,
    final Tensor dtBias,
    final Tensor normWeight,
    final Linear.Row outProj,
    final int numKeyHeads,
    final int keyHeadDim,
    final int numValueHeads,
    final int valueHeadDim,
    final float normEps,
    final int layerIndex,
    final boolean tiledValueHeads
  ) {
    this.qkvProj = requireNonNull(qkvProj, "qkvProj");
    this.zProj = requireNonNull(zProj, "zProj");
    this.betaProj = requireNonNull(betaProj, "betaProj");
    this.alphaProj = requireNonNull(alphaProj, "alphaProj");
    this.outProj = requireNonNull(outProj, "outProj");
    this.tiledValueHeads = tiledValueHeads;
    this.convKernel = kernelOf(requireNonNull(convWeight, "convWeight"));
    this.kernelSize = convWeight.ndim() == 3 ? convWeight.size(2) : convWeight.size(1);
    this.convDim = convWeight.size(0);
    if (this.kernelSize < 2) {
      throw new IllegalArgumentException("conv kernel must be >= 2");
    }
    if (numKeyHeads <= 0 || numValueHeads <= 0 || numValueHeads % numKeyHeads != 0) {
      throw new IllegalArgumentException("value heads must be a positive multiple of key heads");
    }
    this.numKeyHeads = numKeyHeads;
    this.numValueHeads = numValueHeads;
    this.keyHeadDim = keyHeadDim;
    this.valueHeadDim = valueHeadDim;
    this.keyDim = numKeyHeads * keyHeadDim;
    this.valueDim = numValueHeads * valueHeadDim;
    if (this.convDim != this.keyDim * 2 + this.valueDim) {
      throw new IllegalArgumentException(
        "conv channels " + this.convDim + " != 2*key + value " + (this.keyDim * 2 + this.valueDim));
    }
    this.headGroup = numValueHeads / numKeyHeads;
    this.queryScale = (float) (1.0 / Math.sqrt(keyHeadDim));
    this.normEps = normEps;
    this.layerIndex = layerIndex;
    float[] rawALog = requireVector(aLog, numValueHeads, "A_log");
    this.negExpA = new float[numValueHeads];
    for (int h = 0; h < numValueHeads; h++) {
      this.negExpA[h] = (float) -Math.exp(rawALog[h]);
    }
    this.dtBias = requireVector(dtBias, numValueHeads, "dt_bias");
    this.normWeight = requireNonNull(normWeight, "normWeight");
  }

  private static void l2Normalize(
    final float[] data,
    final int tokens,
    final int heads,
    final int dim,
    final float scale
  ) {
    for (int t = 0; t < tokens; t++) {
      for (int h = 0; h < heads; h++) {
        int base = (t * heads + h) * dim;
        float sum = VectorMath.sumSquares(data, base, dim);
        float inv = (float) (scale / Math.sqrt(sum + 1e-6));
        VectorMath.scale(data, base, inv, data, base, dim);
      }
    }
  }

  private static float[] kernelOf(final Tensor convWeight) {
    return convWeight.toFloatArray();
  }

  private static float[] requireVector(final Tensor tensor, final int length, final String name) {
    requireNonNull(tensor, name);
    if (tensor.numel() != length) {
      throw new IllegalArgumentException(name + " length " + tensor.numel() + " != " + length);
    }
    return tensor.toFloatArray();
  }

  private static float silu(final float value) {
    return (float) (value / (1.0 + Math.exp(-value)));
  }

  private static float softplus(final float value) {
    if (value > 20f) {
      return value;
    }
    return (float) Math.log1p(Math.exp(value));
  }

  private static float[] sigmoid(final float[] values, final int off, final int n) {
    float[] out = new float[n];
    for (int i = 0; i < n; i++) {
      out[i] = (float) (1.0 / (1.0 + Math.exp(-values[off + i])));
    }
    return out;
  }

  /**
   * One linear-attention pass. {@code hiddenStates} is {@code [tokens, hidden]}.
   *
   * @param hiddenStates mixer input
   * @param ctx          step context (optional delta arena and sequence ids)
   * @return {@code [tokens, hidden]}
   */
  public Tensor forward(final Tensor hiddenStates, final Context ctx) {
    requireNonNull(ctx, "ctx");
    int tokens = hiddenStates.size(0);
    Tensor qkvTensor = this.qkvProj.forward(hiddenStates, ctx);
    float[] mixed = qkvTensor.offset() == 0 ? qkvTensor.data() : qkvTensor.toFloatArray();
    this.causalConv(mixed, tokens, ctx);
    Tensor queryTensor = Tensor.uninitialized(tokens, this.keyDim);
    Tensor keyTensor = Tensor.uninitialized(tokens, this.keyDim);
    Tensor valueTensor = Tensor.uninitialized(tokens, this.valueDim);
    float[] query = queryTensor.data();
    float[] key = keyTensor.data();
    float[] value = valueTensor.data();
    this.splitQkv(mixed, tokens, query, key, value);
    l2Normalize(query, tokens, this.numKeyHeads, this.keyHeadDim, this.queryScale);
    l2Normalize(key, tokens, this.numKeyHeads, this.keyHeadDim, 1f);

    Tensor betaTensor = this.betaProj.forward(hiddenStates, ctx);
    float[] beta = sigmoid(betaTensor.data(), betaTensor.offset(), betaTensor.numel());
    Tensor alphaTensor = this.alphaProj.forward(hiddenStates, ctx);
    float[] decay = this.decayOf(alphaTensor.data(), alphaTensor.offset(), tokens);
    Tensor coreTensor = Tensor.uninitialized(tokens, this.numValueHeads, this.valueHeadDim);
    this.recurrent(query, key, value, beta, decay, coreTensor.data(), tokens, ctx);

    Tensor gated = this.gateNorm(
      coreTensor,
      this.zProj.forward(hiddenStates, ctx)
        .reshape(tokens, this.numValueHeads, this.valueHeadDim));
    return this.outProj.forward(
      gated.reshape(tokens, this.valueDim), ctx);
  }

  /**
   * Causal depthwise conv. Weight tap {@code 0} multiplies the oldest sample in the window.
   * State, when present, is the last {@code kernel - 1} raw inputs.
   */
  void causalConv(final float[] mixed, final int tokens, final Context ctx) {
    DeltaNetStateArena arena = ctx.deltaCache();
    int[] seqIds = ctx.seqIds();
    int stateLen = this.kernelSize - 1;
    if (arena == null || seqIds == null) {
      float[] state = new float[this.convDim * stateLen];
      this.convRange(mixed, 0, tokens, state, stateLen);
      return;
    }
    if (ctx.isPrefill()) {
      int[] cuQ = ctx.cuSeqlensQ();
      for (int b = 0; b < cuQ.length - 1; b++) {
        int start = cuQ[b];
        int end = cuQ[b + 1];
        if (end <= start) {
          continue;
        }
        this.convRange(
          mixed, start, end, arena.convState(seqIds[start], this.layerIndex), stateLen);
      }
      return;
    }
    for (int t = 0; t < tokens; t++) {
      this.convRange(mixed, t, t + 1, arena.convState(seqIds[t], this.layerIndex), stateLen);
    }
  }

  private void convRange(
    final float[] mixed,
    final int start,
    final int end,
    final float[] state,
    final int stateLen
  ) {
    int seq = end - start;
    if (seq == 1) {
      this.convSingleToken(mixed, start * this.convDim, state, stateLen);
      return;
    }
    float[] raw = new float[seq * this.convDim];
    System.arraycopy(mixed, start * this.convDim, raw, 0, raw.length);
    for (int t = 0; t < seq; t++) {
      int outRow = (start + t) * this.convDim;
      for (int c = 0; c < this.convDim; c++) {
        float acc = 0f;
        int kBase = c * this.kernelSize;
        for (int k = 0; k < this.kernelSize; k++) {
          acc += this.convKernel[kBase + k] * this.sample(raw, state, t, c, k, stateLen);
        }
        mixed[outRow + c] = silu(acc);
      }
    }
    this.storeConvState(raw, seq, state, stateLen);
  }

  private void convSingleToken(
    final float[] mixed,
    final int rowOff,
    final float[] state,
    final int stateLen
  ) {
    float[] kernel = this.convKernel;
    int kSize = this.kernelSize;
    int dim = this.convDim;
    for (int c = 0; c < dim; c++) {
      int sBase = c * stateLen;
      int kBase = c * kSize;
      float raw = mixed[rowOff + c];
      float acc = raw * kernel[kBase + stateLen];
      for (int s = 0; s < stateLen; s++) {
        acc += state[sBase + s] * kernel[kBase + s];
      }
      if (stateLen > 1) {
        System.arraycopy(state, sBase + 1, state, sBase, stateLen - 1);
      }
      state[sBase + stateLen - 1] = raw;
      mixed[rowOff + c] = silu(acc);
    }
  }

  private float sample(
    final float[] raw,
    final float[] state,
    final int t,
    final int channel,
    final int tap,
    final int stateLen
  ) {
    int index = t + tap;
    if (index < stateLen) {
      return state[channel * stateLen + index];
    }
    return raw[(index - stateLen) * this.convDim + channel];
  }

  private void storeConvState(
    final float[] raw,
    final int seq,
    final float[] state,
    final int stateLen
  ) {
    float[] next = new float[this.convDim * stateLen];
    for (int c = 0; c < this.convDim; c++) {
      for (int s = 0; s < stateLen; s++) {
        int time = seq - stateLen + s;
        next[c * stateLen + s] = time >= 0
          ? raw[time * this.convDim + c]
          : state[c * stateLen + (stateLen + time)];
      }
    }
    System.arraycopy(next, 0, state, 0, next.length);
  }

  private void splitQkv(
    final float[] mixed,
    final int tokens,
    final float[] query,
    final float[] key,
    final float[] value
  ) {
    for (int t = 0; t < tokens; t++) {
      int row = t * this.convDim;
      System.arraycopy(mixed, row, query, t * this.keyDim, this.keyDim);
      System.arraycopy(mixed, row + this.keyDim, key, t * this.keyDim, this.keyDim);
      System.arraycopy(mixed, row + 2 * this.keyDim, value, t * this.valueDim, this.valueDim);
    }
  }

  private void recurrent(
    final float[] query,
    final float[] key,
    final float[] value,
    final float[] beta,
    final float[] decay,
    final float[] core,
    final int tokens,
    final Context ctx
  ) {
    DeltaNetStateArena arena = ctx.deltaCache();
    int[] seqIds = ctx.seqIds();
    MatmulRuntime runtime = ctx.matmul() == null ? MatmulRuntime.sequential() : ctx.matmul();
    if (arena == null || seqIds == null) {
      float[] state = new float[this.numValueHeads * this.keyHeadDim * this.valueHeadDim];
      this.ruleRangeParallel(query, key, value, beta, decay, core, 0, tokens, state, runtime);
      return;
    }
    if (ctx.isPrefill()) {
      int[] cuQ = ctx.cuSeqlensQ();
      for (int b = 0; b < cuQ.length - 1; b++) {
        int start = cuQ[b];
        int end = cuQ[b + 1];
        if (end <= start) {
          continue;
        }
        this.ruleRangeParallel(
          query, key, value, beta, decay, core, start, end,
          arena.recurrentState(seqIds[start], this.layerIndex), runtime);
      }
      return;
    }
    for (int t = 0; t < tokens; t++) {
      this.ruleRangeParallel(
        query, key, value, beta, decay, core, t, t + 1,
        arena.recurrentState(seqIds[t], this.layerIndex), runtime);
    }
  }

  private void ruleRangeParallel(
    final float[] query,
    final float[] key,
    final float[] value,
    final float[] beta,
    final float[] decay,
    final float[] core,
    final int start,
    final int end,
    final float[] state,
    final MatmulRuntime runtime
  ) {
    if (this.numValueHeads <= 1 || runtime.cpuThreads() <= 1) {
      this.ruleHeads(query, key, value, beta, decay, core, start, end, state, 0,
        this.numValueHeads);
      return;
    }
    runtime.parallelRanges(
      this.numValueHeads,
      (h0, h1) -> this.ruleHeads(query, key, value, beta, decay, core, start, end, state, h0, h1));
  }

  /**
   * Gated delta rule over tokens {@code [start, end)}. {@code state} is updated in place.
   */
  void ruleRange(
    final float[] query,
    final float[] key,
    final float[] value,
    final float[] beta,
    final float[] decay,
    final float[] core,
    final int start,
    final int end,
    final float[] state
  ) {
    this.ruleHeads(query, key, value, beta, decay, core, start, end, state, 0, this.numValueHeads);
  }

  private void ruleHeads(
    final float[] query,
    final float[] key,
    final float[] value,
    final float[] beta,
    final float[] decay,
    final float[] core,
    final int start,
    final int end,
    final float[] state,
    final int headStart,
    final int headEnd
  ) {
    int kDim = this.keyHeadDim;
    int vDim = this.valueHeadDim;
    int kvStride = kDim * vDim;
    float[] predicted = new float[vDim];
    float[] delta = new float[vDim];
    for (int h = headStart; h < headEnd; h++) {
      int keyHead = this.tiledValueHeads ? h % this.numKeyHeads : h / this.headGroup;
      int sBase = h * kvStride;
      for (int t = start; t < end; t++) {
        int qBase = (t * this.numKeyHeads + keyHead) * kDim;
        int vBase = (t * this.numValueHeads + h) * vDim;
        float decayScale = (float) Math.exp(decay[t * this.numValueHeads + h]);
        float betaT = beta[t * this.numValueHeads + h];

        Arrays.fill(predicted, 0f);
        for (int k = 0; k < kDim; k++) {
          VectorMath.scaleAndAxpy(
            state, sBase + k * vDim, decayScale, key[qBase + k], predicted, 0, vDim);
        }

        for (int v = 0; v < vDim; v++) {
          delta[v] = (value[vBase + v] - predicted[v]) * betaT;
        }

        Arrays.fill(core, vBase, vBase + vDim, 0f);
        for (int k = 0; k < kDim; k++) {
          VectorMath.rank1UpdateAndReadout(
            state, sBase + k * vDim, key[qBase + k], delta, 0, query[qBase + k], core, vBase, vDim);
        }
      }
    }
  }

  private Tensor gateNorm(final Tensor core, final Tensor gate) {
    Tensor normed = Ops.rmsNorm(core, this.normWeight, this.normEps, false);
    float[] data = normed.data();
    VectorMath.siluMul(gate.data(), gate.offset(), data, 0, data, 0, normed.numel());
    return normed;
  }

  private float[] decayOf(final float[] alpha, final int alphaOff, final int tokens) {
    float[] decay = new float[tokens * this.numValueHeads];
    int heads = this.numValueHeads;
    for (int t = 0; t < tokens; t++) {
      int base = t * heads;
      for (int h = 0; h < heads; h++) {
        decay[base + h] = this.negExpA[h] * softplus(alpha[alphaOff + base + h] + this.dtBias[h]);
      }
    }
    return decay;
  }
}
