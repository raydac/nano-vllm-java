package com.igormaznitsa.nanollvm.layers;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime;
import com.igormaznitsa.nanollvm.tensor.Ops;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import com.igormaznitsa.nanollvm.tensor.VectorMath;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

/**
 * Normalization and rotary-embedding bricks used by architecture graphs.
 *
 * <p>{@link RMSNorm} is the chat default (optional {@code 1+w} gain, optional weightless identity
 * scale). {@link LayerNorm} is BERT. {@link RotaryEmbedding} applies precomputed cos/sin tables
 * to Q/K; {@link RotaryEmbedding.Tables} interns tables so layers that share a RoPE config share
 * one cache (owned by the model, not the process).
 */
public final class Norms {

  private Norms() {
  }

  /**
   * Immutable RMSNorm: scale vector is fixed at construction.
   *
   * <p>When {@code onePlusWeight} is true, stored {@code w} is applied as {@code (1 + w)} (Gemma 3
   * checkpoints store a delta from 1). {@link #weightless(float)} has no scale vector and uses
   * identity gain (Gemma 4 shared-V residual).
   */
  public static final class RMSNorm {
    private final float eps;
    private final boolean onePlusWeight;
    private final Tensor weight;

    /**
     * RMSNorm with stored weight applied as-is ({@code onePlusWeight == false}).
     *
     * @param weight per-channel scale, last-axis width
     * @param eps    stability epsilon
     */
    public RMSNorm(final Tensor weight, final float eps) {
      this(weight, eps, false);
    }

    /**
     * RMSNorm with an explicit {@code (1 + w)} vs stored-{@code w} rule.
     *
     * @param weight        per-channel scale
     * @param eps           stability epsilon
     * @param onePlusWeight {@code true} to apply {@code 1 + w} (Gemma 3)
     */
    public RMSNorm(final Tensor weight, final float eps, final boolean onePlusWeight) {
      this.weight = requireNonNull(weight, "weight");
      this.eps = eps;
      this.onePlusWeight = onePlusWeight;
    }

    private RMSNorm(final float eps) {
      this.weight = null;
      this.eps = eps;
      this.onePlusWeight = false;
    }

    /**
     * RMSNorm with identity scale ({@code weight == null}). Used where a residual still needs
     * RMS energy but the checkpoint has no gain tensor.
     *
     * @param eps stability epsilon
     * @return weightless norm
     * @since 1.1.0
     */
    public static RMSNorm weightless(final float eps) {
      return new RMSNorm(eps);
    }

    /**
     * Per-channel scale, or {@code null} for {@link #weightless(float)}.
     *
     * @return scale tensor, or {@code null}
     */
    public Tensor weight() {
      return this.weight;
    }

    public float getEpsilon() {
      return this.eps;
    }

    public boolean isOnePlusWeight() {
      return this.onePlusWeight;
    }

    /**
     * RMS-normalizes {@code x} along the last axis.
     *
     * @param x activations
     * @return normalized tensor, same shape as {@code x}
     */
    public Tensor forward(final Tensor x) {
      if (this.weight == null) {
        return Ops.rmsNorm(x, this.eps);
      }
      return Ops.rmsNorm(x, this.weight, this.eps, this.onePlusWeight);
    }

    /**
     * Fused residual add then RMSNorm: {@code summed = x + residual}, then this norm.
     *
     * @param x        branch output to add
     * @param residual incoming residual stream
     * @return {@code {normed, xPlusResidual}} — keep both; dropping the sum breaks the residual
     * @see Ops#addRmsNorm(Tensor, Tensor, Tensor, float, boolean)
     */
    public Tensor[] forward(final Tensor x, final Tensor residual) {
      if (this.weight == null) {
        return Ops.addRmsNorm(x, residual, this.eps);
      }
      return Ops.addRmsNorm(x, residual, this.weight, this.eps, this.onePlusWeight);
    }
  }

  /**
   * Immutable LayerNorm with affine weight and bias (BERT).
   *
   * @since 1.1.0
   */
  public static final class LayerNorm {
    private final float eps;
    private final Tensor weight;
    private final Tensor bias;

    /**
     * Affine LayerNorm along the last axis ({@code y = normalize(x) * weight + bias}).
     *
     * @param weight per-channel scale
     * @param bias   per-channel shift
     * @param eps    stability epsilon
     */
    public LayerNorm(final Tensor weight, final Tensor bias, final float eps) {
      this.weight = requireNonNull(weight, "weight");
      this.bias = requireNonNull(bias, "bias");
      this.eps = eps;
    }

    /**
     * Layer-normalizes {@code x} along the last axis, then affine {@code y = n * w + b}.
     *
     * @param x activations
     * @return normalized tensor, same shape as {@code x}
     */
    public Tensor forward(final Tensor x) {
      return Ops.layerNorm(x, this.weight, this.bias, this.eps);
    }
  }

  /**
   * Rotary position embedding: precomputed cos/sin tables applied to query and key heads.
   * Independent tokens may run on the step matmul pool when the rotate is large enough.
   *
   * <p>{@link #of} uses full-head inv-freq ({@code rotaryDim == headSize}).
   * {@link #proportional} leaves a tail of angles at inv-freq {@code 0} (identity rotation) for
   * Gemma 4 global RoPE ({@code partial_rotary_factor}).
   * {@link #leading} rotates only the first {@code rotaryDim} channels (Qwen3.5 partial RoPE);
   * the frequency base is that width, and the tail is copied unchanged.
   */
  public static final class RotaryEmbedding {
    private static final int INITIAL_CACHE_POSITIONS = 4096;

    private final int headSize;
    private final int rotaryDim;
    private final int maxPositionEmbeddings;
    private final double[] invFreq;
    private final double attentionFactor;
    private volatile float[] cosSinCache;

    /**
     * Full-head RoPE. {@code rotaryDim} must equal {@code headSize}.
     *
     * @param headSize              per-head width
     * @param rotaryDim             must equal {@code headSize}
     * @param maxPositionEmbeddings table length (positions {@code [0, max)})
     * @param base                  RoPE theta
     * @throws IllegalArgumentException if {@code rotaryDim != headSize}
     */
    public RotaryEmbedding(final int headSize, final int rotaryDim, final int maxPositionEmbeddings,
                           final float base) {
      this(headSize, rotaryDim, maxPositionEmbeddings, defaultInvFreq(headSize, rotaryDim, base),
        1.0);
    }

    private RotaryEmbedding(
      final int headSize,
      final int rotaryDim,
      final int maxPositionEmbeddings,
      final double[] invFreq,
      final double attentionFactor
    ) {
      if (rotaryDim <= 0 || rotaryDim > headSize || (rotaryDim & 1) != 0) {
        throw new IllegalArgumentException(
          "rotaryDim must be a positive even width no larger than headSize");
      }
      if (invFreq.length != rotaryDim / 2) {
        throw new IllegalArgumentException("invFreq length must be rotaryDim/2");
      }
      if (maxPositionEmbeddings <= 0) {
        throw new IllegalArgumentException("maxPositionEmbeddings must be > 0");
      }
      this.headSize = headSize;
      this.rotaryDim = rotaryDim;
      this.maxPositionEmbeddings = maxPositionEmbeddings;
      this.invFreq = invFreq.clone();
      this.attentionFactor = attentionFactor;
      int initial = Math.min(maxPositionEmbeddings, INITIAL_CACHE_POSITIONS);
      this.cosSinCache = buildCache(0, initial, null, this.invFreq, rotaryDim, attentionFactor);
    }

    private static float[] buildCache(
      final int fromPos,
      final int toPos,
      final float[] existing,
      final double[] invFreq,
      final int rotaryDim,
      final double attentionFactor
    ) {
      int pairs = invFreq.length;
      float[] cache = existing == null
        ? new float[Math.multiplyExact(toPos, rotaryDim)]
        : Arrays.copyOf(existing, Math.multiplyExact(toPos, rotaryDim));
      for (int pos = fromPos; pos < toPos; pos++) {
        int base = pos * rotaryDim;
        for (int i = 0; i < pairs; i++) {
          double freq = pos * invFreq[i];
          cache[base + i] = (float) (Math.cos(freq) * attentionFactor);
          cache[base + pairs + i] = (float) (Math.sin(freq) * attentionFactor);
        }
      }
      return cache;
    }

    private static double[] defaultInvFreq(final int headSize, final int rotaryDim,
                                           final float base) {
      if (rotaryDim != headSize) {
        throw new IllegalArgumentException("rotaryDim must equal headSize");
      }
      int half = rotaryDim / 2;
      double[] invFreq = new double[half];
      for (int i = 0; i < half; i++) {
        invFreq[i] = 1.0 / Math.pow(base, (2.0 * i) / rotaryDim);
      }
      return invFreq;
    }

    /**
     * Full-head RoPE table (same as the public constructor).
     *
     * @param headSize    per-head width
     * @param rotaryDim   must equal {@code headSize}
     * @param maxPosition table length
     * @param base        RoPE theta
     * @return internable table
     */
    public static RotaryEmbedding of(
      final int headSize,
      final int rotaryDim,
      final int maxPosition,
      final float base
    ) {
      return new RotaryEmbedding(headSize, rotaryDim, maxPosition, base);
    }

    public static RotaryEmbedding scaled(
      final int headSize,
      final int rotaryDim,
      final int maxPosition,
      final float base,
      final double[] invFreq,
      final double attentionFactor
    ) {
      return new RotaryEmbedding(headSize, rotaryDim, maxPosition, invFreq, attentionFactor);
    }

    /**
     * Partial RoPE: only the first {@code partialRotaryFactor * headSize / 2} angle pairs rotate;
     * remaining pairs keep inv-freq {@code 0} (cos=1, sin=0). Gemma 4 global attention.
     *
     * @param headSize            per-head width
     * @param maxPosition         table length
     * @param base                RoPE theta
     * @param partialRotaryFactor fraction of the head that rotates, in {@code (0, 1]}
     * @return internable table
     * @since 1.1.0
     */
    public static RotaryEmbedding proportional(
      final int headSize,
      final int maxPosition,
      final float base,
      final float partialRotaryFactor
    ) {
      int half = headSize / 2;
      int ropeAngles = (int) (partialRotaryFactor * headSize / 2.0);
      double[] invFreq = new double[half];
      for (int i = 0; i < ropeAngles; i++) {
        invFreq[i] = 1.0 / Math.pow(base, (2.0 * i) / headSize);
      }
      return new RotaryEmbedding(headSize, headSize, maxPosition, invFreq, 1.0);
    }

    /**
     * Partial RoPE on the leading {@code rotaryDim} channels. Inverse frequencies use
     * {@code rotaryDim} as the base width (Qwen3.5), and channels past {@code rotaryDim} are
     * copied unchanged. Text-only positions make Qwen3.5 multimodal RoPE the same table.
     *
     * @param headSize    per-head width
     * @param rotaryDim   even rotated width in {@code (0, headSize]}
     * @param maxPosition table length
     * @param base        RoPE theta
     * @return internable table
     * @since 1.5.0
     */
    public static RotaryEmbedding leading(
      final int headSize,
      final int rotaryDim,
      final int maxPosition,
      final float base
    ) {
      int pairs = rotaryDim / 2;
      double[] invFreq = new double[pairs];
      for (int i = 0; i < pairs; i++) {
        invFreq[i] = 1.0 / Math.pow(base, (2.0 * i) / rotaryDim);
      }
      return new RotaryEmbedding(headSize, rotaryDim, maxPosition, invFreq, 1.0);
    }

    public int getRotaryDim() {
      return this.rotaryDim;
    }

    private float[] ensureCacheFor(final int maxPosNeeded) {
      if (maxPosNeeded < 0 || maxPosNeeded >= this.maxPositionEmbeddings) {
        throw new IllegalArgumentException(
          "RoPE position %d out of range [0, %d)".formatted(
            maxPosNeeded, this.maxPositionEmbeddings));
      }
      float[] current = this.cosSinCache;
      int cachedPositions = current.length / this.rotaryDim;
      if (maxPosNeeded < cachedPositions) {
        return current;
      }
      return this.growCache(maxPosNeeded);
    }

    private synchronized float[] growCache(final int maxPosNeeded) {
      float[] current = this.cosSinCache;
      int cachedPositions = current.length / this.rotaryDim;
      if (maxPosNeeded < cachedPositions) {
        return current;
      }
      int target = cachedPositions;
      while (target <= maxPosNeeded) {
        target = Math.min(this.maxPositionEmbeddings, Math.max(target * 2, maxPosNeeded + 1));
      }
      float[] grown = buildCache(
        cachedPositions, target, current, this.invFreq, this.rotaryDim, this.attentionFactor);
      this.cosSinCache = grown;
      return grown;
    }

    public void copyAngles(final int position, final float[] dest) {
      if (position < 0 || position >= this.maxPositionEmbeddings) {
        throw new IllegalArgumentException(
          "RoPE position %d out of range [0, %d)".formatted(position, this.maxPositionEmbeddings));
      }
      if (dest.length < this.rotaryDim) {
        throw new IllegalArgumentException("angle buffer shorter than rotaryDim");
      }
      float[] cache = this.ensureCacheFor(position);
      System.arraycopy(cache, position * this.rotaryDim, dest, 0, this.rotaryDim);
    }

    /**
     * Rotates {@code query} and {@code key} at the given token positions (sequential).
     *
     * @param positions rank-1 positions, one per token (rounded to int)
     * @param query     {@code [tokens, headsQ, headSize]}
     * @param key       {@code [tokens, headsK, headSize]}
     * @return {@code {rotatedQuery, rotatedKey}}
     * @throws IllegalArgumentException if a position is outside {@code [0, maxPosition)}
     */
    public Tensor[] forward(final Tensor positions, final Tensor query, final Tensor key) {
      return this.forward(positions, query, key, null);
    }

    /**
     * Rotates {@code query} and {@code key}. Independent tokens may run on
     * {@link Context#matmul()} when the work is large enough.
     *
     * @param positions rank-1 positions, one per token (rounded to int)
     * @param query     {@code [tokens, headsQ, headSize]}
     * @param key       {@code [tokens, headsK, headSize]}
     * @param context   step context (matmul pool), or {@code null} for sequential
     * @return {@code {rotatedQuery, rotatedKey}}
     * @throws IllegalArgumentException if a position is outside {@code [0, maxPosition)}
     */
    public Tensor[] forward(
      final Tensor positions,
      final Tensor query,
      final Tensor key,
      final Context context
    ) {
      int tokens = query.size(0);
      int headsQ = query.size(1);
      int headsK = key.size(1);
      Tensor qOut = Tensor.uninitialized(query.shape());
      Tensor kOut = Tensor.uninitialized(key.shape());
      float[] cache = this.ensureCacheForBatch(positions, tokens);
      MatmulRuntime runtime = context != null && context.matmul() != null
        ? context.matmul()
        : MatmulRuntime.sequential();
      int cost = tokens * this.headSize * (headsQ + headsK);
      if (cost < 4096) {
        this.rotateTokens(0, tokens, positions, query, key, qOut, kOut, headsQ, headsK, cache);
        return new Tensor[] {qOut, kOut};
      }
      runtime.parallelRanges(
        tokens,
        (start, end) -> this.rotateTokens(
          start, end, positions, query, key, qOut, kOut, headsQ, headsK, cache));
      return new Tensor[] {qOut, kOut};
    }

    public Tensor forwardQuery(
      final Tensor positions,
      final Tensor query,
      final Context context
    ) {
      int tokens = query.size(0);
      int headsQ = query.size(1);
      Tensor qOut = Tensor.uninitialized(query.shape());
      float[] cache = this.ensureCacheForBatch(positions, tokens);
      MatmulRuntime runtime = context != null && context.matmul() != null
        ? context.matmul()
        : MatmulRuntime.sequential();
      int cost = tokens * this.headSize * headsQ;
      if (cost < 4096) {
        this.rotateQueryTokens(0, tokens, positions, query, qOut, headsQ, cache);
        return qOut;
      }
      runtime.parallelRanges(
        tokens,
        (start, end) -> this.rotateQueryTokens(start, end, positions, query, qOut, headsQ, cache));
      return qOut;
    }

    private float[] ensureCacheForBatch(final Tensor positions, final int tokens) {
      int maxPos = 0;
      for (int t = 0; t < tokens; t++) {
        int pos = Math.round(positions.get(t));
        if (pos < 0 || pos >= this.maxPositionEmbeddings) {
          throw new IllegalArgumentException(
            "RoPE position %d out of range [0, %d)".formatted(pos, this.maxPositionEmbeddings));
        }
        if (pos > maxPos) {
          maxPos = pos;
        }
      }
      return tokens == 0 ? this.cosSinCache : this.ensureCacheFor(maxPos);
    }

    private void rotateTokens(
      final int tokenStart,
      final int tokenEnd,
      final Tensor positions,
      final Tensor query,
      final Tensor key,
      final Tensor qOut,
      final Tensor kOut,
      final int headsQ,
      final int headsK,
      final float[] cache
    ) {
      for (int t = tokenStart; t < tokenEnd; t++) {
        int pos = Math.round(positions.get(t));
        int cBase = pos * this.rotaryDim;
        this.apply(query, qOut, t, headsQ, cache, cBase);
        this.apply(key, kOut, t, headsK, cache, cBase);
      }
    }

    private void rotateQueryTokens(
      final int tokenStart,
      final int tokenEnd,
      final Tensor positions,
      final Tensor query,
      final Tensor qOut,
      final int headsQ,
      final float[] cache
    ) {
      for (int t = tokenStart; t < tokenEnd; t++) {
        int pos = Math.round(positions.get(t));
        this.apply(query, qOut, t, headsQ, cache, pos * this.rotaryDim);
      }
    }

    /**
     * Applies the cos/sin pair at {@code cBase} to every head of one token.
     */
    private void apply(
      final Tensor in,
      final Tensor out,
      final int token,
      final int heads,
      final float[] cache,
      final int cBase
    ) {
      int pairs = this.rotaryDim / 2;
      float[] inData = in.data();
      float[] outData = out.data();
      int inOff = in.offset();
      int tail = this.headSize - this.rotaryDim;
      for (int h = 0; h < heads; h++) {
        int base = inOff + (token * heads + h) * this.headSize;
        int oBase = (token * heads + h) * this.headSize;
        VectorMath.ropePair(inData, base, cache, cBase, outData, oBase, pairs);
        if (tail > 0) {
          System.arraycopy(inData, base + this.rotaryDim, outData, oBase + this.rotaryDim, tail);
        }
      }
    }

    /**
     * Interns RoPE tables by config key so layers that share head size / theta / window share one
     * cos/sin cache. Owned by the model graph, not process-wide.
     */
    public static final class Tables {
      private final Map<String, RotaryEmbedding> byKey = new HashMap<>();

      /**
       * Full-head table for {@code (headSize, rotaryDim, maxPosition, base)}, created once.
       *
       * @return cached {@link RotaryEmbedding#of}
       */
      public RotaryEmbedding get(
        final int headSize,
        final int rotaryDim,
        final int maxPosition,
        final float base
      ) {
        return this.byKey.computeIfAbsent(
          headSize + ":" + rotaryDim + ":" + maxPosition + ":" + base,
          k -> RotaryEmbedding.of(headSize, rotaryDim, maxPosition, base));
      }

      public RotaryEmbedding getScaled(
        final String key,
        final int headSize,
        final int rotaryDim,
        final int maxPosition,
        final float base,
        final double[] invFreq,
        final double attentionFactor
      ) {
        return this.byKey.computeIfAbsent(
          key,
          k -> RotaryEmbedding.scaled(
            headSize, rotaryDim, maxPosition, base, invFreq, attentionFactor));
      }

      /**
       * Partial-RoPE table for Gemma 4 global layers, created once per key.
       *
       * @return cached {@link RotaryEmbedding#proportional}
       * @since 1.1.0
       */
      public RotaryEmbedding proportional(
        final int headSize,
        final int maxPosition,
        final float base,
        final float partialRotaryFactor
      ) {
        return this.byKey.computeIfAbsent(
          "p:" + headSize + ":" + maxPosition + ":" + base + ":" + partialRotaryFactor,
          k -> RotaryEmbedding.proportional(headSize, maxPosition, base, partialRotaryFactor));
      }

      /**
       * Leading partial-RoPE table for Qwen3.5 full attention, created once per key.
       *
       * @return cached {@link RotaryEmbedding#leading}
       * @since 1.5.0
       */
      public RotaryEmbedding leading(
        final int headSize,
        final int rotaryDim,
        final int maxPosition,
        final float base
      ) {
        return this.byKey.computeIfAbsent(
          "lead:" + headSize + ":" + rotaryDim + ":" + maxPosition + ":" + base,
          k -> RotaryEmbedding.leading(headSize, rotaryDim, maxPosition, base));
      }
    }
  }
}
