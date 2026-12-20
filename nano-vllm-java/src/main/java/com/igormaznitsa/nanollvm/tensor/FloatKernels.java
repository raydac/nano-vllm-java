package com.igormaznitsa.nanollvm.tensor;

import com.igormaznitsa.nanollvm.internal.GgufDequant;
import com.igormaznitsa.nanollvm.models.internal.PackedWeight;
import com.igormaznitsa.nanollvm.tensor.kernels.PackedLinearKernel;

/**
 * Pluggable low-level float kernels over contiguous {@code float[]} slices.
 *
 * <h2>What this is</h2>
 * Hot numeric work in this engine (dot products inside linear layers, RMSNorm energy,
 * scaled elementwise products) does not sit on {@link Tensor} directly. Kernels operate on
 * <strong>raw buffers with explicit offsets and lengths</strong>, matching how {@link Tensor}
 * stores a view: logical element {@code i} lives at {@code array[offset + i]}.
 *
 * <p>Implementations:
 * <ul>
 *   <li><strong>Scalar</strong> — plain Java loops ({@code ScalarFloatKernels})</li>
 *   <li><strong>Vector</strong> — JDK incubator Vector API / SIMD ({@code VectorFloatKernels})</li>
 *   <li><strong>TornadoVM</strong> — optional heterogeneous backend when {@code tornado.api} and
 *       {@code tornado.runtime} are on the module path. Dense GEMV, chat attention, and the
 *       elementwise kernels run as TornadoVM tasks, including one-token decode.
 *       Image convolution reads the NCHW picture on the device: the layer weights stay
 *       resident, and SiLU is applied in that same task.
 *       {@code -Dnanollvm.tornado.layers} sets how many decoder layers share one task graph
 *       (default 4). {@code -Dnanollvm.tornado.weight} sets the largest weight kept in one device
 *       buffer; a larger matrix is streamed in tiles. The Vector API is a separate mode</li>
 * </ul>
 * Selection is done once by {@link FloatKernelsFactory} (see {@code -Dnanollvm.kernels}).
 * The process-wide default instance is {@link #get()}; {@link VectorMath} delegates to it.
 *
 * <h2>Contract shared by every method</h2>
 * <ul>
 *   <li>Slices are half-open ranges {@code [offset, offset + n)} inside each array.</li>
 *   <li>Callers must ensure bounds; kernels do not re-validate on every call (hot path).</li>
 *   <li>{@code n == 0} is allowed and is a no-op / returns {@code 0} for reductions.</li>
 *   <li>Results are IEEE {@code float32}; Vector and scalar paths are intended to be
 *       numerically close, not bit-identical (FMA / reduction order can differ).</li>
 * </ul>
 *
 * <h2>Hard part — SIMD + scalar tail</h2>
 * The Vector backend processes {@code SPECIES.length()} lanes per iteration, then a
 * <em>scalar tail</em> for the remaining {@code n % laneCount} elements. That split is why
 * offsets matter: loads are {@code fromArray(species, array, offset + i)}, not “start of array”.
 *
 * @see FloatKernelsFactory
 * @see VectorMath
 * @see Tensor
 * @see com.igormaznitsa.nanollvm.utils.NanoLlvmProps#PROP_TORNADO_LAYERS
 * @see com.igormaznitsa.nanollvm.utils.NanoLlvmProps#PROP_TORNADO_WEIGHT
 */
public abstract class FloatKernels {

  private static final FloatKernels INSTANCE = FloatKernelsFactory.create();

  /**
   * For subclasses ({@code ScalarFloatKernels}, {@code VectorFloatKernels}) only.
   */
  protected FloatKernels() {
  }

  /**
   * Process-wide kernel backend chosen at class initialization via {@link FloatKernelsFactory#create()}.
   *
   * <p>Honors {@code -Dnanollvm.kernels=auto|tornado|vector|scalar}
   * (aliases {@code gpu}/{@code simd}/{@code plain}).
   */
  static FloatKernels get() {
    return INSTANCE;
  }

  /**
   * Initializes the process-wide backend. Device layer graphs register during that initialization.
   */
  public static void loadBackend() {
    get();
  }

  /**
   * Drops device-resident plans that captured these weight arrays. CPU backends do nothing.
   * Closing a model calls this so TornadoVM can free that model's copies.
   *
   * @param weights backing arrays of dense weight tensors; {@code null} elements are ignored
   * @since 1.5.0
   */
  public static void releaseRetainedWeights(final float[]... weights) {
    INSTANCE.releaseWeights(weights);
  }

  /**
   * Drops device plans that captured these arrays. CPU backends do nothing.
   *
   * @param weights backing arrays of dense weight tensors; {@code null} elements are ignored
   * @since 1.5.0
   */
  public void releaseWeights(final float[]... weights) {
  }

  /**
   * Human-readable backend label for logs and {@link VectorMath#backendInfo()}.
   *
   * @return e.g. {@code "scalar"} or {@code "Vector API Species[float, 8, S_256_BIT] (len=8)"}
   */
  public abstract String name();

  /**
   * When {@code true}, dense GEMV — prefill and one-token decode — runs as one full-range call
   * instead of CPU-sharded tiles.
   *
   * @return {@code false} for CPU backends
   * @since 1.4.0
   */
  public boolean prefersSingleShotGemv() {
    return false;
  }

  /**
   * Convolution over an NCHW picture. The default returns {@code false} and the caller keeps its
   * own loop. A device backend may run the filter, the bias, and an optional SiLU as one task.
   *
   * @param fuseSilu when {@code true}, the written picture is {@code silu(conv + bias)}
   * @return {@code true} when {@code output} holds the filtered picture
   * @since 1.5.0
   */
  public boolean conv2d(
    final float[] input, final int inputOffset,
    final float[] weight, final int weightOffset,
    final float[] bias, final int biasOffset,
    final float[] output, final int outputOffset,
    final int inChannels, final int height, final int width,
    final int outChannels, final int kernel, final int stride, final int padding, final int groups,
    final boolean fuseSilu
  ) {
    return false;
  }

  /**
   * Grouped-query attention over one query range. The default returns {@code false} and the caller
   * keeps its own loop. A device backend may run the whole range as one task and return {@code true}.
   *
   * @return {@code true} when {@code result} holds the attended values
   * @since 1.5.0
   */
  public boolean attend(
    final float[] query, final int queryOffset,
    final float[] key, final int keyOffset,
    final float[] value, final int valueOffset,
    final float[] result, final int resultOffset,
    final int queryStart, final int queryLength, final int keyIndexBase, final int keyLength,
    final int numHeads, final int numKvHeads, final int headDim,
    final float scale, final int slidingWindow,
    final boolean causal, final int[] keySlots
  ) {
    return false;
  }

  /**
   * RMSNorm over {@code rows} of width {@code last}, as one task. The default returns {@code false}
   * and the caller keeps a per-row loop.
   *
   * @return {@code true} when {@code dst} holds the normalized rows
   * @since 1.5.0
   */
  public boolean rmsNormRows(
    final float[] src, final int srcOff,
    final float[] weight, final int weightOff,
    final float eps, final boolean onePlusWeight,
    final float[] dst, final int dstOff,
    final int rows, final int last
  ) {
    return false;
  }

  /**
   * Residual add and RMSNorm over {@code rows} of width {@code last}, as one task. The default
   * returns {@code false}.
   *
   * @return {@code true} when {@code summed} and {@code normed} are written
   * @since 1.5.0
   */
  public boolean addRmsNormRows(
    final float[] left, final int leftOff,
    final float[] right, final int rightOff,
    final float[] weight, final int weightOff,
    final float eps, final boolean onePlusWeight,
    final float[] summed, final int summedOff,
    final float[] normed, final int normedOff,
    final int rows, final int last
  ) {
    return false;
  }

  /**
   * Dot product of two equal-length float slices: {@code Σ<sub>i=0..n-1</sub> a[aOff+i] * b[bOff+i]}.
   *
   * <p>Used heavily by {@link MatmulRuntime#linear} (each output channel accumulates tiled dots against
   * weight rows). The Vector implementation uses lane-wise FMA into an accumulator vector, then
   * {@code reduceLanes(ADD)}, then a scalar remainder loop.
   *
   * @param a       left-hand buffer
   * @param aOffset start index of the left slice
   * @param b       right-hand buffer
   * @param bOffset start index of the right slice
   * @param n       number of paired elements to multiply-add
   * @return the scalar sum of products
   */
  public abstract float dot(final float[] a, final int aOffset, final float[] b, final int bOffset,
                            final int n);

  protected PackedLinearKernel packedLinear(final PackedWeight weight, final String name) {
    final int type = weight.ggmlType();
    if (!GgufDequant.supportsFusedDot(type)) {
      return PackedLinearKernel.of(weight, name, weight::dequantizeRow);
    }

    final int width = weight.size(1);
    return PackedLinearKernel.of(weight, name, weight::dequantizeRow, (row, x, xOff) ->
      GgufDequant.dotRow(weight.rawPacked(), type, weight.numel(), row, width, x, xOff));
  }

  protected boolean projectPacked(
    final float[] x, final int xOffset, final MatmulRuntime.PackedRowDequant dequant,
    final float[] bias, final float[] y, final int yOffset,
    final int rows, final int in, final int out
  ) {
    return false;
  }

  public float dotQ8_0(final byte[] packed, final int offset, final int blocks,
                       final float[] x, final int xOff) {
    return GgufDequant.dotQ8_0(packed, offset, blocks, x, xOff);
  }

  public void unpackQ8_0(final byte[] packed, final int offset, final int blocks,
                         final float[] dst, final int dstOff) {
    GgufDequant.dequantizeQ8Blocks(packed, offset, blocks, dst, dstOff);
  }

  /**
   * Sum of squares over one slice: {@code Σ<sub>i=0..n-1</sub> a[offset+i]<sup>2</sup>}.
   *
   * <p>Used by RMSNorm-style normalization (energy of a hidden vector before scaling). Equivalent
   * to {@code dot(a, offset, a, offset, n)} but specialized so the Vector path can FMA a lane
   * with itself without a second load.
   *
   * @param a      buffer
   * @param offset start of the slice
   * @param n      number of elements
   * @return {@code Σ v*v} over the slice
   */
  public abstract float sumSquares(final float[] a, final int offset, final int n);

  /**
   * Elementwise {@code dst[dstOff+i] = src[srcOff+i] * scale * weight[wOff+i]} for {@code i in [0,n)}.
   *
   * <p>Despite the name, this is a <em>scaled product</em> into {@code dst}, not
   * {@code dst += …}. Typical use: RMSNorm output {@code x * (1/rms) * weight} written into a
   * destination buffer. The Vector path broadcasts {@code scale} once, then multiplies source
   * and weight lanes; a scalar tail finishes the remainder.
   *
   * @param src    input activations
   * @param srcOff start of the source slice
   * @param weight per-element scale (e.g. RMSNorm gain); same logical length {@code n}
   * @param wOff   start of the weight slice
   * @param scale  shared scalar multiplier applied to every element
   * @param dst    destination buffer (may be distinct from {@code src})
   * @param dstOff start of the destination slice
   * @param n      number of elements to write
   */
  public abstract void scaleAdd(
    final float[] src, final int srcOff, final float[] weight, final int wOff, final float scale,
    final float[] dst, final int dstOff, final int n
  );

  /**
   * Elementwise {@code dst = src * scale * (1 + weight)}.
   */
  public abstract void scaleAddOnePlus(
    final float[] src, final int srcOff, final float[] weight, final int wOff, final float scale,
    final float[] dst, final int dstOff, final int n
  );

  /**
   * GEMV panel: {@code y[o] = bias[o] + dot(x, W[o])} for {@code o} in {@code [out0, out1)}.
   * Weight layout is {@code [out, in]} with row stride {@code in}. {@code bias} may be {@code null}.
   */
  public abstract void gemv(
    final float[] x, final int xOff,
    final float[] w, final int wOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int in, final int out0, final int out1
  );

  /**
   * Batched GEMV. Row {@code r} reads {@code x[xOff + r * in ..)} and writes
   * {@code y[yOff + r * rowStride + o]} for {@code o} in {@code [out0, out1)}.
   *
   * @since 1.5.0
   */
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
    for (; o + 8 <= out1; o += 8) {
      int rowX = xOff;
      int rowY = yOff;
      for (int r = 0; r < rows; r++) {
        this.gemv(x, rowX, w, wOff, bias, y, rowY, in, o, o + 8);
        rowX += in;
        rowY += rowStride;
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

  public abstract void add(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  );

  public abstract void mul(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  );

  public abstract void scale(
    final float[] src, final int srcOff, final float factor,
    final float[] dst, final int dstOff, final int n
  );

  /**
   * {@code dst[i] += alpha * src[i]}.
   */
  public abstract void axpy(
    final float[] dst, final int dstOff, final float alpha,
    final float[] src, final int srcOff, final int n
  );

  /**
   * Writes {@code dst = a + b} and returns {@code Σ dst[i]²}.
   */
  public abstract float addSumSquares(
    final float[] a, final int aOff, final float[] b, final int bOff,
    final float[] dst, final int dstOff, final int n
  );

  public abstract void siluMul(
    final float[] gate, final int gateOff, final float[] up, final int upOff,
    final float[] dst, final int dstOff, final int n
  );

  public abstract void geluTanh(
    final float[] src, final int srcOff, final float[] dst, final int dstOff, final int n
  );

  public abstract void geluTanhMul(
    final float[] gate, final int gateOff, final float[] up, final int upOff,
    final float[] dst, final int dstOff, final int n
  );

  public abstract void tanhSoftcap(
    final float[] src, final int srcOff, final float cap,
    final float[] dst, final int dstOff, final int n
  );

  public void sigmoidMul(
    final float[] values, final int valOff, final float[] gate, final int gateOff,
    final float[] dst, final int dstOff, final int n
  ) {
    for (int i = 0; i < n; i++) {
      float g = gate[gateOff + i];
      dst[dstOff + i] = values[valOff + i] / (1.0f + (float) Math.exp(-g));
    }
  }

  public void layerNormRow(
    final float[] src, final int srcOff,
    final float[] weight, final int wOff,
    final float[] bias, final int bOff,
    final float eps,
    final float[] dst, final int dstOff,
    final int n
  ) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
      sum += src[srcOff + i];
    }
    float mean = (float) (sum / n);
    double var = 0.0;
    for (int i = 0; i < n; i++) {
      float d = src[srcOff + i] - mean;
      var += (double) d * d;
    }
    float inv = (float) (1.0 / Math.sqrt(var / n + eps));
    for (int i = 0; i < n; i++) {
      dst[dstOff + i] = (src[srcOff + i] - mean) * inv * weight[wOff + i] + bias[bOff + i];
    }
  }

  public void softmaxRow(
    final float[] src, final int srcOff,
    final float[] dst, final int dstOff,
    final int n
  ) {
    float max = Float.NEGATIVE_INFINITY;
    for (int i = 0; i < n; i++) {
      float v = src[srcOff + i];
      if (v > max) {
        max = v;
      }
    }
    if (max == Float.NEGATIVE_INFINITY) {
      java.util.Arrays.fill(dst, dstOff, dstOff + n, 0f);
      return;
    }
    float sum = 0f;
    for (int i = 0; i < n; i++) {
      float e = (float) Math.exp(src[srcOff + i] - max);
      dst[dstOff + i] = e;
      sum += e;
    }
    float inv = sum == 0f ? 0f : 1.0f / sum;
    for (int i = 0; i < n; i++) {
      dst[dstOff + i] *= inv;
    }
  }

  public void ropePair(
    final float[] in, final int inOff,
    final float[] cosSin, final int cBase,
    final float[] out, final int outOff,
    final int pairs
  ) {
    for (int i = 0; i < pairs; i++) {
      float x1 = in[inOff + i];
      float x2 = in[inOff + pairs + i];
      float cos = cosSin[cBase + i];
      float sin = cosSin[cBase + pairs + i];
      out[outOff + i] = x1 * cos - x2 * sin;
      out[outOff + pairs + i] = x2 * cos + x1 * sin;
    }
  }

  public void scaleAndAxpy(
    final float[] state, final int stateOff,
    final float decayScale, final float keyVal,
    final float[] predicted, final int predOff,
    final int n
  ) {
    for (int i = 0; i < n; i++) {
      float decayed = state[stateOff + i] * decayScale;
      state[stateOff + i] = decayed;
      predicted[predOff + i] += decayed * keyVal;
    }
  }

  public void rank1UpdateAndReadout(
    final float[] state, final int stateOff,
    final float keyVal, final float[] delta, final int deltaOff,
    final float queryVal, final float[] out, final int outOff,
    final int n
  ) {
    for (int i = 0; i < n; i++) {
      float updated = state[stateOff + i] + keyVal * delta[deltaOff + i];
      state[stateOff + i] = updated;
      out[outOff + i] += updated * queryVal;
    }
  }
}
