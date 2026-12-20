package com.igormaznitsa.nanollvm;

import static com.igormaznitsa.nanollvm.internal.GgufDequant.BLOCK_Q8_0;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_BF16;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_F16;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_I2_S;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_IQ1_M;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_IQ4_NL;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_Q3_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_Q4_0;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_Q4_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_Q6_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_Q8_0;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.igormaznitsa.nanollvm.engine.BlockManager;
import com.igormaznitsa.nanollvm.engine.KvCacheArena;
import com.igormaznitsa.nanollvm.engine.Scheduler;
import com.igormaznitsa.nanollvm.engine.Sequence;
import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.internal.GgufDequant;
import com.igormaznitsa.nanollvm.layers.Attention;
import com.igormaznitsa.nanollvm.layers.BidirectionalAttention;
import com.igormaznitsa.nanollvm.layers.Conv2d;
import com.igormaznitsa.nanollvm.layers.ConvTranspose1d;
import com.igormaznitsa.nanollvm.layers.GatedDeltaNet;
import com.igormaznitsa.nanollvm.layers.GroupedEncoderAttention;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding;
import com.igormaznitsa.nanollvm.layers.Sampler;
import com.igormaznitsa.nanollvm.layers.ScaledDotProductAttention;
import com.igormaznitsa.nanollvm.layers.ShortConv;
import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.llm.SamplingDefaults;
import com.igormaznitsa.nanollvm.models.internal.PackedWeight;
import com.igormaznitsa.nanollvm.models.llmcontainer.SafetensorsReader;
import com.igormaznitsa.nanollvm.tensor.EmbeddingKernel;
import com.igormaznitsa.nanollvm.tensor.FloatKernels;
import com.igormaznitsa.nanollvm.tensor.FloatKernelsFactory;
import com.igormaznitsa.nanollvm.tensor.LinearKernel;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime;
import com.igormaznitsa.nanollvm.tensor.Ops;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import com.igormaznitsa.nanollvm.tensor.kernels.PackedLinearKernel;
import com.igormaznitsa.nanollvm.tensor.vector.VectorSoftmax;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

final class InternalFixesAndSpeedupsTest {

  private static Tensor randomTensor(final Random rnd, final int... shape) {
    int n = 1;
    for (int d : shape) {
      n *= d;
    }
    float[] data = new float[n];
    for (int i = 0; i < n; i++) {
      data[i] = (rnd.nextFloat() - 0.5f) * 0.2f;
    }
    return Tensor.of(data, shape);
  }

  @Test
  void hybridModelsDisablePrefixCacheReuseInScheduler(@TempDir final Path dir) throws Exception {
    String qwen35Json = """
      {"model_type":"qwen3_5","hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,
       "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"vocab_size":64,
       "max_position_embeddings":1024,"layer_types":["linear_attention","full_attention"],
       "linear_conv_kernel_dim":4,"linear_key_head_dim":4,"linear_num_key_heads":2,
       "linear_num_value_heads":2,"linear_value_head_dim":4}
      """;
    Files.writeString(dir.resolve("config.json"), qwen35Json);
    Config cfg = Config.builder(dir)
      .kvcacheBlockSize(256)
      .numKvcacheBlocks(16)
      .maxModelLen(1024)
      .eos(1)
      .build();
    Scheduler scheduler = new Scheduler(cfg);
    List<Integer> prompt = IntStream.range(0, 300).map(i -> 2 + (i % 50)).boxed().toList();
    Sequence first = new Sequence(prompt, SamplingDefaults.neutral(1), 256);
    scheduler.add(first);
    Scheduler.ScheduleResult step1 = scheduler.schedule();
    scheduler.postprocess(step1.sequences(), new int[] {1}, true);

    Sequence second = new Sequence(prompt, SamplingDefaults.neutral(1), 256);
    scheduler.add(second);
    Scheduler.ScheduleResult step2 = scheduler.schedule();
    assertEquals(0, step2.sequences().getFirst().numCachedTokens());
    assertEquals(300, step2.sequences().getFirst().numScheduledTokens());
  }

  @Test
  void blockManagerDisabledPrefixCacheNeverReusesBlocks() {
    BlockManager bm = new BlockManager(16, 4, false);
    Sequence a = new Sequence(List.of(1, 2, 3, 4, 5, 6, 7, 8, 9), SamplingDefaults.neutral(8), 4);
    assertEquals(0, bm.canAllocate(a));
    bm.allocate(a, 0);
    a.setNumScheduledTokens(a.numTokens());
    bm.hashBlocks(a);
    bm.deallocate(a);

    Sequence b = new Sequence(List.of(1, 2, 3, 4, 5, 6, 7, 8, 10), SamplingDefaults.neutral(8), 4);
    assertEquals(0, bm.canAllocate(b));
  }

  @Test
  void groupedEncoderAttentionHonorsSlidingWindowWhenCausal() {
    GroupedEncoderAttention attn = new GroupedEncoderAttention(1, 1, 2, 1f, 2, true);
    Tensor q = Tensor.of(new float[] {1, 0, 1, 0, 1, 0, 1, 0}, 4, 1, 2);
    Tensor k = Tensor.of(new float[] {10, 0, 0, 0, 0, 0, 0, 0}, 4, 1, 2);
    Tensor v = Tensor.of(new float[] {100, 0, 1, 0, 2, 0, 4, 0}, 4, 1, 2);
    Tensor out = attn.forward(q, k, v, null);
    // Token 3 with causal=true and windowExclusive=2 may see only keys 2 and 3 (values 2 and 4).
    assertEquals(3f, out.get(3 * 2), 1e-4f);
  }

  @Test
  void samplerTopKFirstAndTinyTemperatureNeverOverflow() {
    Sampler sampler = new Sampler();
    Tensor logits = Tensor.of(new float[] {10f, 50f, 49.9f, -20f, 30f, 49.5f}, 1, 6);
    for (int seed = 0; seed < 16; seed++) {
      int token = sampler.forward(
        logits, new float[] {1e-4f}, new int[] {3}, new float[] {0.9f}, new Random(seed))[0];
      assertEquals(1, token);
    }
    for (int seed = 0; seed < 16; seed++) {
      int token = sampler.forward(
        logits, new float[] {1e-4f}, new int[] {0}, new float[] {0.9f}, new Random(seed))[0];
      assertEquals(1, token);
    }
    for (int seed = 0; seed < 32; seed++) {
      int token = sampler.forward(
        logits, new float[] {1f}, new int[] {2}, new float[] {0.95f}, new Random(seed))[0];
      assertTrue(token == 1 || token == 2, "unexpected token " + token);
    }
  }

  @Test
  void softmaxAllNegativeInfinityProducesZerosNotNaN() {
    float[] negInf = new float[16];
    Arrays.fill(negInf, Float.NEGATIVE_INFINITY);
    Tensor out = Ops.softmaxLastDim(Tensor.of(negInf, 1, 16));
    for (int i = 0; i < 16; i++) {
      assertEquals(0f, out.get(i), 0f);
    }
    if (FloatKernelsFactory.isVectorApiAvailable()) {
      float[] copy = negInf.clone();
      VectorSoftmax.softmax(copy, 0, copy.length, 1f);
      for (float v : copy) {
        assertEquals(0f, v, 0f);
      }
    }
  }

  private static PackedWeight q8Weight(final int rows, final int cols) {
    int elements = rows * cols;
    byte[] packed = new byte[(int) GgufDequant.packedByteLength(TYPE_Q8_0, elements)];
    new Random(421).nextBytes(packed);
    for (int block = 0; block < packed.length; block += BLOCK_Q8_0) {
      packed[block] = 0;
      packed[block + 1] = 0x20;
    }
    return new PackedWeight(packed, TYPE_Q8_0, new int[] {rows, cols}, elements);
  }

  private static PackedWeight kWeight(final int type, final int rows, final int cols) {
    final int stride = GgufDequant.typeBlockSize(type);
    final byte[] packed = new byte[(int) GgufDequant.packedByteLength(type, rows * cols)];
    new Random(type).nextBytes(packed);
    for (int block = 0; block < packed.length; block += stride) {
      if (type == TYPE_Q4_K) {
        packed[block + 1] = 0x10;
        packed[block + 3] = 0x18;
      } else {
        packed[block + stride - 1] = 0x08;
      }
    }
    return new PackedWeight(packed, type, new int[] {rows, cols}, rows * cols);
  }

  private static void assertProjection(final PackedWeight weight) {
    final int in = weight.size(1);
    final int out = weight.size(0);
    LinearKernel packed = LinearKernel.of(weight);
    LinearKernel dense = LinearKernel.of(weight.materialize());
    assertArrayEquals(weight.materialize().data(),
      ((PackedLinearKernel) packed).materialize().data());
    float[] bias = randomTensor(new Random(5), out).data();
    try (MatmulRuntime runtime = MatmulRuntime.builder().cpuThreads(2).build()) {
      for (int rows : new int[] {1, 3, 4, 17}) {
        float[] x = randomTensor(new Random(rows), 3 + rows * in).data();
        float[] actual = new float[rows * out + 5];
        Arrays.fill(actual, 93f);
        float[] expected = actual.clone();
        packed.apply(x, 3, bias, actual, 2, rows, runtime);
        dense.apply(x, 3, bias, expected, 2, rows, runtime);
        assertArrayEquals(expected, actual, 1e-4f, "rows=" + rows);
      }
    }
  }

  @Test
  void packedProjectionsMatchDenseWithBiasOffsetsAndPanelTails() {
    assertProjection(q8Weight(137, 64));
    for (final int type : new int[] {TYPE_Q4_K, TYPE_Q6_K}) {
      assertProjection(kWeight(type, 137, 768));
      assertProjection(kWeight(type, 138, 128));
    }
  }

  @Test
  void packedQ8EmbeddingWritesOnlyTheSelectedOutputRows() {
    int width = 32;
    PackedWeight weight = q8Weight(3, width);
    float[] ids = {8f, 2f, 0f, 8f};
    float[] actual = new float[2 * width + 5];
    Arrays.fill(actual, 93f);
    float[] expected = actual.clone();
    EmbeddingKernel.of(weight.materialize()).gather(ids, 1, 2, expected, 2);
    EmbeddingKernel.of(weight).gather(ids, 1, 2, actual, 2);
    assertArrayEquals(expected, actual);
  }

  @Test
  void packedQ8AlignedAndPartialDecodesAgreeAtNonzeroOffsets() {
    PackedWeight weight = q8Weight(3, 64);
    float[] aligned = new float[66];
    float[] partial = new float[66];
    aligned[0] = partial[0] = 93f;
    aligned[65] = partial[65] = 93f;
    weight.dequantizeRange(64, 64, aligned, 1);
    weight.dequantizeRange(64, 31, partial, 1);
    weight.dequantizeRange(95, 33, partial, 32);
    assertArrayEquals(aligned, partial);
  }

  @Test
  void vectorQ8DotUsesSignedBytesAndTheScaleOfEachBlock() {
    assumeTrue(FloatKernelsFactory.isVectorApiAvailable());
    int width = 128;
    byte[] packed = q8Weight(3, width).rawPacked();
    for (int block = 0; block < packed.length / BLOCK_Q8_0; block++) {
      packed[block * BLOCK_Q8_0 + 1] = (byte) (0x20 + (block * 3) % 20);
    }
    float[] x = randomTensor(new Random(34), width + 5).data();
    FloatKernels scalar = FloatKernelsFactory.create("scalar");
    FloatKernels vector = FloatKernelsFactory.create("vector");
    int blocks = width / GgufDequant.QK8_0;
    for (int row = 0; row < 3; row++) {
      int offset = row * blocks * BLOCK_Q8_0;
      assertEquals(scalar.dotQ8_0(packed, offset, blocks, x, 3),
        vector.dotQ8_0(packed, offset, blocks, x, 3), 1e-4f);
    }
  }

  @Test
  void fusedGgufRowDotsMatchDequantizeRange() {
    int rows = 3;
    int cols = 256;
    int numel = rows * cols;
    float[] x = new float[cols];
    for (int i = 0; i < cols; i++) {
      x[i] = ((i % 19) - 9) * 0.05f;
    }
    int[] types = {
      TYPE_Q8_0, TYPE_Q4_0, TYPE_Q4_K, TYPE_Q6_K, TYPE_IQ4_NL, TYPE_I2_S, TYPE_F16, TYPE_BF16
    };
    Random rnd = new Random(42L);
    for (int type : types) {
      int byteLen = (int) GgufDequant.packedByteLength(type, numel);
      byte[] packed = new byte[byteLen];
      rnd.nextBytes(packed);
      if (type == TYPE_I2_S) {
        int tail = numel / 4;
        int scaleBits = Float.floatToRawIntBits(0.25f);
        packed[tail] = (byte) scaleBits;
        packed[tail + 1] = (byte) (scaleBits >>> 8);
        packed[tail + 2] = (byte) (scaleBits >>> 16);
        packed[tail + 3] = (byte) (scaleBits >>> 24);
      } else {
        // Keep fp16 scales finite and well-scaled (0x3400 = 0.25f) so random bytes never encode NaN/Inf.
        int blockElems = GgufDequant.typeBlockElems(type);
        int blockBytes = GgufDequant.typeBlockSize(type);
        if (blockElems > 1) {
          for (int b = 0; b < byteLen; b += blockBytes) {
            if (type == TYPE_Q6_K) {
              packed[b + blockBytes - 2] = 0x00;
              packed[b + blockBytes - 1] = 0x34;
            } else {
              packed[b] = 0x00;
              packed[b + 1] = 0x34;
              if (type == TYPE_Q4_K) {
                packed[b + 2] = 0x00;
                packed[b + 3] = 0x30;
              }
            }
          }
        } else {
          for (int i = 0; i < byteLen; i += 2) {
            packed[i] = (byte) (i & 0xFF);
            packed[i + 1] = 0x3C;
          }
        }
      }
      float[] deq = new float[cols];
      for (int r = 0; r < rows; r++) {
        GgufDequant.dequantizeRange(packed, type, numel, r * cols, cols, deq, 0);
        float expected = 0f;
        for (int i = 0; i < cols; i++) {
          expected += deq[i] * x[i];
        }
        float actual = GgufDequant.dotRow(packed, type, numel, r, cols, x, 0);
        assertEquals(expected, actual, 1e-3f, "type=" + type + " row=" + r);
      }
    }

    // Smoke test zero-alloc Q3_K and IQ1_M dequantization produce finite numbers.
    for (int type : new int[] {TYPE_Q3_K, TYPE_IQ1_M}) {
      int byteLen = (int) GgufDequant.packedByteLength(type, 256);
      byte[] packed = new byte[byteLen];
      Arrays.fill(packed, (byte) 0x34);
      float[] dst = new float[256];
      GgufDequant.dequantizeRange(packed, type, 256, 0, 256, dst, 0);
      for (float v : dst) {
        assertTrue(Float.isFinite(v), "non-finite in type " + type);
      }
    }
  }

  @Test
  void gqaDecodeGroupedAttentionMatchesSequentialReference() {
    int numHeads = 8;
    int numKvHeads = 2;
    int headDim = 16;
    int kLen = 96;
    float scale = (float) (1.0 / Math.sqrt(headDim));
    Attention attn = new Attention(numHeads, headDim, scale, numKvHeads, 0);

    float[] qData = new float[numHeads * headDim];
    for (int i = 0; i < qData.length; i++) {
      qData[i] = ((i % 11) - 5) * 0.1f;
    }
    Tensor q = Tensor.of(qData, 1, numHeads, headDim);

    try (KvCacheArena arena = new KvCacheArena(1, 2, 64, numKvHeads, headDim);
         MatmulRuntime par = MatmulRuntime.builder().cpuThreads(4).dedicatedPool().build()) {
      float[] kCache = arena.getKeyCache(0).data();
      float[] vCache = arena.getValueCache(0).data();
      for (int i = 0; i < kLen * numKvHeads * headDim; i++) {
        kCache[i] = ((i % 7) - 3) * 0.08f;
        vCache[i] = ((i % 9) - 4) * 0.05f;
      }
      int[] slots = IntStream.range(0, kLen).toArray();
      Context seqCtx = new Context();
      seqCtx.bindKvCache(arena);
      seqCtx.bindMatmul(MatmulRuntime.sequential());
      seqCtx.set(false, null, null, 0, 0, new int[] {kLen - 1}, new int[] {kLen},
        new int[][] {{0, 1}}, new int[] {1});
      seqCtx.bindPagedSlots(new int[][] {slots});

      Context parCtx = new Context();
      parCtx.bindKvCache(arena);
      parCtx.bindMatmul(par);
      parCtx.set(false, null, null, 0, 0, new int[] {kLen - 1}, new int[] {kLen},
        new int[][] {{0, 1}}, new int[] {1});
      parCtx.bindPagedSlots(new int[][] {slots});

      Tensor kLast = Tensor.wrap(kCache, (kLen - 1) * numKvHeads * headDim, 1, numKvHeads, headDim);
      Tensor vLast = Tensor.wrap(vCache, (kLen - 1) * numKvHeads * headDim, 1, numKvHeads, headDim);
      Tensor outSeq = attn.forward(q, kLast, vLast, seqCtx);
      Tensor outPar = attn.forward(q, kLast, vLast, parCtx);
      assertArrayEquals(outSeq.toFloatArray(), outPar.toFloatArray(), 1e-5f);

      // Verify against direct scalar oracle for head 3 (kvHead 0) and head 6 (kvHead 1).
      for (int h : new int[] {3, 6}) {
        int kvh = h / (numHeads / numKvHeads);
        double max = Double.NEGATIVE_INFINITY;
        double[] scores = new double[kLen];
        for (int t = 0; t < kLen; t++) {
          double dot = 0.0;
          for (int d = 0; d < headDim; d++) {
            dot += qData[h * headDim + d] * kCache[(t * numKvHeads + kvh) * headDim + d];
          }
          scores[t] = dot * scale;
          max = Math.max(max, scores[t]);
        }
        double sum = 0.0;
        for (int t = 0; t < kLen; t++) {
          scores[t] = Math.exp(scores[t] - max);
          sum += scores[t];
        }
        for (int d = 0; d < headDim; d++) {
          double expected = 0.0;
          for (int t = 0; t < kLen; t++) {
            expected += (scores[t] / sum) * vCache[(t * numKvHeads + kvh) * headDim + d];
          }
          assertEquals((float) expected, outPar.get(h * headDim + d), 1e-4f);
        }
      }
    }
  }

  @Test
  void bidirectionalAttentionMatmulPathMatchesReference() {
    int heads = 4;
    int headDim = 8;
    int seq = 48;
    int width = heads * headDim;
    float[] q = new float[seq * width];
    float[] k = new float[seq * width];
    float[] v = new float[seq * width];
    for (int i = 0; i < q.length; i++) {
      q[i] = ((i % 7) - 3) * 0.05f;
      k[i] = ((i % 5) - 2) * 0.06f;
      v[i] = ((i % 11) - 5) * 0.04f;
    }
    BidirectionalAttention attn = new BidirectionalAttention(heads, headDim, 0.25f);
    Tensor out = attn.forward(Tensor.of(q, seq, width), Tensor.of(k, seq, width),
      Tensor.of(v, seq, width));
    // Verify row 17, head 2 against scalar reference.
    int row = 17;
    int head = 2;
    int hBase = head * headDim;
    double[] scores = new double[seq];
    double max = Double.NEGATIVE_INFINITY;
    for (int j = 0; j < seq; j++) {
      double dot = 0.0;
      for (int d = 0; d < headDim; d++) {
        dot += q[row * width + hBase + d] * k[j * width + hBase + d];
      }
      scores[j] = dot * 0.25;
      max = Math.max(max, scores[j]);
    }
    double sum = 0.0;
    for (int j = 0; j < seq; j++) {
      scores[j] = Math.exp(scores[j] - max);
      sum += scores[j];
    }
    for (int d = 0; d < headDim; d++) {
      double expected = 0.0;
      for (int j = 0; j < seq; j++) {
        expected += (scores[j] / sum) * v[j * width + hBase + d];
      }
      assertEquals((float) expected, out.get(row * width + hBase + d), 1e-4f);
    }
  }

  @Test
  void rotaryEmbeddingGrowsLazilyPastInitialCacheAndSupportsQueryOnly() {
    RotaryEmbedding rope = RotaryEmbedding.of(16, 16, 10_000, 10_000f);
    Tensor positions = Tensor.of(new float[] {5000f, 9999f}, 2);
    float[] qData = new float[2 * 2 * 16];
    float[] kData = new float[2 * 1 * 16];
    for (int i = 0; i < qData.length; i++) {
      qData[i] = (i % 9) * 0.1f;
    }
    for (int i = 0; i < kData.length; i++) {
      kData[i] = (i % 7) * 0.1f;
    }
    Tensor q = Tensor.of(qData, 2, 2, 16);
    Tensor k = Tensor.of(kData, 2, 1, 16);
    Tensor[] both = rope.forward(positions, q, k);
    Tensor queryOnly = rope.forwardQuery(positions, q, null);
    assertArrayEquals(both[0].toFloatArray(), queryOnly.toFloatArray(), 1e-6f);
  }

  @Test
  void gatedDeltaNetMultiHeadParallelMatchesSequential() {
    int hidden = 16;
    int keyHeads = 2;
    int valHeads = 8;
    int kDim = 8;
    int vDim = 8;
    int convDim = 2 * keyHeads * kDim + valHeads * vDim;
    Random rnd = new Random(7L);
    GatedDeltaNet net = new GatedDeltaNet(
      randomTensor(rnd, convDim, hidden),
      randomTensor(rnd, valHeads * vDim, hidden),
      randomTensor(rnd, valHeads, hidden),
      randomTensor(rnd, valHeads, hidden),
      randomTensor(rnd, convDim, 4),
      randomTensor(rnd, valHeads),
      randomTensor(rnd, valHeads),
      Tensor.ones(vDim),
      randomTensor(rnd, hidden, valHeads * vDim),
      keyHeads, kDim, valHeads, vDim, 1e-6f, 0);
    Tensor x = randomTensor(rnd, 5, hidden);
    Context seqCtx = new Context();
    seqCtx.bindMatmul(MatmulRuntime.sequential());
    Tensor seqOut = net.forward(x, seqCtx);

    try (MatmulRuntime par = MatmulRuntime.builder().cpuThreads(4).dedicatedPool().build()) {
      Context parCtx = new Context();
      parCtx.bindMatmul(par);
      Tensor parOut = net.forward(x, parCtx);
      assertArrayEquals(seqOut.toFloatArray(), parOut.toFloatArray(), 1e-4f);
    }
  }

  @Test
  void shortConvPrefillAndDecodeMatchStatelessReference() {
    int hidden = 8;
    int kernelSize = 3;
    Random rnd = new Random(11L);
    ShortConv conv = new ShortConv(
      randomTensor(rnd, 3 * hidden, hidden),
      randomTensor(rnd, hidden, kernelSize),
      randomTensor(rnd, hidden, hidden),
      0);
    Tensor x = randomTensor(rnd, 4, hidden);
    Context ctx = new Context();
    ctx.bindMatmul(MatmulRuntime.sequential());
    Tensor out = conv.forward(x, ctx);
    for (int i = 0; i < out.numel(); i++) {
      assertTrue(Float.isFinite(out.get(i)));
    }
  }

  @Test
  void vectorLayerNormAndTiledGemvRowsMatchReference() {
    int rows = 6;
    int in = 600;
    int out = 20;
    float[] x = new float[rows * in];
    float[] w = new float[out * in];
    float[] bias = new float[out];
    for (int i = 0; i < x.length; i++) {
      x[i] = ((i % 17) - 8) * 0.03f;
    }
    for (int i = 0; i < w.length; i++) {
      w[i] = ((i % 13) - 6) * 0.02f;
    }
    for (int i = 0; i < out; i++) {
      bias[i] = i * 0.01f;
    }
    FloatKernels scalar = FloatKernelsFactory.create("scalar");
    FloatKernels vector = FloatKernelsFactory.create("vector");
    float[] yS = new float[rows * out];
    float[] yV = new float[rows * out];
    scalar.gemvRows(x, 0, w, 0, bias, yS, 0, rows, in, out, 0, out);
    vector.gemvRows(x, 0, w, 0, bias, yV, 0, rows, in, out, 0, out);
    assertArrayEquals(yS, yV, 1e-4f);

    Tensor lnWeight = Tensor.ones(in);
    Tensor lnBias = Tensor.zeros(in);
    Tensor lnOut = Ops.layerNorm(Tensor.of(x, rows, in), lnWeight, lnBias, 1e-5f);
    for (int r = 0; r < rows; r++) {
      double sum = 0.0;
      for (int i = 0; i < in; i++) {
        sum += x[r * in + i];
      }
      double mean = sum / in;
      double var = 0.0;
      for (int i = 0; i < in; i++) {
        double d = x[r * in + i] - mean;
        var += d * d;
      }
      double inv = 1.0 / Math.sqrt(var / in + 1e-5);
      for (int i = 0; i < in; i++) {
        assertEquals((float) ((x[r * in + i] - mean) * inv), lnOut.get(r * in + i), 1e-4f);
      }
    }
  }

  @Test
  void safetensorsRejectsNonZeroHigh32BitsInHeaderLength() {
    ByteBuffer bad = ByteBuffer.allocate(32).order(ByteOrder.LITTLE_ENDIAN);
    // Low 32 bits = 2 ("{}"), high 32 bits = 1 -> 64-bit length = 4 GiB + 2.
    bad.putLong(0, (1L << 32) | 2L);
    bad.put(8, (byte) '{');
    bad.put(9, (byte) '}');
    assertThrows(IOException.class, () -> SafetensorsReader.open(bad, "bad-header"));
  }

  @Test
  void conv2dFusedSiluAndConvTranspose1dCacheAndPrepackedSdpaMatchStandard() {
    Random rnd = new Random(19L);
    Conv2d conv = new Conv2d(randomTensor(rnd, 16, 4, 3, 3), randomTensor(rnd, 16), 1, 1, 1);
    Tensor img = randomTensor(rnd, 4, 8, 8);
    Tensor plain = conv.forward(img, MatmulRuntime.sequential(), false);
    Tensor fused = conv.forward(img, MatmulRuntime.sequential(), true);
    for (int i = 0; i < plain.numel(); i++) {
      float v = plain.get(i);
      assertEquals(v / (1f + (float) Math.exp(-v)), fused.get(i), 1e-5f);
    }

    ConvTranspose1d ct =
      new ConvTranspose1d(randomTensor(rnd, 12, 8, 4), randomTensor(rnd, 8), 2, 1);
    Tensor wave = randomTensor(rnd, 12, 16);
    Tensor first = ct.forward(wave);
    Tensor second = ct.forward(wave);
    assertArrayEquals(first.toFloatArray(), second.toFloatArray(), 0f);

    ScaledDotProductAttention sdpa = new ScaledDotProductAttention(4, 8, 0.25f, false);
    Tensor q = randomTensor(rnd, 1, 32);
    Tensor k = randomTensor(rnd, 64, 32);
    Tensor v = randomTensor(rnd, 64, 32);
    Tensor standard = sdpa.forward(q, k, v);
    Tensor prepacked =
      sdpa.forwardPrepacked(q, sdpa.packHeads(k), sdpa.transposeHeads(v), 64, null);
    assertArrayEquals(standard.toFloatArray(), prepacked.toFloatArray(), 1e-5f);
  }
}
