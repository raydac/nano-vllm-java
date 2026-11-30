package com.igormaznitsa.nanollvm.models.internal;

import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.embedding;
import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.linearRow;
import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.ropeTheta;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ARCH_BITNET_EMBEDDING;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GGUF_OUTPUT_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GGUF_TOKEN_EMBD;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ggufBlk;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.beginLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.bind;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.endLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.releaseUnless;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.unbind;
import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.layers.GroupedEncoderAttention;
import com.igormaznitsa.nanollvm.layers.Norms.RMSNorm;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding.Tables;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding;
import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.tensor.ActivationWorkspace;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime;
import com.igormaznitsa.nanollvm.tensor.Ops;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Causal Qwen3-backbone BitNet embedding encoder. Each projection has its own input RMSNorm and
 * int8 activation quant. The sentence vector is the last token after the final norm, L2-normalized.
 *
 * @since 1.6.0
 */
public final class BitNetForEmbedding implements EmbeddingEncoder {

  private final Config.HfConfig config;
  private final VocabParallelEmbedding embedTokens;
  private final List<DecoderLayer> layers;
  private final RMSNorm norm;
  private final int embeddingDim;

  public BitNetForEmbedding(final Config.HfConfig config, final WeightBag weights) {
    requireNonNull(config, "config");
    requireNonNull(weights, "weights");
    if (!"silu".equals(config.effectiveActivation())) {
      throw new IllegalArgumentException(
        "bitnet embedding expects silu, got " + config.effectiveActivation());
    }
    Tables ropes = new Tables();
    this.config = config;
    this.embedTokens = embedding(weights, GGUF_TOKEN_EMBD);
    this.layers = IntStream.range(0, config.numHiddenLayers())
      .mapToObj(i -> new DecoderLayer(config, weights, i, ropes))
      .toList();
    this.norm = new RMSNorm(weights.require(GGUF_OUTPUT_NORM), config.rmsNormEps());
    this.embeddingDim = config.hiddenSize();
  }

  private static Tensor ids(final int[] tokenIds) {
    float[] data = new float[tokenIds.length];
    for (int i = 0; i < tokenIds.length; i++) {
      data[i] = tokenIds[i];
    }
    return Tensor.of(data, tokenIds.length);
  }

  private static Tensor positions(final int length) {
    float[] data = new float[length];
    for (int i = 0; i < length; i++) {
      data[i] = i;
    }
    return Tensor.of(data, length);
  }

  private static float[] lastToken(final Tensor hidden) {
    int width = hidden.size(1);
    float[] row = new float[width];
    System.arraycopy(hidden.data(), hidden.offset() + (hidden.size(0) - 1) * width, row, 0, width);
    return row;
  }

  private static float[] l2Normalize(final float[] vector) {
    double sumSq = 0.0;
    for (float value : vector) {
      sumSq += (double) value * value;
    }
    float inv = (float) (1.0 / Math.sqrt(Math.max(sumSq, 1e-12)));
    float[] out = new float[vector.length];
    for (int i = 0; i < vector.length; i++) {
      out[i] = vector[i] * inv;
    }
    return out;
  }

  private static BitLinear projection(
    final WeightBag weights,
    final String weight,
    final String norm,
    final float eps
  ) {
    return new BitLinear(linearRow(weights, weight), new RMSNorm(weights.require(norm), eps));
  }

  @Override
  public String architectureName() {
    return ARCH_BITNET_EMBEDDING;
  }

  @Override
  public int embeddingDim() {
    return this.embeddingDim;
  }

  @Override
  public float[] encode(final int[] tokenIds, final MatmulRuntime runtime) {
    requireNonNull(tokenIds, "tokenIds");
    if (tokenIds.length == 0) {
      throw new IllegalArgumentException("tokenIds must not be empty");
    }
    if (tokenIds.length > this.config.maxPositionEmbeddings()) {
      throw new IllegalArgumentException(
        "sequence length %d exceeds max position %d"
          .formatted(tokenIds.length, this.config.maxPositionEmbeddings()));
    }
    Context context = new Context();
    context.bindMatmul(runtime == null ? MatmulRuntime.sequential() : runtime);
    bind(new ActivationWorkspace());
    try {
      return l2Normalize(lastToken(this.forwardTokens(tokenIds, context)));
    } finally {
      unbind();
    }
  }

  private Tensor forwardTokens(final int[] tokenIds, final Context context) {
    beginLayer();
    Tensor hidden = this.embedTokens.forward(ids(tokenIds), context);
    Tensor positions = positions(tokenIds.length);
    for (DecoderLayer decoderLayer : this.layers) {
      Tensor next = decoderLayer.forward(positions, hidden, context);
      endLayer(next);
      releaseUnless(hidden, next);
      hidden = next;
      beginLayer();
    }
    Tensor normed = this.norm.forward(hidden);
    endLayer(normed);
    releaseUnless(hidden, normed);
    return normed;
  }

  private record DecoderLayer(AttentionBlock selfAttn, MlpBlock mlp, RMSNorm inputLayernorm,
                              RMSNorm postAttentionLayernorm) {
    DecoderLayer(final Config.HfConfig config, final WeightBag weights, final int layerIndex,
                 final Tables ropes) {
      this(assemble(config, weights, layerIndex, ropes));
    }

    private DecoderLayer(final DecoderLayer assembled) {
      this(
        assembled.selfAttn, assembled.mlp,
        assembled.inputLayernorm, assembled.postAttentionLayernorm);
    }

    private static DecoderLayer assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex,
      final Tables ropes
    ) {
      String blk = ggufBlk(layerIndex);
      return new DecoderLayer(
        new AttentionBlock(config, weights, layerIndex, ropes),
        new MlpBlock(config, weights, layerIndex),
        new RMSNorm(weights.require(blk + "attn_norm.weight"), config.rmsNormEps()),
        new RMSNorm(weights.require(blk + "ffn_norm.weight"), config.rmsNormEps()));
    }

    Tensor forward(final Tensor positions, final Tensor hidden, final Context context) {
      Tensor attended = this.selfAttn.forward(
        positions, this.inputLayernorm.forward(hidden), context);
      Tensor mid = Ops.add(hidden, attended);
      return Ops.add(mid, this.mlp.forward(this.postAttentionLayernorm.forward(mid), context));
    }
  }

  private record AttentionBlock(
    BitLinear query,
    BitLinear key,
    BitLinear value,
    BitLinear output,
    RMSNorm queryNorm,
    RMSNorm keyNorm,
    RotaryEmbedding rotaryEmb,
    GroupedEncoderAttention attn,
    int numHeads,
    int numKvHeads,
    int headDim
  ) {
    AttentionBlock(final Config.HfConfig config, final WeightBag weights, final int layerIndex,
                   final Tables ropes) {
      this(assemble(config, weights, layerIndex, ropes));
    }

    private AttentionBlock(final AttentionBlock assembled) {
      this(
        assembled.query, assembled.key, assembled.value, assembled.output,
        assembled.queryNorm, assembled.keyNorm, assembled.rotaryEmb, assembled.attn,
        assembled.numHeads, assembled.numKvHeads, assembled.headDim);
    }

    private static AttentionBlock assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex,
      final Tables ropes
    ) {
      int numHeads = config.numAttentionHeads();
      int numKvHeads = config.numKeyValueHeads();
      int headDim = config.headDim();
      float scaling = (float) Math.pow(headDim, -0.5);
      String blk = ggufBlk(layerIndex);
      float eps = config.rmsNormEps();
      return new AttentionBlock(
        projection(weights, blk + "attn_q.weight", blk + "attn_q_norm_in.weight", eps),
        projection(weights, blk + "attn_k.weight", blk + "attn_k_norm_in.weight", eps),
        projection(weights, blk + "attn_v.weight", blk + "attn_v_norm_in.weight", eps),
        projection(weights, blk + "attn_output.weight", blk + "attn_output_norm_in.weight", eps),
        new RMSNorm(weights.require(blk + "attn_q_norm.weight"), eps),
        new RMSNorm(weights.require(blk + "attn_k_norm.weight"), eps),
        ropes.get(headDim, headDim, config.maxPositionEmbeddings(), ropeTheta(config)),
        new GroupedEncoderAttention(numHeads, numKvHeads, headDim, scaling, 0, true),
        numHeads,
        numKvHeads,
        headDim);
    }

    Tensor forward(final Tensor positions, final Tensor hidden, final Context context) {
      Tensor q = this.queryNorm.forward(
        this.query.forward(hidden, context)
          .reshape(hidden.size(0), this.numHeads, this.headDim));
      Tensor k = this.keyNorm.forward(
        this.key.forward(hidden, context)
          .reshape(hidden.size(0), this.numKvHeads, this.headDim));
      Tensor v = this.value.forward(hidden, context)
        .reshape(hidden.size(0), this.numKvHeads, this.headDim);
      Tensor[] rotated = this.rotaryEmb.forward(positions, q, k, context);
      Tensor attended = this.attn.forward(rotated[0], rotated[1], v, context);
      return this.output.forward(
        attended.reshape(attended.size(0), this.numHeads * this.headDim), context);
    }
  }

  private record MlpBlock(BitLinear gate, BitLinear up, BitLinear down) {
    MlpBlock(final Config.HfConfig config, final WeightBag weights, final int layerIndex) {
      this(assemble(config, weights, layerIndex));
    }

    private MlpBlock(final MlpBlock assembled) {
      this(assembled.gate, assembled.up, assembled.down);
    }

    private static MlpBlock assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex
    ) {
      String blk = ggufBlk(layerIndex);
      float eps = config.rmsNormEps();
      return new MlpBlock(
        projection(weights, blk + "ffn_gate.weight", blk + "ffn_gate_norm_in.weight", eps),
        projection(weights, blk + "ffn_up.weight", blk + "ffn_up_norm_in.weight", eps),
        projection(weights, blk + "ffn_down.weight", blk + "ffn_down_norm_in.weight", eps));
    }

    Tensor forward(final Tensor hidden, final Context context) {
      return this.down.forward(
        Ops.siluAndMul(this.gate.forward(hidden, context), this.up.forward(hidden, context)),
        context);
    }
  }
}
