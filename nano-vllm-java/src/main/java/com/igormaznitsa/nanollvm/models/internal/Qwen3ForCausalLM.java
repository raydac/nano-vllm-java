package com.igormaznitsa.nanollvm.models.internal;

import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.embedding;
import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.linearRow;
import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.ropeTheta;
import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.tiedLmHead;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ARCH_QWEN3;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.DOWN_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.EMBED_TOKENS;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GATE_UP_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GGUF_OUTPUT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GGUF_OUTPUT_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GGUF_TOKEN_EMBD;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.INPUT_LAYERNORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.K_NORM_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.LM_HEAD;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.MODEL_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.O_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.POST_ATTENTION_LAYERNORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.QKV_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.Q_NORM_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ggufBlk;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.layer;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.mlp;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.selfAttn;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.beginLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.endLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.releaseUnless;
import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.layers.Attention;
import com.igormaznitsa.nanollvm.layers.DeviceDecoders;
import com.igormaznitsa.nanollvm.layers.Linear;
import com.igormaznitsa.nanollvm.layers.Norms.RMSNorm;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding.Tables;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding.ParallelLMHead;
import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.tensor.Ops;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Causal LM for the {@code qwen3} architecture family. Hugging Face folders use fused QKV / gate-up
 * names; GGUF keeps llama.cpp {@code blk.N.*} tensors unfused so packed quants stay packed.
 */
public record Qwen3ForCausalLM(Qwen3Model model, ParallelLMHead lmHead) implements CausalLM {

  public Qwen3ForCausalLM(final Config.HfConfig config, final WeightBag weights) {
    this(assemble(requireNonNull(config, "config"), requireNonNull(weights, "weights")));
  }

  private Qwen3ForCausalLM(final Qwen3ForCausalLM assembled) {
    this(assembled.model, assembled.lmHead);
  }

  private static Qwen3ForCausalLM assemble(final Config.HfConfig config, final WeightBag weights) {
    Qwen3Model model = new Qwen3Model(config, weights);
    if (isGgufLayout(weights)) {
      ParallelLMHead lmHead = weights.findPacked(GGUF_OUTPUT)
        .map(ParallelLMHead::new)
        .or(() -> weights.find(GGUF_OUTPUT).map(ParallelLMHead::new))
        .orElseGet(() -> tiedLmHead(model.embedTokens()));
      return new Qwen3ForCausalLM(model, lmHead);
    }
    Tensor lmWeight = weights.find(LM_HEAD)
      .orElseGet(() -> model.embedTokens().weight());
    return new Qwen3ForCausalLM(model, new ParallelLMHead(lmWeight));
  }

  private static boolean isGgufLayout(final WeightBag weights) {
    return weights.has(GGUF_TOKEN_EMBD);
  }

  private static void requireSilu(final Config.HfConfig config) {
    if (!"silu".equals(config.effectiveActivation()) && !"silu".equals(config.hiddenAct())) {
      throw new IllegalArgumentException(
        "qwen3 architecture expects silu, got " + config.effectiveActivation());
    }
  }

  @Override
  public String architectureName() {
    return ARCH_QWEN3;
  }

  @Override
  public Tensor forward(final Tensor inputIds, final Tensor positions, final Context context) {
    return this.model.forward(inputIds, positions, context);
  }

  @Override
  public Tensor computeLogits(final Tensor hiddenStates, final Context context) {
    return this.lmHead.forward(hiddenStates, context);
  }

  @Override
  public List<Attention> attentionLayers() {
    return this.model.layers().stream()
      .map(layer -> layer.selfAttn().attn())
      .toList();
  }

  @Override
  public boolean equals(final Object other) {
    return this == other;
  }

  @Override
  public int hashCode() {
    return System.identityHashCode(this);
  }

  sealed interface Qwen3Attn {
    Tensor forward(Tensor positions, Tensor hiddenStates, Context context);

    Attention attn();
  }

  sealed interface Qwen3FeedForward {
    Tensor forward(Tensor x, Context context);
  }

  record Qwen3Attention(
    Linear.Qkv qkvProj,
    Linear.Row oProj,
    RotaryEmbedding rotaryEmb,
    Attention attn,
    RMSNorm qNorm,
    RMSNorm kNorm,
    boolean qkvBias,
    int numHeads,
    int numKvHeads,
    int headDim,
    int qSize,
    int kvSize
  ) implements Qwen3Attn {
    Qwen3Attention(final Config.HfConfig config, final WeightBag weights, final int layerIndex,
                   final Tables ropes) {
      this(assemble(config, weights, layerIndex, ropes));
    }

    private Qwen3Attention(final Qwen3Attention assembled) {
      this(
        assembled.qkvProj, assembled.oProj, assembled.rotaryEmb, assembled.attn,
        assembled.qNorm, assembled.kNorm, assembled.qkvBias,
        assembled.numHeads, assembled.numKvHeads, assembled.headDim,
        assembled.qSize, assembled.kvSize);
    }

    private static Qwen3Attention assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex,
      final Tables ropes
    ) {
      int numHeads = config.numAttentionHeads();
      int numKvHeads = config.numKeyValueHeads();
      int headDim = config.headDim();
      int qSize = numHeads * headDim;
      int kvSize = numKvHeads * headDim;
      float scaling = (float) Math.pow(headDim, -0.5);
      boolean qkvBias = config.attentionBias();
      String p = selfAttn(layerIndex);
      Tensor qkvWeight = weights.require(p + QKV_PROJ_WEIGHT);
      Tensor qkvBiasTensor = qkvBias ? weights.find(p + "qkv_proj.bias").orElse(null) : null;
      Linear.Qkv qkvProj = qkvBiasTensor != null
        ? new Linear.Qkv(qkvWeight, qkvBiasTensor)
        : new Linear.Qkv(qkvWeight);
      return new Qwen3Attention(
        qkvProj,
        new Linear.Row(weights.require(p + O_PROJ_WEIGHT)),
        WeightLayers.rope(ropes, config, headDim, ropeTheta(config)),
        new Attention(numHeads, headDim, scaling, numKvHeads, layerIndex),
        qkvBias ? null : new RMSNorm(weights.require(p + Q_NORM_WEIGHT), config.rmsNormEps()),
        qkvBias ? null : new RMSNorm(weights.require(p + K_NORM_WEIGHT), config.rmsNormEps()),
        qkvBias,
        numHeads,
        numKvHeads,
        headDim,
        qSize,
        kvSize);
    }

    @Override
    public Tensor forward(final Tensor positions, final Tensor hiddenStates,
                          final Context context) {
      Tensor qkv = this.qkvProj.forward(hiddenStates, context);
      Tensor[] parts = Ops.splitLast(qkv, this.qSize, this.kvSize, this.kvSize);
      Tensor q = parts[0].reshape(parts[0].size(0), this.numHeads, this.headDim);
      Tensor k = parts[1].reshape(parts[1].size(0), this.numKvHeads, this.headDim);
      Tensor v = parts[2].reshape(parts[2].size(0), this.numKvHeads, this.headDim);
      if (!this.qkvBias) {
        q = this.qNorm.forward(q);
        k = this.kNorm.forward(k);
      }
      Tensor[] rotated = this.rotaryEmb.forward(positions, q, k, context);
      Tensor o = this.attn.forward(rotated[0], rotated[1], v, context);
      return this.oProj.forward(o.reshape(o.size(0), this.numHeads * this.headDim), context);
    }
  }

  record Qwen3GgufAttention(
    Linear.Row qProj,
    Linear.Row kProj,
    Linear.Row vProj,
    Linear.Row oProj,
    RotaryEmbedding rotaryEmb,
    Attention attn,
    RMSNorm qNorm,
    RMSNorm kNorm,
    int numHeads,
    int numKvHeads,
    int headDim
  ) implements Qwen3Attn {
    Qwen3GgufAttention(final Config.HfConfig config, final WeightBag weights,
                       final int layerIndex, final Tables ropes) {
      this(assemble(config, weights, layerIndex, ropes));
    }

    private Qwen3GgufAttention(final Qwen3GgufAttention assembled) {
      this(
        assembled.qProj, assembled.kProj, assembled.vProj, assembled.oProj,
        assembled.rotaryEmb, assembled.attn, assembled.qNorm, assembled.kNorm,
        assembled.numHeads, assembled.numKvHeads, assembled.headDim);
    }

    private static Qwen3GgufAttention assemble(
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
      boolean qkvBias = config.attentionBias();
      return new Qwen3GgufAttention(
        linearRow(weights, blk + "attn_q.weight"),
        linearRow(weights, blk + "attn_k.weight"),
        linearRow(weights, blk + "attn_v.weight"),
        linearRow(weights, blk + "attn_output.weight"),
        ropes.get(headDim, headDim, config.maxPositionEmbeddings(), ropeTheta(config)),
        new Attention(numHeads, headDim, scaling, numKvHeads, layerIndex),
        qkvBias ? null :
          new RMSNorm(weights.require(blk + "attn_q_norm.weight"), config.rmsNormEps()),
        qkvBias ? null :
          new RMSNorm(weights.require(blk + "attn_k_norm.weight"), config.rmsNormEps()),
        numHeads,
        numKvHeads,
        headDim);
    }

    @Override
    public Tensor forward(final Tensor positions, final Tensor hiddenStates,
                          final Context context) {
      Tensor q = this.qProj.forward(hiddenStates, context)
        .reshape(hiddenStates.size(0), this.numHeads, this.headDim);
      Tensor k = this.kProj.forward(hiddenStates, context)
        .reshape(hiddenStates.size(0), this.numKvHeads, this.headDim);
      if (this.qNorm != null) {
        q = this.qNorm.forward(q);
        k = this.kNorm.forward(k);
      }
      Tensor v = this.vProj.forward(hiddenStates, context)
        .reshape(hiddenStates.size(0), this.numKvHeads, this.headDim);
      Tensor[] rotated = this.rotaryEmb.forward(positions, q, k, context);
      Tensor o = this.attn.forward(rotated[0], rotated[1], v, context);
      return this.oProj.forward(o.reshape(o.size(0), this.numHeads * this.headDim), context);
    }
  }

  record Qwen3MLP(Linear.Merged gateUpProj, Linear.Row downProj) implements Qwen3FeedForward {
    Qwen3MLP(final Config.HfConfig config, final WeightBag weights, final int layerIndex) {
      this(assemble(config, weights, layerIndex));
    }

    private Qwen3MLP(final Qwen3MLP assembled) {
      this(assembled.gateUpProj, assembled.downProj);
    }

    private static Qwen3MLP assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex
    ) {
      requireSilu(config);
      String p = mlp(layerIndex);
      return new Qwen3MLP(
        new Linear.Merged(weights.require(p + GATE_UP_PROJ_WEIGHT)),
        new Linear.Row(weights.require(p + DOWN_PROJ_WEIGHT)));
    }

    @Override
    public Tensor forward(final Tensor x, final Context context) {
      return this.downProj.forward(Ops.siluAndMul(this.gateUpProj.forward(x, context)), context);
    }
  }

  record Qwen3GgufMLP(
    Linear.Row gateProj,
    Linear.Row upProj,
    Linear.Row downProj
  ) implements Qwen3FeedForward {
    Qwen3GgufMLP(final Config.HfConfig config, final WeightBag weights, final int layerIndex) {
      this(assemble(config, weights, layerIndex));
    }

    private Qwen3GgufMLP(final Qwen3GgufMLP assembled) {
      this(assembled.gateProj, assembled.upProj, assembled.downProj);
    }

    private static Qwen3GgufMLP assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex
    ) {
      requireSilu(config);
      String blk = ggufBlk(layerIndex);
      return new Qwen3GgufMLP(
        linearRow(weights, blk + "ffn_gate.weight"),
        linearRow(weights, blk + "ffn_up.weight"),
        linearRow(weights, blk + "ffn_down.weight"));
    }

    @Override
    public Tensor forward(final Tensor x, final Context context) {
      return this.downProj.forward(
        Ops.siluAndMul(this.gateProj.forward(x, context), this.upProj.forward(x, context)),
        context);
    }
  }

  record Qwen3DecoderLayer(
    Qwen3Attn selfAttn,
    Qwen3FeedForward mlp,
    RMSNorm inputLayernorm,
    RMSNorm postAttentionLayernorm
  ) {
    Qwen3DecoderLayer(final Config.HfConfig config, final WeightBag weights, final int layerIndex,
                      final Tables ropes) {
      this(assemble(config, weights, layerIndex, ropes));
    }

    private Qwen3DecoderLayer(final Qwen3DecoderLayer assembled) {
      this(
        assembled.selfAttn, assembled.mlp,
        assembled.inputLayernorm, assembled.postAttentionLayernorm);
    }

    private static Qwen3DecoderLayer assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex,
      final Tables ropes
    ) {
      if (isGgufLayout(weights)) {
        String blk = ggufBlk(layerIndex);
        return new Qwen3DecoderLayer(
          new Qwen3GgufAttention(config, weights, layerIndex, ropes),
          new Qwen3GgufMLP(config, weights, layerIndex),
          new RMSNorm(weights.require(blk + "attn_norm.weight"), config.rmsNormEps()),
          new RMSNorm(weights.require(blk + "ffn_norm.weight"), config.rmsNormEps()));
      }
      String p = layer(layerIndex);
      return new Qwen3DecoderLayer(
        new Qwen3Attention(config, weights, layerIndex, ropes),
        new Qwen3MLP(config, weights, layerIndex),
        new RMSNorm(weights.require(p + INPUT_LAYERNORM), config.rmsNormEps()),
        new RMSNorm(weights.require(p + POST_ATTENTION_LAYERNORM), config.rmsNormEps()));
    }

    Tensor[] forward(
      final Tensor positions,
      final Tensor hiddenStates,
      final Tensor residual,
      final Context context
    ) {
      Tensor[] device = this.deviceLayer(positions, hiddenStates, residual, context);
      if (device != null) {
        return device;
      }
      Tensor hidden;
      Tensor resid;
      if (residual == null) {
        resid = hiddenStates;
        hidden = this.inputLayernorm.forward(hiddenStates);
      } else {
        Tensor[] n = this.inputLayernorm.forward(hiddenStates, residual);
        hidden = n[0];
        resid = n[1];
      }
      hidden = this.selfAttn.forward(positions, hidden, context);
      Tensor[] n = this.postAttentionLayernorm.forward(hidden, resid);
      hidden = this.mlp.forward(n[0], context);
      return new Tensor[] {hidden, n[1]};
    }

    private Tensor[] deviceLayer(
      final Tensor positions,
      final Tensor hiddenStates,
      final Tensor residual,
      final Context context
    ) {
      DeviceDecoders.Step step = DeviceDecoders.decoder();
      if (step == null || context == null || context.kvCache() == null) {
        return null;
      }
      DeviceDecoders.LayerBuilder builder = DeviceDecoders.layer()
        .highway()
        .silu()
        .positions(positions)
        .hidden(hiddenStates)
        .residual(residual)
        .context(context)
        .inputNorm(this.inputLayernorm)
        .postAttentionNorm(this.postAttentionLayernorm)
        .epsilon(this.inputLayernorm.getEpsilon());
      int kvLayer;
      if (this.selfAttn instanceof Qwen3Attention attention) {
        kvLayer = attention.attn().getKvLayerIndex();
        builder.qkv(attention.qkvProj())
          .output(attention.oProj())
          .rope(attention.rotaryEmb())
          .heads(attention.numHeads(), attention.numKvHeads(), attention.headDim())
          .scoreScale(attention.attn().getScoreScale())
          .window(attention.attn().getSlidingWindow());
        if (attention.qNorm() != null) {
          builder.queryNorm(attention.qNorm()).keyNorm(attention.kNorm());
        }
      } else if (this.selfAttn instanceof Qwen3GgufAttention(
        Linear.Row qProj, Linear.Row kProj, Linear.Row vProj, Linear.Row oProj,
        RotaryEmbedding rotaryEmb, Attention attn, RMSNorm qNorm, RMSNorm kNorm, int numHeads,
        int numKvHeads, int headDim
      )) {
        kvLayer = attn.getKvLayerIndex();
        builder.query(qProj)
          .key(kProj)
          .value(vProj)
          .output(oProj)
          .rope(rotaryEmb)
          .heads(numHeads, numKvHeads, headDim)
          .scoreScale(attn.getScoreScale())
          .window(attn.getSlidingWindow());
        if (qNorm != null) {
          builder.queryNorm(qNorm).keyNorm(kNorm);
        }
      } else {
        return null;
      }
      if (this.mlp instanceof Qwen3MLP(Linear.Merged gateUpProj, Linear.Row proj)) {
        builder.gateUp(gateUpProj).down(proj);
      } else if (this.mlp instanceof Qwen3GgufMLP(
        Linear.Row gateProj, Linear.Row upProj, Linear.Row downProj
      )) {
        builder.gate(gateProj).up(upProj).down(downProj);
      } else {
        return null;
      }
      return step.forward(builder.caches(
        context.kvCache().getKeyCache(kvLayer),
        context.kvCache().getValueCache(kvLayer)).build());
    }
  }

  record Qwen3Model(
    VocabParallelEmbedding embedTokens,
    List<Qwen3DecoderLayer> layers,
    RMSNorm norm
  ) {
    Qwen3Model(final Config.HfConfig config, final WeightBag weights) {
      this(assemble(config, weights));
    }

    private Qwen3Model(final Qwen3Model assembled) {
      this(assembled.embedTokens, assembled.layers, assembled.norm);
    }

    private static Qwen3Model assemble(final Config.HfConfig config, final WeightBag weights) {
      Tables ropes = new Tables();
      List<Qwen3DecoderLayer> built = IntStream.range(0, config.numHiddenLayers())
        .mapToObj(i -> new Qwen3DecoderLayer(config, weights, i, ropes))
        .toList();
      if (isGgufLayout(weights)) {
        return new Qwen3Model(
          embedding(weights, GGUF_TOKEN_EMBD),
          built,
          new RMSNorm(weights.require(GGUF_OUTPUT_NORM), config.rmsNormEps()));
      }
      return new Qwen3Model(
        new VocabParallelEmbedding(weights.require(EMBED_TOKENS)),
        built,
        new RMSNorm(weights.require(MODEL_NORM), config.rmsNormEps()));
    }

    Tensor forward(final Tensor inputIds, final Tensor positions, final Context context) {
      beginLayer();
      Tensor hiddenStates = this.embedTokens.forward(inputIds, context);
      Tensor residual = null;
      try {
        DeviceDecoders.openFrame();
        for (Qwen3DecoderLayer layer : this.layers) {
          Tensor[] out = layer.forward(positions, hiddenStates, residual, context);
          Tensor previousHidden = hiddenStates;
          Tensor previousResidual = residual;
          hiddenStates = out[0];
          residual = out[1];
          endLayer(hiddenStates, residual);
          releaseUnless(previousHidden, hiddenStates, residual);
          releaseUnless(previousResidual, hiddenStates, residual);
          beginLayer();
        }
      } finally {
        DeviceDecoders.closeFrame();
      }
      Tensor[] normed = this.norm.forward(hiddenStates, residual);
      endLayer(normed[0]);
      releaseUnless(hiddenStates, normed[0]);
      releaseUnless(residual, normed[0]);
      releaseUnless(normed[1], normed[0]);
      return normed[0];
    }
  }
}
