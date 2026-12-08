package com.igormaznitsa.nanollvm.models.internal;

import static com.igormaznitsa.nanollvm.models.internal.WeightLayers.ropeTheta;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ARCH_BITNET;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ATTN_SUB_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.DOWN_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.EMBED_TOKENS;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.FFN_SUB_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GATE_UP_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.INPUT_LAYERNORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.LM_HEAD;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.MODEL_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.O_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.POST_ATTENTION_LAYERNORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.QKV_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.layer;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.mlp;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.selfAttn;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.beginLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.endLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.releaseUnless;
import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.layers.Attention;
import com.igormaznitsa.nanollvm.layers.Linear;
import com.igormaznitsa.nanollvm.layers.Norms.RMSNorm;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding.Tables;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding.ParallelLMHead;
import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.tensor.LinearKernel;
import com.igormaznitsa.nanollvm.tensor.Ops;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Causal BitNet b1.58 chat: Llama-style RMSNorm and RoPE, squared ReLU in the MLP, and a sub-layer
 * RMSNorm before the attention output projection and the down projection. Each projection
 * quantizes its input to int8.
 *
 * @since 1.6.0
 */
public record BitNetForCausalLM(BitNetModel model, ParallelLMHead lmHead) implements CausalLM {

  public BitNetForCausalLM(final Config.HfConfig config, final WeightBag weights) {
    this(assemble(requireNonNull(config, "config"), requireNonNull(weights, "weights")));
  }

  private BitNetForCausalLM(final BitNetForCausalLM assembled) {
    this(assembled.model, assembled.lmHead);
  }

  private static BitNetForCausalLM assemble(final Config.HfConfig config, final WeightBag weights) {
    if (!"relu2".equals(config.effectiveActivation())) {
      throw new IllegalArgumentException(
        "bitnet architecture expects relu2, got " + config.effectiveActivation());
    }
    BitNetModel model = new BitNetModel(config, weights);
    Tensor lmWeight = weights.find(LM_HEAD).orElseGet(() -> model.embedTokens().weight());
    return new BitNetForCausalLM(model, new ParallelLMHead(lmWeight));
  }

  private static Linear projectionOf(final WeightBag weights, final String name) {
    return weights.findBitNet(name)
      .map(packed -> new Linear(
        LinearKernel.ofTernary(
          packed.rawPacked(), packed.packedRows(), packed.cols(), packed.scale(), packed.name()),
        null))
      .orElseGet(() -> new Linear.Row(weights.require(name)));
  }

  @Override
  public String architectureName() {
    return ARCH_BITNET;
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
    return this.model.layers().stream().map(layer -> layer.selfAttn().attn()).toList();
  }

  @Override
  public boolean equals(final Object other) {
    return this == other;
  }

  @Override
  public int hashCode() {
    return System.identityHashCode(this);
  }

  record BitNetAttention(
    BitLinear qkvProj,
    Linear qProj,
    Linear kProj,
    Linear vProj,
    BitLinear oProj,
    RotaryEmbedding rotaryEmb,
    Attention attn,
    RMSNorm attnSubNorm,
    int numHeads,
    int numKvHeads,
    int headDim,
    int qSize,
    int kvSize
  ) {
    BitNetAttention(final Config.HfConfig config, final WeightBag weights, final int layerIndex,
                    final Tables ropes) {
      this(assemble(config, weights, layerIndex, ropes));
    }

    private BitNetAttention(final BitNetAttention assembled) {
      this(
        assembled.qkvProj, assembled.qProj, assembled.kProj, assembled.vProj, assembled.oProj,
        assembled.rotaryEmb, assembled.attn, assembled.attnSubNorm,
        assembled.numHeads, assembled.numKvHeads, assembled.headDim,
        assembled.qSize, assembled.kvSize);
    }

    private static BitNetAttention assemble(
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
      String prefix = selfAttn(layerIndex);
      boolean fusedQkv = weights.has(prefix + QKV_PROJ_WEIGHT);
      BitLinear qkv = fusedQkv
        ? new BitLinear(new Linear.Qkv(weights.require(prefix + QKV_PROJ_WEIGHT)))
        : null;
      Linear q = fusedQkv ? null : projectionOf(weights, prefix + "q_proj.weight");
      Linear k = fusedQkv ? null : projectionOf(weights, prefix + "k_proj.weight");
      Linear v = fusedQkv ? null : projectionOf(weights, prefix + "v_proj.weight");
      return new BitNetAttention(
        qkv,
        q,
        k,
        v,
        new BitLinear(projectionOf(weights, prefix + O_PROJ_WEIGHT)),
        WeightLayers.rope(ropes, config, headDim, ropeTheta(config)),
        new Attention(numHeads, headDim, scaling, numKvHeads, layerIndex),
        new RMSNorm(weights.require(prefix + ATTN_SUB_NORM), config.rmsNormEps()),
        numHeads,
        numKvHeads,
        headDim,
        qSize,
        kvSize);
    }

    Tensor forward(final Tensor positions, final Tensor hiddenStates, final Context context) {
      Tensor q;
      Tensor k;
      Tensor v;
      if (this.qkvProj != null) {
        Tensor qkv = this.qkvProj.forward(hiddenStates, context);
        Tensor[] parts = Ops.splitLast(qkv, this.qSize, this.kvSize, this.kvSize);
        int tokens = parts[0].size(0);
        q = parts[0].reshape(tokens, this.numHeads, this.headDim);
        k = parts[1].reshape(tokens, this.numKvHeads, this.headDim);
        v = parts[2].reshape(tokens, this.numKvHeads, this.headDim);
      } else {
        int tokens = hiddenStates.size(0);
        Tensor quantized = BitNetMath.quantize(hiddenStates);
        q = this.qProj.forward(quantized, context).reshape(tokens, this.numHeads, this.headDim);
        k = this.kProj.forward(quantized, context).reshape(tokens, this.numKvHeads, this.headDim);
        v = this.vProj.forward(quantized, context).reshape(tokens, this.numKvHeads, this.headDim);
      }
      Tensor[] rotated = this.rotaryEmb.forward(positions, q, k, context);
      Tensor attended = this.attn.forward(rotated[0], rotated[1], v, context);
      Tensor flat = attended.reshape(attended.size(0), this.numHeads * this.headDim);
      return this.oProj.forward(this.attnSubNorm.forward(flat), context);
    }
  }

  record BitNetMlp(
    BitLinear gateUpProj,
    Linear gateProj,
    Linear upProj,
    BitLinear downProj,
    RMSNorm ffnSubNorm
  ) {
    BitNetMlp(final Config.HfConfig config, final WeightBag weights, final int layerIndex) {
      this(assemble(config, weights, layerIndex));
    }

    private BitNetMlp(final BitNetMlp assembled) {
      this(
        assembled.gateUpProj, assembled.gateProj, assembled.upProj,
        assembled.downProj, assembled.ffnSubNorm);
    }

    private static BitNetMlp assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex
    ) {
      String prefix = mlp(layerIndex);
      boolean fused = weights.has(prefix + GATE_UP_PROJ_WEIGHT);
      BitLinear gateUp = fused
        ? new BitLinear(new Linear.Merged(weights.require(prefix + GATE_UP_PROJ_WEIGHT)))
        : null;
      Linear gate = fused ? null : projectionOf(weights, prefix + "gate_proj.weight");
      Linear up = fused ? null : projectionOf(weights, prefix + "up_proj.weight");
      return new BitNetMlp(
        gateUp,
        gate,
        up,
        new BitLinear(projectionOf(weights, prefix + DOWN_PROJ_WEIGHT)),
        new RMSNorm(weights.require(prefix + FFN_SUB_NORM), config.rmsNormEps()));
    }

    Tensor forward(final Tensor hidden, final Context context) {
      Tensor product;
      if (this.gateUpProj != null) {
        product = BitNetMath.reluSquaredAndMul(this.gateUpProj.forward(hidden, context));
      } else {
        Tensor quantized = BitNetMath.quantize(hidden);
        product = BitNetMath.reluSquaredAndMul(
          this.gateProj.forward(quantized, context),
          this.upProj.forward(quantized, context));
      }
      return this.downProj.forward(this.ffnSubNorm.forward(product), context);
    }
  }

  record BitNetDecoderLayer(
    BitNetAttention selfAttn,
    BitNetMlp mlp,
    RMSNorm inputLayernorm,
    RMSNorm postAttentionLayernorm
  ) {
    BitNetDecoderLayer(final Config.HfConfig config, final WeightBag weights, final int layerIndex,
                       final Tables ropes) {
      this(assemble(config, weights, layerIndex, ropes));
    }

    private BitNetDecoderLayer(final BitNetDecoderLayer assembled) {
      this(
        assembled.selfAttn, assembled.mlp,
        assembled.inputLayernorm, assembled.postAttentionLayernorm);
    }

    private static BitNetDecoderLayer assemble(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layerIndex,
      final Tables ropes
    ) {
      String prefix = layer(layerIndex);
      return new BitNetDecoderLayer(
        new BitNetAttention(config, weights, layerIndex, ropes),
        new BitNetMlp(config, weights, layerIndex),
        new RMSNorm(weights.require(prefix + INPUT_LAYERNORM), config.rmsNormEps()),
        new RMSNorm(weights.require(prefix + POST_ATTENTION_LAYERNORM), config.rmsNormEps()));
    }

    Tensor[] forward(
      final Tensor positions,
      final Tensor hiddenStates,
      final Tensor residual,
      final Context context
    ) {
      Tensor hidden;
      Tensor resid;
      if (residual == null) {
        resid = hiddenStates;
        hidden = this.inputLayernorm.forward(hiddenStates);
      } else {
        Tensor[] normalized = this.inputLayernorm.forward(hiddenStates, residual);
        hidden = normalized[0];
        resid = normalized[1];
      }
      hidden = this.selfAttn.forward(positions, hidden, context);
      Tensor[] normalized = this.postAttentionLayernorm.forward(hidden, resid);
      hidden = this.mlp.forward(normalized[0], context);
      return new Tensor[] {hidden, normalized[1]};
    }
  }

  record BitNetModel(
    VocabParallelEmbedding embedTokens,
    List<BitNetDecoderLayer> layers,
    RMSNorm norm
  ) {
    BitNetModel(final Config.HfConfig config, final WeightBag weights) {
      this(assemble(config, weights));
    }

    private BitNetModel(final BitNetModel assembled) {
      this(assembled.embedTokens, assembled.layers, assembled.norm);
    }

    private static BitNetModel assemble(final Config.HfConfig config, final WeightBag weights) {
      Tables ropes = new Tables();
      return new BitNetModel(
        new VocabParallelEmbedding(weights.require(EMBED_TOKENS)),
        IntStream.range(0, config.numHiddenLayers())
          .mapToObj(i -> new BitNetDecoderLayer(config, weights, i, ropes))
          .toList(),
        new RMSNorm(weights.require(MODEL_NORM), config.rmsNormEps()));
    }

    Tensor forward(final Tensor inputIds, final Tensor positions, final Context context) {
      beginLayer();
      Tensor hiddenStates = this.embedTokens.forward(inputIds, context);
      Tensor residual = null;
      for (BitNetDecoderLayer decoderLayer : this.layers) {
        Tensor[] out = decoderLayer.forward(positions, hiddenStates, residual, context);
        Tensor previousHidden = hiddenStates;
        Tensor previousResidual = residual;
        hiddenStates = out[0];
        residual = out[1];
        endLayer(hiddenStates, residual);
        releaseUnless(previousHidden, hiddenStates, residual);
        releaseUnless(previousResidual, hiddenStates, residual);
        beginLayer();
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
