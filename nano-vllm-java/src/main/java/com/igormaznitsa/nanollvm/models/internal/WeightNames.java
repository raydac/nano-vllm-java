package com.igormaznitsa.nanollvm.models.internal;

import java.util.Map;

/**
 * Shared HF weight-path fragments, architecture ids, and packed-module rewrite rules.
 */
public final class WeightNames {

  public static final String ARCH_GEMMA3 = "gemma3";
  /**
   * Bidirectional Gemma 3 text encoder used as a sentence embedding model.
   *
   * @since 1.5.0
   */
  public static final String ARCH_GEMMA3_EMBEDDING = "gemma3_embedding";
  /**
   * Hugging Face {@code model_type} for Gemma 4 text.
   *
   * @since 1.1.0
   */
  public static final String ARCH_GEMMA4 = "gemma4";
  public static final String ARCH_QWEN3 = "qwen3";
  /**
   * Hugging Face {@code model_type} for Qwen3.5 text (hybrid Gated DeltaNet).
   *
   * @since 1.5.0
   */
  public static final String ARCH_QWEN3_5 = "qwen3_5";
  public static final String ARCH_LFM2 = "lfm2";
  /**
   * Hugging Face {@code model_type} for Llama (including SmolLM2 / Tiny-LLM).
   *
   * @since 1.1.0
   */
  public static final String ARCH_LLAMA = "llama";
  /**
   * Packed BitNet b1.58 causal chat ({@code model_type} {@code bitnet}).
   *
   * @since 1.6.0
   */
  public static final String ARCH_BITNET = "bitnet";
  /**
   * BitNet embedding GGUF on a Qwen3 backbone (per-projection input norms, last-token pool).
   *
   * @since 1.6.0
   */
  public static final String ARCH_BITNET_EMBEDDING = "bitnet_embedding";
  /**
   * Hugging Face / GGUF architecture id for BERT embedding graphs.
   *
   * @since 1.1.0
   */
  public static final String ARCH_BERT = "bert";
  /**
   * Hugging Face {@code model_type} for OpenAI Whisper speech-to-text.
   *
   * @since 1.3.0
   */
  public static final String ARCH_WHISPER = "whisper";
  /**
   * Piper VITS text-to-speech ({@code *.onnx} + {@code *.onnx.json}).
   *
   * @since 1.3.0
   */
  public static final String ARCH_PIPER = "piper";
  /**
   * Tiny Voca source-filter text-to-speech ({@code config.json} plus safetensors, GGUF, or ONNX).
   *
   * @since 1.6.0
   */
  public static final String ARCH_TINY_VOCA = "tiny_voca";
  /**
   * Meta fastText supervised classifier ({@code *.bin} / {@code *.ftz}), including language id.
   *
   * @since 1.4.0
   */
  public static final String ARCH_FASTTEXT = "fasttext";

  public static final String EMBED_TOKENS = "model.embed_tokens.weight";
  /**
   * Sentence-transformers up projection ({@code 2_Dense/model.safetensors} {@code linear.weight}).
   *
   * @since 1.5.0
   */
  public static final String EMBEDDING_UP_PROJ = "2_Dense.linear.weight";
  /**
   * Sentence-transformers down projection ({@code 3_Dense/model.safetensors} {@code linear.weight}).
   *
   * @since 1.5.0
   */
  public static final String EMBEDDING_DOWN_PROJ = "3_Dense.linear.weight";
  public static final String MODEL_NORM = "model.norm.weight";
  public static final String LM_HEAD = "lm_head.weight";

  public static final String GGUF_TOKEN_EMBD = "token_embd.weight";
  public static final String GGUF_TOKEN_EMBD_NORM = "token_embd_norm.weight";
  /**
   * GGUF LayerNorm bias beside {@link #GGUF_TOKEN_EMBD_NORM}.
   *
   * @since 1.1.0
   */
  public static final String GGUF_TOKEN_EMBD_NORM_BIAS = "token_embd_norm.bias";
  /**
   * GGUF absolute position embedding table.
   *
   * @since 1.1.0
   */
  public static final String GGUF_POSITION_EMBD = "position_embd.weight";
  /**
   * GGUF token-type (segment) embedding table.
   *
   * @since 1.1.0
   */
  public static final String GGUF_TOKEN_TYPES = "token_types.weight";
  public static final String GGUF_OUTPUT = "output.weight";
  public static final String GGUF_OUTPUT_NORM = "output_norm.weight";

  public static final String QKV_PROJ = "qkv_proj";
  public static final String GATE_UP_PROJ = "gate_up_proj";

  public static final String INPUT_LAYERNORM = "input_layernorm.weight";
  public static final String POST_ATTENTION_LAYERNORM = "post_attention_layernorm.weight";
  public static final String PRE_FEEDFORWARD_LAYERNORM = "pre_feedforward_layernorm.weight";
  public static final String POST_FEEDFORWARD_LAYERNORM = "post_feedforward_layernorm.weight";

  public static final String QKV_PROJ_WEIGHT = "qkv_proj.weight";
  public static final String O_PROJ_WEIGHT = "o_proj.weight";
  public static final String Q_NORM_WEIGHT = "q_norm.weight";
  public static final String K_NORM_WEIGHT = "k_norm.weight";
  public static final String GATE_UP_PROJ_WEIGHT = "gate_up_proj.weight";
  public static final String DOWN_PROJ_WEIGHT = "down_proj.weight";
  /**
   * RMSNorm on the attention output, before the BitNet output projection.
   *
   * @since 1.6.0
   */
  public static final String ATTN_SUB_NORM = "attn_sub_norm.weight";
  /**
   * RMSNorm on the gated MLP product, before the BitNet down projection.
   *
   * @since 1.6.0
   */
  public static final String FFN_SUB_NORM = "ffn_sub_norm.weight";

  public static final Map<String, Object[]> PACKED_MODULES_MAPPING = Map.of(
    "q_proj", new Object[] {QKV_PROJ, "q"},
    "k_proj", new Object[] {QKV_PROJ, "k"},
    "v_proj", new Object[] {QKV_PROJ, "v"},
    "gate_proj", new Object[] {GATE_UP_PROJ, 0},
    "up_proj", new Object[] {GATE_UP_PROJ, 1}
  );

  private WeightNames() {
  }

  public static String layer(final int layerIndex) {
    return "model.layers." + layerIndex + ".";
  }

  public static String selfAttn(final int layerIndex) {
    return layer(layerIndex) + "self_attn.";
  }

  /**
   * Qwen3.5 Gated DeltaNet parameter prefix for one layer.
   *
   * @since 1.5.0
   */
  public static String linearAttn(final int layerIndex) {
    return layer(layerIndex) + "linear_attn.";
  }

  public static String mlp(final int layerIndex) {
    return layer(layerIndex) + "mlp.";
  }

  public static String ggufBlk(final int layerIndex) {
    return "blk." + layerIndex + ".";
  }
}
