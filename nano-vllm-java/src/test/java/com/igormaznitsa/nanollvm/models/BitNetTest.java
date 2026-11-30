package com.igormaznitsa.nanollvm.models;

import static com.igormaznitsa.nanollvm.internal.GgufDequant.TYPE_I2_S;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ATTN_SUB_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.DOWN_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.EMBED_TOKENS;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.FFN_SUB_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GATE_UP_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GGUF_OUTPUT_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.GGUF_TOKEN_EMBD;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.INPUT_LAYERNORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.MODEL_NORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.O_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.POST_ATTENTION_LAYERNORM;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.QKV_PROJ_WEIGHT;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ggufBlk;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.layer;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.mlp;
import static com.igormaznitsa.nanollvm.models.internal.WeightNames.selfAttn;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.igormaznitsa.nanollvm.engine.KvCacheArena;
import com.igormaznitsa.nanollvm.exceptions.UnsupportedModelException;
import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.internal.GgufDequant;
import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.models.ModelSupport.Source;
import com.igormaznitsa.nanollvm.models.internal.BitNetForCausalLM;
import com.igormaznitsa.nanollvm.models.internal.BitNetForEmbedding;
import com.igormaznitsa.nanollvm.models.internal.BitNetMath;
import com.igormaznitsa.nanollvm.models.internal.WeightBag;
import com.igormaznitsa.nanollvm.models.internal.WeightNames;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import com.igormaznitsa.nanollvm.tokenizer.Tokenizer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BitNetTest {

  private static WeightBag chatWeights() {
    Map<String, Tensor> bag = new LinkedHashMap<>();
    bag.put(EMBED_TOKENS, constant(0.02f, 16, 8));
    bag.put(MODEL_NORM, constant(1f, 8));
    bag.put(layer(0) + INPUT_LAYERNORM, constant(1f, 8));
    bag.put(layer(0) + POST_ATTENTION_LAYERNORM, constant(1f, 8));
    String attn = selfAttn(0);
    bag.put(attn + QKV_PROJ_WEIGHT, constant(0.02f, 16, 8));
    bag.put(attn + O_PROJ_WEIGHT, constant(0.02f, 8, 8));
    bag.put(attn + ATTN_SUB_NORM, constant(1f, 8));
    bag.put(mlp(0) + GATE_UP_PROJ_WEIGHT, constant(0.02f, 16, 8));
    bag.put(mlp(0) + DOWN_PROJ_WEIGHT, constant(0.02f, 8, 8));
    bag.put(mlp(0) + FFN_SUB_NORM, constant(1f, 8));
    return new WeightBag(bag);
  }

  private static WeightBag embeddingWeights() {
    Map<String, Tensor> bag = new LinkedHashMap<>();
    bag.put(GGUF_TOKEN_EMBD, constant(0.02f, 16, 8));
    bag.put(GGUF_OUTPUT_NORM, constant(1f, 8));
    String blk = ggufBlk(0);
    bag.put(blk + "attn_norm.weight", constant(1f, 8));
    bag.put(blk + "ffn_norm.weight", constant(1f, 8));
    bag.put(blk + "attn_q.weight", constant(0.02f, 8, 8));
    bag.put(blk + "attn_k.weight", constant(0.02f, 4, 8));
    bag.put(blk + "attn_v.weight", constant(0.02f, 4, 8));
    bag.put(blk + "attn_output.weight", constant(0.02f, 8, 8));
    bag.put(blk + "attn_q_norm.weight", constant(1f, 4));
    bag.put(blk + "attn_k_norm.weight", constant(1f, 4));
    bag.put(blk + "attn_q_norm_in.weight", constant(1f, 8));
    bag.put(blk + "attn_k_norm_in.weight", constant(1f, 8));
    bag.put(blk + "attn_v_norm_in.weight", constant(1f, 8));
    bag.put(blk + "attn_output_norm_in.weight", constant(1f, 8));
    bag.put(blk + "ffn_gate.weight", constant(0.02f, 8, 8));
    bag.put(blk + "ffn_up.weight", constant(0.02f, 8, 8));
    bag.put(blk + "ffn_down.weight", constant(0.02f, 8, 8));
    bag.put(blk + "ffn_gate_norm_in.weight", constant(1f, 8));
    bag.put(blk + "ffn_up_norm_in.weight", constant(1f, 8));
    bag.put(blk + "ffn_down_norm_in.weight", constant(1f, 8));
    return new WeightBag(bag);
  }

  private static Tensor constant(final float value, final int... shape) {
    int n = 1;
    for (int dim : shape) {
      n *= dim;
    }
    float[] data = new float[n];
    Arrays.fill(data, value);
    return Tensor.of(data, shape);
  }

  private static byte[] packI2s(final float[] ternary, final float scale) {
    int n = ternary.length;
    int[] codes = new int[n];
    for (int i = 0; i < n; i++) {
      if (ternary[i] > 0.5f) {
        codes[i] = 2;
      } else if (ternary[i] < -0.5f) {
        codes[i] = 0;
      } else {
        codes[i] = 1;
      }
    }
    byte[] packed = new byte[n / 4 + 32];
    int blocks = n / 128;
    for (int block = 0; block < blocks; block++) {
      int base = block * 128;
      for (int groupPos = 0; groupPos < 32; groupPos++) {
        int c0 = codes[base + groupPos];
        int c1 = codes[base + 32 + groupPos];
        int c2 = codes[base + 64 + groupPos];
        int c3 = codes[base + 96 + groupPos];
        packed[block * 32 + groupPos] = (byte) ((c0 << 6) | (c1 << 4) | (c2 << 2) | c3);
      }
    }
    int bits = Float.floatToRawIntBits(scale);
    int tail = n / 4;
    packed[tail] = (byte) bits;
    packed[tail + 1] = (byte) (bits >>> 8);
    packed[tail + 2] = (byte) (bits >>> 16);
    packed[tail + 3] = (byte) (bits >>> 24);
    return packed;
  }

  @Test
  void unpacksFourRowsPerByte() {
    byte[] packed = new byte[] {
      (byte) 0b10100001, (byte) 0b00011000,
      (byte) 0b10010000, (byte) 0b00001010
    };
    float[] rows = BitNetMath.unpackWeight(packed, 2, 2, 1f).toFloatArray();
    assertArrayEquals(new float[] {
      0f, -1f,
      -1f, 1f,
      -1f, 1f,
      -1f, 1f,
      1f, 0f,
      0f, -1f,
      1f, -1f,
      1f, -1f
    }, rows);
  }

  @Test
  void i2sRoundTripKeepsTheTernaryScale() {
    float[] ternary = new float[128];
    for (int i = 0; i < ternary.length; i++) {
      ternary[i] = (i % 3) - 1f;
    }
    byte[] packed = packI2s(ternary, 0.25f);
    ByteBuffer buffer = ByteBuffer.wrap(packed).order(ByteOrder.LITTLE_ENDIAN);
    float[] out = GgufDequant.dequantize(buffer, TYPE_I2_S, ternary.length);
    for (int i = 0; i < ternary.length; i++) {
      assertEquals(ternary[i] * 0.25f, out[i], 0f);
    }
  }

  @Test
  void activationQuantKeepsThePeakAndZeros() {
    float[] quantized = BitNetMath.quantize(Tensor.of(new float[] {3f, -1.5f, 0f}, 3))
      .toFloatArray();
    assertEquals(3f, quantized[0], 1e-4f);
    assertEquals(0f, quantized[2], 0f);
    assertTrue(quantized[1] < 0f);
    float[] zeros = BitNetMath.quantize(Tensor.of(new float[] {0f, 0f}, 2)).toFloatArray();
    assertArrayEquals(new float[] {0f, 0f}, zeros);
  }

  @Test
  void squaredReluDropsTheNegativeGate() {
    float[] product = BitNetMath.reluSquaredAndMul(
      Tensor.of(new float[] {2f, -3f, 4f, 5f}, 4)).toFloatArray();
    assertArrayEquals(new float[] {16f, 0f}, product);
  }

  @Test
  void supportSelectsChatAndQwenEmbedding() {
    Config.HfConfig config = Config.HfConfig.parse("""
      {"model_type":"bitnet","architectures":["BitNetForCausalLM"],"hidden_act":"relu2",
       "hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
       "intermediate_size":8,"vocab_size":16,"tie_word_embeddings":true}
      """);
    assertEquals(WeightNames.ARCH_BITNET, ModelSupport.resolve(config).architectureId());
    assertThrows(UnsupportedModelException.class, () -> ModelSupport.require(config, Source.GGUF));
    assertEquals(
      WeightNames.ARCH_BITNET_EMBEDDING,
      ModelSupport.requireBitnetEmbeddingGguf("qwen3").architectureId());
    assertTrue(ModelSupport.requireBitnetEmbeddingGguf("qwen3").isEmbedding());
    assertThrows(UnsupportedModelException.class,
      () -> ModelSupport.requireBitnetEmbeddingGguf("gemma3"));
  }

  @Test
  void llama3HeaderTemplate(@TempDir final Path dir) throws Exception {
    Files.writeString(dir.resolve("tokenizer_config.json"),
      "{\"eos_token\":\"<|end_of_text|>\",\"bos_token\":\"<|begin_of_text|>\"}", UTF_8);
    Files.writeString(dir.resolve("tokenizer.json"), """
      {"model":{"type":"BPE","vocab":{"<|begin_of_text|>":0,"<|end_of_text|>":1,"<|eot_id|>":2,
        "<|start_header_id|>":3,"<|end_header_id|>":4,"a":5},"merges":[]},
       "added_tokens":[
         {"id":0,"content":"<|begin_of_text|>","special":true},
         {"id":1,"content":"<|end_of_text|>","special":true},
         {"id":2,"content":"<|eot_id|>","special":true},
         {"id":3,"content":"<|start_header_id|>","special":true},
         {"id":4,"content":"<|end_header_id|>","special":true}
       ]}
      """, UTF_8);
    Tokenizer tokenizer = Tokenizer.fromPretrained(dir);
    assertEquals(Tokenizer.ChatFormat.LLAMA3, tokenizer.chatFormat());
    String prompt = tokenizer.applyChatTemplate(
      List.of(
        Map.of("role", "system", "content", "Be brief."),
        Map.of("role", "user", "content", "Hi")),
      true);
    assertTrue(prompt.startsWith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>"));
    assertTrue(prompt.contains("Be brief.<|eot_id|>"));
    assertTrue(prompt.endsWith("<|start_header_id|>assistant<|end_header_id|>\n\n"));
  }

  @Test
  void tinyChatProducesFiniteLogits() {
    Config.HfConfig config = Config.HfConfig.parse("""
      {"model_type":"bitnet","hidden_act":"relu2","hidden_size":8,"num_hidden_layers":1,
       "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"intermediate_size":8,
       "vocab_size":16,"max_position_embeddings":32,"tie_word_embeddings":true}
      """);
    BitNetForCausalLM graph = new BitNetForCausalLM(config, chatWeights());
    assertEquals(WeightNames.ARCH_BITNET, graph.architectureName());
    Context context = new Context();
    try (KvCacheArena kv = new KvCacheArena(1, 4, 16, 1, 4)) {
      context.bindKvCache(kv);
      float[] ids = {1f, 2f};
      context.set(true, new int[] {0, 2}, new int[] {0, 2}, 2, 2, null, null, null,
        new int[] {7, 7});
      float[] logits = graph.computeLogits(
        graph.forward(Tensor.of(ids, 2), Tensor.of(new float[] {0f, 1f}, 2), context),
        context).toFloatArray();
      assertEquals(16, logits.length);
      for (float value : logits) {
        assertTrue(Float.isFinite(value));
      }
    } finally {
      context.clear();
    }
  }

  @Test
  void tinyEmbeddingIsAUnitVector() {
    Config.HfConfig config = Config.HfConfig.parse("""
      {"model_type":"bitnet_embedding","hidden_act":"silu","hidden_size":8,"num_hidden_layers":1,
       "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"intermediate_size":8,
       "vocab_size":16,"max_position_embeddings":32,"tie_word_embeddings":true}
      """);
    float[] vector =
      new BitNetForEmbedding(config, embeddingWeights()).encode(new int[] {1, 2}, null);
    assertEquals(8, vector.length);
    double norm = 0.0;
    for (float value : vector) {
      assertTrue(Float.isFinite(value));
      norm += (double) value * value;
    }
    assertEquals(1.0, Math.sqrt(norm), 1e-5);
  }
}
