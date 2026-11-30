package com.igormaznitsa.nanollvm.models.llmarch;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.models.internal.BitNetMath;
import com.igormaznitsa.nanollvm.models.llmcontainer.SafetensorsReader;
import com.igormaznitsa.nanollvm.models.llmcontainer.SafetensorsTransport;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Expands a packed BitNet safetensors folder into dense float matrices. Each uint8 projection is
 * four ternary rows per byte, multiplied by its {@code weight_scale}. The loader then fuses Q/K/V
 * and gate/up the same way as Llama.
 */
final class BitNetWeights {

  private BitNetWeights() {
  }

  static Map<String, Tensor> read(final SafetensorsTransport transport) throws IOException {
    requireNonNull(transport, "transport");
    Map<String, List<SafetensorsTransport.TensorRef>> byShard = new LinkedHashMap<>();
    for (SafetensorsTransport.TensorRef ref : transport.tensorIndex()) {
      byShard.computeIfAbsent(ref.shardLabel(), ignored -> new ArrayList<>()).add(ref);
    }
    Map<String, Tensor> named = new LinkedHashMap<>();
    for (var shard : byShard.entrySet()) {
      try (SafetensorsReader reader = transport.openShard(shard.getKey())) {
        Map<String, Float> scales = scales(reader, shard.getValue());
        for (SafetensorsTransport.TensorRef ref : shard.getValue()) {
          if (ref.name().endsWith(".weight_scale")) {
            continue;
          }
          named.put(ref.name(), tensor(reader, ref, scales));
        }
      }
    }
    if (named.isEmpty()) {
      throw new IllegalStateException("no BitNet tensors in " + transport.label());
    }
    return named;
  }

  private static Map<String, Float> scales(
    final SafetensorsReader reader,
    final List<SafetensorsTransport.TensorRef> refs
  ) {
    Map<String, Float> scales = new LinkedHashMap<>();
    for (SafetensorsTransport.TensorRef ref : refs) {
      if (!ref.name().endsWith(".weight_scale")) {
        continue;
      }
      Tensor scale = reader.getTensor(ref.storageName());
      if (scale.numel() != 1) {
        throw new IllegalArgumentException(ref.name() + " must be a scalar");
      }
      String weight = ref.name().substring(0, ref.name().length() - ".weight_scale".length())
        + ".weight";
      scales.put(weight, scale.data()[scale.offset()]);
    }
    return scales;
  }

  private static Tensor tensor(
    final SafetensorsReader reader,
    final SafetensorsTransport.TensorRef ref,
    final Map<String, Float> scales
  ) {
    if (ref.name().endsWith("_proj.weight")) {
      if (!"U8".equals(ref.dtype())) {
        throw new IllegalArgumentException(
          "BitNet projection " + ref.name() + " is " + ref.dtype()
            + ". Load the packed checkpoint (uint8 weights and weight_scale), "
            + "not the bf16 master weights.");
      }
      Float scale = scales.get(ref.name());
      if (scale == null) {
        throw new IllegalArgumentException("missing weight_scale for " + ref.name());
      }
      if (ref.shape().length != 2) {
        throw new IllegalArgumentException(ref.name() + " must be a matrix");
      }
      return BitNetMath.unpackWeight(
        reader.getRaw(ref.storageName()), ref.shape()[0], ref.shape()[1], scale);
    }
    return reader.getTensor(ref.storageName());
  }
}
