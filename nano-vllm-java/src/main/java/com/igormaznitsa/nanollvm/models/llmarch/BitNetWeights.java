package com.igormaznitsa.nanollvm.models.llmarch;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.chat.LlmListener;
import com.igormaznitsa.nanollvm.chat.LlmListeners;
import com.igormaznitsa.nanollvm.models.internal.BitNetWeight;
import com.igormaznitsa.nanollvm.models.internal.WeightBag;
import com.igormaznitsa.nanollvm.models.llmcontainer.LoadProgress;
import com.igormaznitsa.nanollvm.models.llmcontainer.SafetensorsReader;
import com.igormaznitsa.nanollvm.models.llmcontainer.SafetensorsTransport;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Loads a packed BitNet safetensors folder keeping uint8 ternary projections packed (four ternary
 * rows per byte plus {@code weight_scale}) so a 2B model stays near 1.2 GB instead of expanding to
 * ~12 GB of float32.
 */
final class BitNetWeights {

  private BitNetWeights() {
  }

  static WeightBag readPacked(
    final SafetensorsTransport transport,
    final LlmListener io
  ) throws IOException {
    requireNonNull(transport, "transport");
    LlmListener streams = io == null ? LlmListeners.silent() : io;
    Map<String, List<SafetensorsTransport.TensorRef>> byShard = new LinkedHashMap<>();
    int totalTensors = 0;
    for (SafetensorsTransport.TensorRef ref : transport.tensorIndex()) {
      byShard.computeIfAbsent(ref.shardLabel(), ignored -> new ArrayList<>()).add(ref);
      if (!ref.name().endsWith(".weight_scale")) {
        totalTensors++;
      }
    }
    LoadProgress progress = new LoadProgress("BitNet Weights", Math.max(1, totalTensors), streams);
    Map<String, Object> bag = new LinkedHashMap<>();
    long loadedBytes = 0L;
    try {
      for (var shard : byShard.entrySet()) {
        try (SafetensorsReader reader = transport.openShard(shard.getKey())) {
          Map<String, Float> scales = scales(reader, shard.getValue());
          for (SafetensorsTransport.TensorRef ref : shard.getValue()) {
            if (ref.name().endsWith(".weight_scale")) {
              continue;
            }
            String canonical = ModelLoader.canonicalWeightName(ref.name());
            Object loaded = weight(reader, ref, canonical, scales);
            if (bag.putIfAbsent(canonical, loaded) != null) {
              throw new IllegalStateException("duplicate BitNet weight: " + canonical);
            }
            loadedBytes += ref.byteSize();
            progress.step("%s | %s (%.0f MiB)".formatted(
              shard.getKey(), ref.name(), loadedBytes / (1024.0 * 1024.0)));
          }
        }
      }
      progress.finish("%.0f MiB packed BitNet loaded".formatted(loadedBytes / (1024.0 * 1024.0)));
    } catch (RuntimeException | IOException e) {
      progress.finish("failed");
      throw e;
    }
    if (bag.isEmpty()) {
      throw new IllegalStateException("no BitNet tensors in " + transport.label());
    }
    return new WeightBag(bag);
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

  private static Object weight(
    final SafetensorsReader reader,
    final SafetensorsTransport.TensorRef ref,
    final String canonical,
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
      return new BitNetWeight(
        canonical,
        reader.getRaw(ref.storageName()),
        ref.shape()[0],
        ref.shape()[1],
        scale);
    }
    return reader.getTensor(ref.storageName());
  }
}
