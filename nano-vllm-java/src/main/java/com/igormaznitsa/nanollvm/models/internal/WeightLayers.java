package com.igormaznitsa.nanollvm.models.internal;

import static java.util.Locale.ROOT;

import com.igormaznitsa.nanollvm.internal.Json;
import com.igormaznitsa.nanollvm.layers.Linear;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding;
import com.igormaznitsa.nanollvm.layers.Norms.RotaryEmbedding.Tables;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding.ParallelLMHead;
import com.igormaznitsa.nanollvm.llm.Config;
import java.util.Map;

final class WeightLayers {

  private WeightLayers() {
  }

  static Linear.Row linearRow(final WeightBag weights, final String name) {
    return weights.findPacked(name)
      .map(Linear.Row::new)
      .orElseGet(() -> new Linear.Row(weights.require(name)));
  }

  static VocabParallelEmbedding embedding(final WeightBag weights, final String name) {
    return weights.findPacked(name)
      .map(VocabParallelEmbedding::new)
      .orElseGet(() -> new VocabParallelEmbedding(weights.require(name)));
  }

  static ParallelLMHead tiedLmHead(final VocabParallelEmbedding embed) {
    return embed.isPacked()
      ? new ParallelLMHead(embed.packedWeight())
      : new ParallelLMHead(embed.weight());
  }

  static float ropeTheta(final Config.HfConfig config) {
    float theta = config.ropeTheta();
    Map<String, Object> scaling = config.ropeScaling();
    if (scaling.containsKey("rope_theta")) {
      return Json.asFloat(scaling.get("rope_theta"), theta);
    }
    return theta;
  }

  static RotaryEmbedding rope(
    final Tables ropes,
    final Config.HfConfig config,
    final int headDim,
    final float base
  ) {
    Map<String, Object> scaling = config.ropeScaling();
    if (scaling.isEmpty()) {
      return ropes.get(headDim, headDim, config.maxPositionEmbeddings(), base);
    }
    String rawType = Json.asString(scaling.get("rope_type"));
    if (rawType == null || rawType.isBlank()) {
      rawType = Json.asString(scaling.get("type"));
    }
    if (rawType == null || rawType.isBlank() || "default".equalsIgnoreCase(rawType)) {
      return ropes.get(headDim, headDim, config.maxPositionEmbeddings(), base);
    }
    String type = rawType.toLowerCase(ROOT);
    double factor = Json.asFloat(scaling.get("factor"), 1f);
    if (factor <= 1.0) {
      return ropes.get(headDim, headDim, config.maxPositionEmbeddings(), base);
    }
    int maxPos = config.maxPositionEmbeddings();
    int half = headDim / 2;
    double[] invFreq = new double[half];
    for (int i = 0; i < half; i++) {
      invFreq[i] = 1.0 / Math.pow(base, (2.0 * i) / headDim);
    }
    if ("linear".equals(type)) {
      for (int i = 0; i < half; i++) {
        invFreq[i] /= factor;
      }
      return ropes.getScaled(
        "linear:" + headDim + ":" + maxPos + ":" + base + ":" + factor,
        headDim, headDim, maxPos, base, invFreq, 1.0);
    }
    if ("llama3".equals(type)) {
      double lowFactor = Json.asFloat(scaling.get("low_freq_factor"), 1f);
      double highFactor = Json.asFloat(scaling.get("high_freq_factor"), 4f);
      int origMaxPos = Json.asInt(scaling.get("original_max_position_embeddings"), 8192);
      double lowWavelen = origMaxPos / lowFactor;
      double highWavelen = origMaxPos / highFactor;
      for (int i = 0; i < half; i++) {
        double wavelen = 2.0 * Math.PI / invFreq[i];
        if (wavelen > lowWavelen) {
          invFreq[i] /= factor;
        } else if (wavelen >= highWavelen && highFactor > lowFactor) {
          double smooth = (origMaxPos / wavelen - lowFactor) / (highFactor - lowFactor);
          invFreq[i] = (1.0 - smooth) * (invFreq[i] / factor) + smooth * invFreq[i];
        }
      }
      return ropes.getScaled(
        "llama3:" + headDim + ":" + maxPos + ":" + base + ":" + factor + ":" + lowFactor + ":"
          + highFactor + ":" + origMaxPos,
        headDim, headDim, maxPos, base, invFreq, 1.0);
    }
    if ("yarn".equals(type)) {
      int origMaxPos = Json.asInt(scaling.get("original_max_position_embeddings"), maxPos);
      double betaFast = Json.asFloat(scaling.get("beta_fast"), 32f);
      double betaSlow = Json.asFloat(scaling.get("beta_slow"), 1f);
      double logBase = Math.log(base);
      double low =
        Math.max(0.0, Math.floor(yarnCorrectionDim(betaFast, headDim, origMaxPos, logBase)));
      double high =
        Math.min(half - 1.0, Math.ceil(yarnCorrectionDim(betaSlow, headDim, origMaxPos, logBase)));
      double span = Math.max(high - low, 0.001);
      for (int i = 0; i < half; i++) {
        double ramp = Math.clamp((i - low) / span, 0.0, 1.0);
        invFreq[i] = (invFreq[i] / factor) * ramp + invFreq[i] * (1.0 - ramp);
      }
      double attnFactor = scaling.containsKey("attention_factor")
        ? Json.asFloat(scaling.get("attention_factor"), 1f)
        : 0.1 * Math.log(factor) + 1.0;
      return ropes.getScaled(
        "yarn:" + headDim + ":" + maxPos + ":" + base + ":" + factor + ":" + origMaxPos + ":"
          + betaFast + ":" + betaSlow,
        headDim, headDim, maxPos, base, invFreq, attnFactor);
    }
    return ropes.get(headDim, headDim, maxPos, base);
  }

  private static double yarnCorrectionDim(
    final double numRotations,
    final int dim,
    final int origMaxPos,
    final double logBase
  ) {
    return (dim * Math.log(origMaxPos / (numRotations * 2.0 * Math.PI))) / (2.0 * logBase);
  }
}
