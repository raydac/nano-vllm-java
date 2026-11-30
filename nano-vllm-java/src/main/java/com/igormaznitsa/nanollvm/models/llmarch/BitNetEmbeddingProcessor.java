package com.igormaznitsa.nanollvm.models.llmarch;

import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ARCH_BITNET_EMBEDDING;

import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.models.ModelSupport;
import com.igormaznitsa.nanollvm.models.internal.BitNetForEmbedding;
import com.igormaznitsa.nanollvm.models.internal.EmbeddingEncoder;
import com.igormaznitsa.nanollvm.models.internal.WeightBag;
import com.igormaznitsa.nanollvm.models.llmarch.ModelBinding.BoundModel;
import com.igormaznitsa.nanollvm.models.llmcontainer.ContainerCatalog;

/**
 * BitNet text embeddings from an I2_S GGUF on a Qwen3 backbone.
 *
 * @since 1.6.0
 */
final class BitNetEmbeddingProcessor extends EmbeddingArchitecture {

  static final BitNetEmbeddingProcessor INSTANCE = new BitNetEmbeddingProcessor();

  private BitNetEmbeddingProcessor() {
  }

  @Override
  public String architectureId() {
    return ARCH_BITNET_EMBEDDING;
  }

  @Override
  public BoundModel bind(final ContainerCatalog catalog, final ModelSupport.Selection selected) {
    return this.bindGguf(selected, catalog, GgufConfigs.bitnetEmbedding(catalog));
  }

  @Override
  public EmbeddingEncoder createEmbedding(final Config.HfConfig config, final WeightBag weights) {
    return new BitNetForEmbedding(config, weights);
  }
}
