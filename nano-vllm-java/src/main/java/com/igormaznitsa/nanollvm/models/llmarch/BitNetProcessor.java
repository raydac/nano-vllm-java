package com.igormaznitsa.nanollvm.models.llmarch;

import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ARCH_BITNET;
import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.chat.LlmListener;
import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.models.internal.BitNetForCausalLM;
import com.igormaznitsa.nanollvm.models.internal.CausalLM;
import com.igormaznitsa.nanollvm.models.internal.WeightBag;
import com.igormaznitsa.nanollvm.models.llmcontainer.ContainerTransport;
import com.igormaznitsa.nanollvm.models.llmcontainer.SafetensorsTransport;
import java.io.IOException;

/**
 * BitNet b1.58 chat from a packed Hugging Face safetensors folder.
 *
 * @since 1.6.0
 */
final class BitNetProcessor extends CausalArchitecture {

  static final BitNetProcessor INSTANCE = new BitNetProcessor();

  private BitNetProcessor() {
  }

  @Override
  public String architectureId() {
    return ARCH_BITNET;
  }

  @Override
  public WeightBag fill(
    final ContainerTransport transport,
    final ModelBinding.BoundModel bound,
    final LlmListener io,
    final boolean allowUnpackGguf
  ) throws IOException {
    if (!(requireNonNull(transport, "transport") instanceof SafetensorsTransport safetensors)) {
      throw new IllegalArgumentException(
        "BitNet chat loads from a Hugging Face safetensors folder");
    }
    return ModelLoader.assembleFromNamedTensors(
      BitNetWeights.read(safetensors),
      safetensors.label(),
      bound.config(),
      bound.schema(),
      io);
  }

  @Override
  public CausalLM createCausal(final Config.HfConfig config, final WeightBag weights) {
    return new BitNetForCausalLM(config, weights);
  }
}
