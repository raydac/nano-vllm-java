package com.igormaznitsa.nanollvm.models.internal;

import static com.igormaznitsa.nanollvm.models.internal.WeightNames.ARCH_WHISPER;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.beginLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.bind;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.endLayer;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.releaseUnless;
import static com.igormaznitsa.nanollvm.tensor.ActivationWorkspace.unbind;
import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.layers.Conv1d;
import com.igormaznitsa.nanollvm.layers.Linear;
import com.igormaznitsa.nanollvm.layers.Norms.LayerNorm;
import com.igormaznitsa.nanollvm.layers.ScaledDotProductAttention;
import com.igormaznitsa.nanollvm.layers.VocabParallelEmbedding;
import com.igormaznitsa.nanollvm.llm.Config;
import com.igormaznitsa.nanollvm.models.internal.audio.WhisperLogMel;
import com.igormaznitsa.nanollvm.tensor.ActivationWorkspace;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime;
import com.igormaznitsa.nanollvm.tensor.Ops;
import com.igormaznitsa.nanollvm.tensor.Tensor;
import com.igormaznitsa.nanollvm.tokenizer.Tokenizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;
import java.util.stream.IntStream;

/**
 * OpenAI Whisper encoder-decoder ASR from Hugging Face safetensors. Greedy multilingual
 * transcribe, optional {@link Locale} language, 30 s chunking.
 *
 * <p>Decoder steps keep a growing self-attention KV cache so each new token runs one decode step
 * instead of re-encoding the full prefix.
 *
 * @since 1.3.0
 */
public final class WhisperForAsr implements SpeechToText {

  private static final String SOT = "<|startoftranscript|>";
  private static final String EOT = "<|endoftext|>";
  private static final String TRANSCRIBE = "<|transcribe|>";
  private static final String NO_TIMESTAMPS = "<|notimestamps|>";
  private static final Pattern LANGUAGE_TOKEN = Pattern.compile("<\\|[a-z]{2,3}\\|>");

  private final Config.WhisperSpec spec;
  private final Conv1d conv1;
  private final Conv1d conv2;
  private final Tensor encoderPositions;
  private final List<EncoderBlock> encoderBlocks;
  private final LayerNorm encoderNorm;
  private final VocabParallelEmbedding tokenEmbed;
  private final Tensor decoderPositions;
  private final List<DecoderBlock> decoderBlocks;
  private final LayerNorm decoderNorm;
  private final Linear.Row logitsHead;
  private final int hiddenWidth;

  private volatile CachedMask suppressCache;
  private volatile CachedMask languageMaskCache;

  /**
   * Binds encoder/decoder weights. {@code config.whisper()} must be present.
   *
   * @param config  Hugging Face blueprint; must not be {@code null}
   * @param weights Whisper safetensors; must not be {@code null}
   */
  public WhisperForAsr(final Config.HfConfig config, final WeightBag weights) {
    requireNonNull(config, "config");
    requireNonNull(weights, "weights");
    this.spec = requireNonNull(config.whisper(), "whisper spec");
    float eps = config.rmsNormEps();
    this.conv1 = new Conv1d(
      tensor(weights, "model.encoder.conv1.weight"),
      tensor(weights, "model.encoder.conv1.bias"),
      1,
      1);
    this.conv2 = new Conv1d(
      tensor(weights, "model.encoder.conv2.weight"),
      tensor(weights, "model.encoder.conv2.bias"),
      2,
      1);
    this.encoderPositions = tensor(weights, "model.encoder.embed_positions.weight");
    this.encoderBlocks = IntStream.range(0, config.numHiddenLayers())
      .mapToObj(i -> EncoderBlock.load(config, weights, i, eps))
      .toList();
    this.encoderNorm = layerNorm(weights, "model.encoder.layer_norm", eps);
    this.tokenEmbed = new VocabParallelEmbedding(
      tensor(weights, "model.decoder.embed_tokens.weight"));
    this.decoderPositions = tensor(weights, "model.decoder.embed_positions.weight");
    this.decoderBlocks = IntStream.range(0, this.spec.decoderLayers())
      .mapToObj(i -> DecoderBlock.load(config, weights, i, eps))
      .toList();
    this.decoderNorm = layerNorm(weights, "model.decoder.layer_norm", eps);
    this.logitsHead = weights.find("proj_out.weight")
      .or(() -> weights.find("model.decoder.embed_tokens.weight"))
      .map(weight -> new Linear.Row(weight, null))
      .orElseGet(() -> new Linear.Row(this.tokenEmbed.weight(), null));
    this.hiddenWidth = this.tokenEmbed.weight().size(1);
  }

  private static Tensor tensor(final WeightBag weights, final String name) {
    return weights.find(name)
      .or(() -> name.startsWith("model.")
        ? weights.find(name.substring("model.".length()))
        : weights.find("model." + name))
      .orElseThrow(() -> new IllegalArgumentException("missing weight: " + name));
  }

  private static LayerNorm layerNorm(
    final WeightBag weights,
    final String prefix,
    final float eps
  ) {
    return new LayerNorm(
      tensor(weights, prefix + ".weight"),
      tensor(weights, prefix + ".bias"),
      eps);
  }

  private static Linear.Row row(
    final WeightBag weights,
    final String weightName,
    final String biasName
  ) {
    Tensor bias = weights.find(biasName)
      .or(() -> biasName.startsWith("model.")
        ? weights.find(biasName.substring("model.".length()))
        : weights.find("model." + biasName))
      .orElse(null);
    return new Linear.Row(tensor(weights, weightName), bias);
  }

  private static Tensor transposeChannels(final Tensor channelsLength) {
    int channels = channelsLength.size(0);
    int length = channelsLength.size(1);
    float[] src = channelsLength.data();
    int off = channelsLength.offset();
    float[] dst = new float[length * channels];
    for (int t = 0; t < length; t++) {
      for (int c = 0; c < channels; c++) {
        dst[t * channels + c] = src[off + c * length + t];
      }
    }
    return Tensor.of(dst, length, channels);
  }

  private static Tensor firstRows(final Tensor table, final int rows) {
    int dim = table.size(1);
    if (rows > table.size(0)) {
      throw new IllegalArgumentException(
        "sequence length %d exceeds position table %d".formatted(rows, table.size(0)));
    }
    return Tensor.wrap(table.data(), table.offset(), rows, dim);
  }

  private static Tensor positionRow(final Tensor table, final int row) {
    int dim = table.size(1);
    if (row < 0 || row >= table.size(0)) {
      throw new IllegalArgumentException(
        "position %d outside table %d".formatted(row, table.size(0)));
    }
    return Tensor.wrap(table.data(), table.offset() + row * dim, 1, dim);
  }

  private static Tensor lastRow(final Tensor hidden) {
    int dim = hidden.size(1);
    int seq = hidden.size(0);
    return Tensor.wrap(hidden.data(), hidden.offset() + (seq - 1) * dim, 1, dim);
  }

  private static Tensor idsAsFloat(final List<Integer> tokens) {
    float[] ids = new float[tokens.size()];
    for (int i = 0; i < tokens.size(); i++) {
      ids[i] = tokens.get(i);
    }
    return Tensor.of(ids, tokens.size());
  }

  private static Tensor idAsFloat(final int token) {
    return Tensor.of(new float[] {token}, 1);
  }

  private static int requireToken(final Tokenizer tokenizer, final String token) {
    return tokenizer.tokenId(token)
      .orElseThrow(() -> new IllegalStateException("tokenizer missing " + token));
  }

  private static Integer resolveLanguageId(final Tokenizer tokenizer, final Locale language) {
    return WhisperLanguages.tokenCode(language)
      .map(code -> tokenizer.tokenId("<|" + code + "|>")
        .orElseThrow(() -> new IllegalArgumentException(
          "unknown Whisper language: " + language.toLanguageTag())))
      .orElse(null);
  }

  private static boolean allSuppressed(final boolean[] suppress) {
    for (boolean bit : suppress) {
      if (!bit) {
        return false;
      }
    }
    return true;
  }

  private static int argmax(final Tensor logits, final boolean[] suppress) {
    float[] data = logits.data();
    int off = logits.offset();
    int n = logits.size(logits.shape().length - 1);
    int best = 0;
    float bestValue = Float.NEGATIVE_INFINITY;
    for (int i = 0; i < n; i++) {
      if (i < suppress.length && suppress[i]) {
        continue;
      }
      float value = data[off + i];
      if (value > bestValue) {
        bestValue = value;
        best = i;
      }
    }
    return best;
  }

  @Override
  public String architectureName() {
    return ARCH_WHISPER;
  }

  /**
   * {@inheritDoc}
   */
  @Override
  public String transcribe(
    final float[] pcm,
    final int sampleRate,
    final Locale language,
    final Tokenizer tokenizer,
    final MatmulRuntime runtime
  ) {
    requireNonNull(pcm, "pcm");
    requireNonNull(tokenizer, "tokenizer");
    requireNonNull(runtime, "runtime");
    if (sampleRate < 1) {
      throw new IllegalArgumentException("sampleRate must be >= 1");
    }
    float[] at16k = sampleRate == WhisperLogMel.SAMPLE_RATE
      ? pcm
      : WhisperLogMel.resampleLinear(pcm, sampleRate, WhisperLogMel.SAMPLE_RATE);
    if (at16k.length == 0) {
      return "";
    }
    int sot = requireToken(tokenizer, SOT);
    int eot = requireToken(tokenizer, EOT);
    int transcribe = requireToken(tokenizer, TRANSCRIBE);
    int noTimestamps = requireToken(tokenizer, NO_TIMESTAMPS);
    Integer langId = resolveLanguageId(tokenizer, language);
    boolean[] suppress = this.suppressMask(tokenizer, eot);
    StringBuilder text = new StringBuilder();
    for (int origin = 0; origin < at16k.length; origin += WhisperLogMel.CHUNK_SAMPLES) {
      int length = Math.min(WhisperLogMel.CHUNK_SAMPLES, at16k.length - origin);
      String piece = this.transcribeChunk(
        at16k,
        origin,
        length,
        tokenizer,
        sot,
        eot,
        transcribe,
        noTimestamps,
        langId,
        suppress,
        runtime);
      if (!piece.isBlank()) {
        if (!text.isEmpty()) {
          text.append(' ');
        }
        text.append(piece.strip());
      }
    }
    return text.toString();
  }

  private String transcribeChunk(
    final float[] pcm16k,
    final int origin,
    final int length,
    final Tokenizer tokenizer,
    final int sot,
    final int eot,
    final int transcribe,
    final int noTimestamps,
    final Integer langId,
    final boolean[] suppress,
    final MatmulRuntime runtime
  ) {
    Context context = new Context();
    context.bindMatmul(runtime);
    ActivationWorkspace workspace = new ActivationWorkspace();
    bind(workspace);
    try {
      Tensor encoderHidden = this.encode(
        WhisperLogMel.featuresAt16k(pcm16k, origin, length, this.spec.numMelBins(), runtime),
        context);
      List<CrossCache> memory = this.decoderBlocks.stream()
        .map(block -> block.crossCache(encoderHidden, context))
        .toList();
      workspace.recycleAll();
      List<Integer> tokens = new ArrayList<>();
      tokens.add(sot);
      int language = langId != null
        ? langId
        : this.detectLanguage(tokens, memory, context, tokenizer, eot, workspace);
      tokens.add(language);
      tokens.add(transcribe);
      tokens.add(noTimestamps);

      List<SelfCache> selfCaches = this.newSelfCaches();
      int next = this.prefill(tokens, memory, selfCaches, context, suppress);
      workspace.recycleAll();
      int maxTokens = this.spec.maxTargetPositions();
      while (tokens.size() < maxTokens && next != eot) {
        tokens.add(next);
        next = this.decodeStep(next, tokens.size() - 1, memory, selfCaches, context, suppress);
        workspace.recycleAll();
      }
      return tokenizer.decode(tokens.subList(4, tokens.size()), true).strip();
    } finally {
      workspace.recycleAll();
      unbind();
    }
  }

  private Tensor encode(final Tensor logMel, final Context context) {
    beginLayer();
    Tensor hidden = Ops.gelu(this.conv1.forward(logMel, context));
    hidden = Ops.gelu(this.conv2.forward(hidden, context));
    hidden = transposeChannels(hidden);
    hidden = Ops.add(hidden, firstRows(this.encoderPositions, hidden.size(0)));
    endLayer(hidden);
    for (EncoderBlock block : this.encoderBlocks) {
      beginLayer();
      Tensor next = block.forward(hidden, context);
      endLayer(next);
      releaseUnless(hidden, next);
      hidden = next;
    }
    beginLayer();
    Tensor normed = this.encoderNorm.forward(hidden);
    endLayer(normed);
    releaseUnless(hidden, normed);
    return normed;
  }

  private int detectLanguage(
    final List<Integer> prefix,
    final List<CrossCache> memory,
    final Context context,
    final Tokenizer tokenizer,
    final int eot,
    final ActivationWorkspace workspace
  ) {
    boolean[] suppress = this.languageOnlyMask(tokenizer, eot);
    if (allSuppressed(suppress)) {
      throw new IllegalArgumentException(
        "tokenizer has no <|xx|> language token; pass a language");
    }
    List<SelfCache> selfCaches = this.newSelfCaches();
    int detected = this.prefill(prefix, memory, selfCaches, context, suppress);
    workspace.recycleAll();
    return detected;
  }

  private int prefill(
    final List<Integer> tokens,
    final List<CrossCache> memory,
    final List<SelfCache> selfCaches,
    final Context context,
    final boolean[] suppress
  ) {
    Tensor hidden = Ops.add(
      this.tokenEmbed.forward(idsAsFloat(tokens), context),
      firstRows(this.decoderPositions, tokens.size()));
    for (int i = 0; i < this.decoderBlocks.size(); i++) {
      hidden = this.decoderBlocks.get(i).forward(
        hidden, memory.get(i), selfCaches.get(i), 0, context);
    }
    hidden = this.decoderNorm.forward(hidden);
    return argmax(this.logitsHead.forward(lastRow(hidden), context), suppress);
  }

  private int decodeStep(
    final int token,
    final int position,
    final List<CrossCache> memory,
    final List<SelfCache> selfCaches,
    final Context context,
    final boolean[] suppress
  ) {
    Tensor hidden = Ops.add(
      this.tokenEmbed.forward(idAsFloat(token), context),
      positionRow(this.decoderPositions, position));
    for (int i = 0; i < this.decoderBlocks.size(); i++) {
      hidden = this.decoderBlocks.get(i).forward(
        hidden, memory.get(i), selfCaches.get(i), position, context);
    }
    hidden = this.decoderNorm.forward(hidden);
    return argmax(this.logitsHead.forward(hidden, context), suppress);
  }

  private List<SelfCache> newSelfCaches() {
    int capacity = Math.max(16, this.spec.maxTargetPositions());
    return IntStream.range(0, this.decoderBlocks.size())
      .mapToObj(i -> new SelfCache(this.hiddenWidth, capacity))
      .toList();
  }

  private boolean[] suppressMask(final Tokenizer tokenizer, final int eot) {
    int vocab = this.tokenEmbed.numEmbeddings();
    CachedMask cached = this.suppressCache;
    if (cached != null && cached.eot == eot && cached.mask.length == vocab) {
      return cached.mask;
    }
    boolean[] suppress = new boolean[vocab];
    for (int id = 0; id < vocab; id++) {
      if (id == eot) {
        continue;
      }
      String piece = tokenizer.piece(id);
      suppress[id] = piece.startsWith("<|") && piece.endsWith("|>");
    }
    this.suppressCache = new CachedMask(eot, suppress);
    return suppress;
  }

  private boolean[] languageOnlyMask(final Tokenizer tokenizer, final int eot) {
    int vocab = this.tokenEmbed.numEmbeddings();
    CachedMask cached = this.languageMaskCache;
    if (cached != null && cached.eot == eot && cached.mask.length == vocab) {
      return cached.mask;
    }
    boolean[] suppress = new boolean[vocab];
    Arrays.fill(suppress, true);
    for (int id = 0; id < vocab; id++) {
      String piece = tokenizer.piece(id);
      if (piece != null && LANGUAGE_TOKEN.matcher(piece).matches()) {
        suppress[id] = false;
      }
    }
    if (eot >= 0 && eot < suppress.length) {
      suppress[eot] = true;
    }
    this.languageMaskCache = new CachedMask(eot, suppress);
    return suppress;
  }

  @SuppressWarnings("ArrayRecordComponent")
  private record CachedMask(int eot, boolean[] mask) {
  }

  private record EncoderBlock(
    LayerNorm attnNorm,
    Linear.Row qProj,
    Linear.Row kProj,
    Linear.Row vProj,
    Linear.Row oProj,
    ScaledDotProductAttention attn,
    LayerNorm mlpNorm,
    Linear.Row fc1,
    Linear.Row fc2
  ) {
    static EncoderBlock load(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layer,
      final float eps
    ) {
      String p = "model.encoder.layers." + layer + ".";
      float scale = (float) Math.pow(config.headDim(), -0.5);
      return new EncoderBlock(
        layerNorm(weights, p + "self_attn_layer_norm", eps),
        row(weights, p + "self_attn.q_proj.weight", p + "self_attn.q_proj.bias"),
        row(weights, p + "self_attn.k_proj.weight", p + "self_attn.k_proj.bias"),
        row(weights, p + "self_attn.v_proj.weight", p + "self_attn.v_proj.bias"),
        row(weights, p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias"),
        new ScaledDotProductAttention(
          config.numAttentionHeads(), config.headDim(), scale, false),
        layerNorm(weights, p + "final_layer_norm", eps),
        row(weights, p + "fc1.weight", p + "fc1.bias"),
        row(weights, p + "fc2.weight", p + "fc2.bias"));
    }

    Tensor forward(final Tensor hidden, final Context context) {
      Tensor normed = this.attnNorm.forward(hidden);
      Tensor attnOut = this.oProj.forward(
        this.attn.forward(
          this.qProj.forward(normed, context),
          this.kProj.forward(normed, context),
          this.vProj.forward(normed, context),
          context),
        context);
      Tensor residual = Ops.add(hidden, attnOut);
      Tensor mlpIn = this.mlpNorm.forward(residual);
      Tensor mlpOut = this.fc2.forward(Ops.gelu(this.fc1.forward(mlpIn, context)), context);
      return Ops.add(residual, mlpOut);
    }
  }

  private record DecoderBlock(
    LayerNorm selfNorm,
    Linear.Row selfQ,
    Linear.Row selfK,
    Linear.Row selfV,
    Linear.Row selfO,
    ScaledDotProductAttention selfAttn,
    LayerNorm crossNorm,
    Linear.Row crossQ,
    Linear.Row crossK,
    Linear.Row crossV,
    Linear.Row crossO,
    ScaledDotProductAttention crossAttn,
    LayerNorm mlpNorm,
    Linear.Row fc1,
    Linear.Row fc2
  ) {
    static DecoderBlock load(
      final Config.HfConfig config,
      final WeightBag weights,
      final int layer,
      final float eps
    ) {
      String p = "model.decoder.layers." + layer + ".";
      float scale = (float) Math.pow(config.headDim(), -0.5);
      int heads = config.numAttentionHeads();
      int headDim = config.headDim();
      return new DecoderBlock(
        layerNorm(weights, p + "self_attn_layer_norm", eps),
        row(weights, p + "self_attn.q_proj.weight", p + "self_attn.q_proj.bias"),
        row(weights, p + "self_attn.k_proj.weight", p + "self_attn.k_proj.bias"),
        row(weights, p + "self_attn.v_proj.weight", p + "self_attn.v_proj.bias"),
        row(weights, p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias"),
        new ScaledDotProductAttention(heads, headDim, scale, true),
        layerNorm(weights, p + "encoder_attn_layer_norm", eps),
        row(weights, p + "encoder_attn.q_proj.weight", p + "encoder_attn.q_proj.bias"),
        row(weights, p + "encoder_attn.k_proj.weight", p + "encoder_attn.k_proj.bias"),
        row(weights, p + "encoder_attn.v_proj.weight", p + "encoder_attn.v_proj.bias"),
        row(weights, p + "encoder_attn.out_proj.weight", p + "encoder_attn.out_proj.bias"),
        new ScaledDotProductAttention(heads, headDim, scale, false),
        layerNorm(weights, p + "final_layer_norm", eps),
        row(weights, p + "fc1.weight", p + "fc1.bias"),
        row(weights, p + "fc2.weight", p + "fc2.bias"));
    }

    CrossCache crossCache(final Tensor encoderHidden, final Context context) {
      Tensor k = this.crossK.forward(encoderHidden, context);
      Tensor v = this.crossV.forward(encoderHidden, context);
      return new CrossCache(
        this.crossAttn.packHeads(k),
        this.crossAttn.transposeHeads(v),
        k.size(0));
    }

    Tensor forward(
      final Tensor hidden,
      final CrossCache memory,
      final SelfCache selfCache,
      final int queryStartPosition,
      final Context context
    ) {
      Tensor selfIn = this.selfNorm.forward(hidden);
      Tensor query = this.selfQ.forward(selfIn, context);
      Tensor key = this.selfK.forward(selfIn, context);
      Tensor value = this.selfV.forward(selfIn, context);
      selfCache.append(key, value);
      Tensor selfOut = this.selfO.forward(
        this.selfAttn.forward(
          query, selfCache.key(), selfCache.value(), context, queryStartPosition),
        context);
      Tensor afterSelf = Ops.add(hidden, selfOut);
      Tensor crossIn = this.crossNorm.forward(afterSelf);
      Tensor crossOut = this.crossO.forward(
        this.crossAttn.forwardPrepacked(
          this.crossQ.forward(crossIn, context),
          memory.packedKeys(),
          memory.transposedValues(),
          memory.kvLen(),
          context),
        context);
      Tensor afterCross = Ops.add(afterSelf, crossOut);
      Tensor mlpIn = this.mlpNorm.forward(afterCross);
      Tensor mlpOut = this.fc2.forward(Ops.gelu(this.fc1.forward(mlpIn, context)), context);
      return Ops.add(afterCross, mlpOut);
    }
  }

  @SuppressWarnings("ArrayRecordComponent")
  private record CrossCache(float[][] packedKeys, float[][] transposedValues, int kvLen) {
  }

  private static final class SelfCache {
    private final int width;
    private float[] keyData;
    private float[] valueData;
    private int seqLen;

    SelfCache(final int width, final int initialCapacity) {
      this.width = width;
      int cap = Math.max(1, initialCapacity);
      this.keyData = new float[cap * width];
      this.valueData = new float[cap * width];
    }

    void append(final Tensor key, final Tensor value) {
      int rows = key.size(0);
      if (key.size(1) != this.width || value.size(0) != rows || value.size(1) != this.width) {
        throw new IllegalArgumentException("self-cache append shape mismatch");
      }
      this.ensureCapacity(this.seqLen + rows);
      System.arraycopy(
        key.data(), key.offset(), this.keyData, this.seqLen * this.width, rows * this.width);
      System.arraycopy(
        value.data(), value.offset(), this.valueData, this.seqLen * this.width, rows * this.width);
      this.seqLen += rows;
    }

    Tensor key() {
      return Tensor.wrap(this.keyData, 0, this.seqLen, this.width);
    }

    Tensor value() {
      return Tensor.wrap(this.valueData, 0, this.seqLen, this.width);
    }

    private void ensureCapacity(final int neededRows) {
      int needed = Math.multiplyExact(neededRows, this.width);
      if (needed <= this.keyData.length) {
        return;
      }
      int grown = Math.max(needed, Math.multiplyExact(this.keyData.length, 2));
      this.keyData = Arrays.copyOf(this.keyData, grown);
      this.valueData = Arrays.copyOf(this.valueData, grown);
    }
  }
}
