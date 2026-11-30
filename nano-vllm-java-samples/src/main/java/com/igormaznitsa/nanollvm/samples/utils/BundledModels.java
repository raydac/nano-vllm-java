package com.igormaznitsa.nanollvm.samples.utils;

import static com.igormaznitsa.nanollvm.utils.NanoLlvmProps.CONFIG_JSON;
import static com.igormaznitsa.nanollvm.utils.NanoLlvmProps.ENV_MODEL;
import static com.igormaznitsa.nanollvm.utils.NanoLlvmProps.ENV_MODELS_DIR;
import static com.igormaznitsa.nanollvm.utils.NanoLlvmProps.PROP_MODEL;
import static com.igormaznitsa.nanollvm.utils.NanoLlvmProps.PROP_MODELS_DIR;
import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.models.ModelSupport;
import com.igormaznitsa.nanollvm.utils.NanoLlvmProps;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Optional;
import java.util.stream.Stream;

/**
 * Resolves on-disk HuggingFace model directories ({@code .safetensors} or {@code .onnx}) or
 * {@code .gguf} files. Default root is {@code ./models} (see {@code models/download-*.sh}).
 */
public final class BundledModels {

  public static final String DEFAULT_MODELS_DIR = "models";
  public static final String DEFAULT_MODEL_NAME = "Qwen3-0.6B";
  public static final String QWEN3_0_6B = DEFAULT_MODELS_DIR + "/" + DEFAULT_MODEL_NAME;
  /**
   * Jeff v1.2 Qwen3.5-0.8B text folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.5.0
   */
  public static final String JEFF_QWEN35_0_8B = DEFAULT_MODELS_DIR + "/Jeff-Qwen3.5-0.8B";
  public static final String GEMMA3_270M = DEFAULT_MODELS_DIR + "/Gemma3-270M";
  /**
   * Bundled Gemma 4 E2B QAT mobile folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.1.0
   */
  public static final String GEMMA4_E2B_IT_QAT_MOBILE =
    DEFAULT_MODELS_DIR + "/Gemma4-E2B-IT-QAT-Mobile";
  public static final String LFM2_5_2_6B_GGUF =
    DEFAULT_MODELS_DIR + "/LFM2.5-2.6B-Q4_K_M.gguf";
  public static final String ORNITH_1_5_9B_GGUF =
    DEFAULT_MODELS_DIR + "/Ornith-1.5-9B-AD-IQ2_XXS-IQ1_M.gguf";
  /**
   * Bundled gte-small GGUF embedding checkpoint under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.1.0
   */
  public static final String GTE_SMALL_GGUF =
    DEFAULT_MODELS_DIR + "/gte-small.Q2_K.gguf";
  /**
   * Bundled multilingual-e5-small ONNX embedding folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.2.0
   */
  public static final String MULTILINGUAL_E5_SMALL =
    DEFAULT_MODELS_DIR + "/multilingual-e5-small";
  /**
   * Bundled XLM-RoBERTa-base ONNX embedding folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.3.0
   */
  public static final String XLM_ROBERTA_BASE =
    DEFAULT_MODELS_DIR + "/xlm-roberta-base";
  /**
   * Bundled EmbeddingGemma-300M safetensors folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.5.0
   */
  public static final String EMBEDDING_GEMMA_300M =
    DEFAULT_MODELS_DIR + "/EmbeddingGemma-300M";
  /**
   * Packed BitNet b1.58 2B chat folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.6.0
   */
  public static final String BITNET_B1_58_2B =
    DEFAULT_MODELS_DIR + "/bitnet-b1.58-2B-4T";
  /**
   * BitNet 0.6B embedding GGUF under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.6.0
   */
  public static final String BITNET_EMBEDDING_0_6B =
    DEFAULT_MODELS_DIR + "/bitnet-embeddings-0.6b-bf16-i2_s.gguf";
  /**
   * Bundled OpenAI Whisper-base safetensors folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.3.0
   */
  public static final String WHISPER_BASE = DEFAULT_MODELS_DIR + "/whisper-base";
  /**
   * Bundled OpenAI Whisper-tiny safetensors folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.3.0
   */
  public static final String WHISPER_TINY = DEFAULT_MODELS_DIR + "/whisper-tiny";
  /**
   * Bundled Piper Russian Irina medium voice folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.3.0
   */
  public static final String PIPER_RU_IRINA_MEDIUM =
    DEFAULT_MODELS_DIR + "/piper-ru-irina-medium";
  /**
   * Bundled Piper US English Lessac medium voice folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.3.0
   */
  public static final String PIPER_EN_LESSAC_MEDIUM =
    DEFAULT_MODELS_DIR + "/piper-en-lessac-medium";
  /**
   * Bundled Tiny Voca English folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.6.0
   */
  public static final String TINY_VOCA =
    DEFAULT_MODELS_DIR + "/tiny-voca";
  /**
   * Bundled Tiny Voca Russian folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.6.0
   */
  public static final String TINY_VOCA_RU =
    DEFAULT_MODELS_DIR + "/tiny-voca-ru";
  /**
   * Bundled Meta fastText language-id folder ({@code lid.176.bin}) under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.4.0
   */
  public static final String FASTTEXT_LID_176 = DEFAULT_MODELS_DIR + "/fasttext-lid-176";
  /**
   * Bundled Tiny-LLM ONNX folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.1.0
   */
  public static final String TINY_LLM_ONNX = DEFAULT_MODELS_DIR + "/Tiny-LLM-ONNX";
  /**
   * Bundled SmolLM2-135M Instruct ONNX folder under {@link #DEFAULT_MODELS_DIR}.
   *
   * @since 1.1.0
   */
  public static final String SMOLLM2_135M_INSTRUCT_ONNX =
    DEFAULT_MODELS_DIR + "/SmolLM2-135M-Instruct-ONNX";

  private BundledModels() {
  }

  /**
   * Resolution order: CLI path → {@code -Dnanollvm.model} → {@code NANOLLVM_MODEL}
   * → {@code <modelsRoot>/Qwen3-0.6B}.
   */
  public static Path resolveDefault(String... cliArgs) {
    if (cliArgs != null && cliArgs.length > 0 && cliArgs[0] != null && !cliArgs[0].isBlank()) {
      return Path.of(cliArgs[0]).toAbsolutePath().normalize();
    }
    String prop = NanoLlvmProps.systemProperty(PROP_MODEL);
    if (prop != null) {
      return Path.of(prop).toAbsolutePath().normalize();
    }
    String env = NanoLlvmProps.environment(ENV_MODEL);
    if (env != null) {
      return Path.of(env).toAbsolutePath().normalize();
    }
    return require(QWEN3_0_6B);
  }

  /**
   * Models root: {@code -Dnanollvm.models.dir} → {@code NANOLLVM_MODELS_DIR} → {@code ./models}.
   */
  public static Path modelsRoot() {
    String prop = NanoLlvmProps.systemProperty(PROP_MODELS_DIR);
    if (prop != null) {
      return Path.of(prop).toAbsolutePath().normalize();
    }
    String env = NanoLlvmProps.environment(ENV_MODELS_DIR);
    if (env != null) {
      return Path.of(env).toAbsolutePath().normalize();
    }
    return Path.of("").toAbsolutePath().normalize().resolve(DEFAULT_MODELS_DIR);
  }

  public static Path require(final String modelPathOrName) {
    return find(modelPathOrName).orElseThrow(() -> new IllegalStateException(
      "model not found: " + modelPathOrName
        + " (expected under " + modelsRoot() + "). "
        + downloadHint(modelPathOrName)
        + " Or pass a model path / -D" + PROP_MODEL + "=… / " + ENV_MODEL + "."));
  }

  /**
   * English Lessac if present, otherwise Russian Irina.
   */
  public static Path requirePiperVoice() {
    return find(PIPER_EN_LESSAC_MEDIUM)
      .or(() -> find(PIPER_RU_IRINA_MEDIUM))
      .orElseThrow(() -> new IllegalStateException(
        "no Piper voice under " + modelsRoot()
          + ". Run models/download-piper-en-lessac-medium.sh or "
          + "models/download-piper-ru-irina-medium.sh"));
  }

  /**
   * Whisper-tiny if present, otherwise Whisper-base.
   */
  public static Path requireWhisper() {
    return find(WHISPER_TINY)
      .or(() -> find(WHISPER_BASE))
      .orElseThrow(() -> new IllegalStateException(
        "no Whisper checkpoint under " + modelsRoot()
          + ". Run models/download-whisper-tiny.sh or models/download-whisper-base.sh"));
  }

  /**
   * Meta fastText lid.176 folder ({@code lid.176.bin} preferred, or {@code lid.176.ftz}).
   *
   * @since 1.4.0
   */
  public static Path requireFastTextLid() {
    return find(FASTTEXT_LID_176)
      .orElseThrow(() -> new IllegalStateException(
        "no fastText language-id model under " + modelsRoot()
          + ". Run models/download-fasttext-lid-176.sh"));
  }

  /**
   * multilingual-e5-small if present, otherwise gte-small GGUF, otherwise xlm-roberta-base.
   */
  public static Path requireEmbeddingEncoder() {
    return find(MULTILINGUAL_E5_SMALL)
      .or(() -> find(GTE_SMALL_GGUF))
      .or(() -> find(XLM_ROBERTA_BASE))
      .orElseThrow(() -> new IllegalStateException(
        "no BERT embedding checkpoint under " + modelsRoot()
          + ". Run models/download-multilingual-e5-small.sh, "
          + "models/download-gte-small-gguf.sh, or models/download-xlm-roberta-base.sh"));
  }

  /**
   * Smallest local chat demo: Gemma3-270M, else SmolLM2 Instruct ONNX, else Qwen3-0.6B.
   */
  public static Path requireChatDemo() {
    return find(GEMMA3_270M)
      .or(() -> find(SMOLLM2_135M_INSTRUCT_ONNX))
      .or(() -> find(QWEN3_0_6B))
      .orElseThrow(() -> new IllegalStateException(
        "no small chat checkpoint under " + modelsRoot()
          +
          ". Run models/download-gemma3-270m.sh, models/download-smollm2-135m-instruct-onnx.sh, "
          + "or models/download-qwen3-0.6b.sh"));
  }

  /**
   * Chat checkpoint for kernel throughput comparison. Prefers denser safetensors (Qwen3 / Gemma /
   * Jeff) before compact ONNX demos, because TornadoVM tok/s on ~100M models is usually
   * launch-bound rather than compute-bound.
   */
  public static Path requireKernelChatBench() {
    return find(QWEN3_0_6B)
      .or(() -> find(GEMMA3_270M))
      .or(() -> find(JEFF_QWEN35_0_8B))
      .or(() -> find(GEMMA4_E2B_IT_QAT_MOBILE))
      .or(() -> find(SMOLLM2_135M_INSTRUCT_ONNX))
      .or(() -> find(TINY_LLM_ONNX))
      .orElseThrow(() -> new IllegalStateException(
        "no kernel-bench chat checkpoint under " + modelsRoot()
          + ". Prefer models/download-qwen3-0.6b.sh or models/download-gemma3-270m.sh"
          + " (HF license + HF_TOKEN); compact ONNX demos understate TornadoVM."));
  }

  /**
   * {@code true} for compact ONNX chat demos where device-launch overhead dominates GEMV work.
   */
  public static boolean isCompactKernelBenchModel(final Path modelPath) {
    requireNonNull(modelPath, "modelPath");
    Path fileName = modelPath.getFileName();
    String name = (fileName == null ? modelPath : fileName).toString().toLowerCase(Locale.ROOT);
    return name.contains("smollm") || name.contains("tiny-llm");
  }

  /**
   * {@code true} for US-English Lessac-style Piper folder names.
   */
  public static boolean isEnglishPiperVoice(final Path modelDir) {
    requireNonNull(modelDir, "modelDir");
    Path fileName = modelDir.getFileName();
    String name = (fileName == null ? modelDir : fileName).toString().toLowerCase(Locale.ROOT);
    return name.contains("-en-") || name.contains("lessac");
  }

  /**
   * {@code true} when E5 checkpoints expect a {@code query: } prefix on non-passage text.
   */
  public static boolean usesE5QueryPrefix(final Path modelPath) {
    requireNonNull(modelPath, "modelPath");
    Path fileName = modelPath.getFileName();
    String name = (fileName == null ? modelPath : fileName).toString().toLowerCase(Locale.ROOT);
    return name.contains("e5");
  }

  /**
   * Default TTS prompt for a Piper folder ({@code Hello world} for Lessac, Russian otherwise).
   */
  public static String defaultPiperText(final Path modelDir) {
    return isEnglishPiperVoice(modelDir) ? "Hello world" : "Привет, мир";
  }

  /**
   * Resolves a checkpoint path or well-known bundled name under {@link #modelsRoot()}.
   *
   * @param modelPathOrName absolute/relative path, {@code Qwen3-0.6B}, {@code Gemma3-270M},
   *                        {@code Gemma4-E2B-IT-QAT-Mobile}, {@code Tiny-LLM-ONNX},
   *                        {@code SmolLM2-135M-Instruct-ONNX}, {@code LFM2.5-2.6B-Q4_K_M.gguf},
   *                        {@code multilingual-e5-small}, {@code xlm-roberta-base},
   *                        {@code EmbeddingGemma-300M},
   *                        {@code whisper-base}, {@code whisper-tiny},
   *                        {@code piper-en-lessac-medium}, {@code piper-ru-irina-medium},
   *                        or {@code models/…}
   */
  public static Optional<Path> find(final String modelPathOrName) {
    if (modelPathOrName == null || modelPathOrName.isBlank()) {
      return Optional.empty();
    }
    String key = modelPathOrName.strip();
    Path asPath = Path.of(key);
    if (asPath.isAbsolute() && isModel(asPath)) {
      return Optional.of(asPath.normalize());
    }

    if (key.startsWith("/")) {
      key = key.substring(1);
    }

    Path cwd = Path.of("").toAbsolutePath().normalize();
    Path root = modelsRoot();
    String bare = stripModelsPrefix(key);

    Path[] candidates = {
      root.resolve(bare),
      cwd.resolve(key),
      cwd.resolve(DEFAULT_MODELS_DIR).resolve(bare),
    };
    for (Path candidate : candidates) {
      if (isModel(candidate)) {
        return Optional.of(candidate.toAbsolutePath().normalize());
      }
    }
    return Optional.empty();
  }

  private static String downloadHint(final String modelPathOrName) {
    String key = stripModelsPrefix(modelPathOrName.strip());
    String script = switch (key) {
      case DEFAULT_MODEL_NAME -> "models/download-qwen3-0.6b.sh";
      case "Jeff-Qwen3.5-0.8B" -> "models/download-jeff-qwen3.5-0.8b.sh";
      case "Gemma3-270M" -> "models/download-gemma3-270m.sh (HF license + HF_TOKEN)";
      case "Gemma4-E2B-IT-QAT-Mobile" -> "models/download-gemma4-e2b-qat-mobile.sh";
      case "LFM2.5-2.6B-Q4_K_M.gguf" -> "models/download-lfm2.5-2.6b-gguf.sh";
      case "Ornith-1.5-9B-AD-IQ2_XXS-IQ1_M.gguf" -> "models/download-ornith-1.5-9b-gguf.sh";
      case "gte-small.Q2_K.gguf" -> "models/download-gte-small-gguf.sh";
      case "multilingual-e5-small" -> "models/download-multilingual-e5-small.sh";
      case "xlm-roberta-base" -> "models/download-xlm-roberta-base.sh";
      case "EmbeddingGemma-300M" ->
        "models/download-embeddinggemma-300m.sh (HF license + HF_TOKEN)";
      case "whisper-base" -> "models/download-whisper-base.sh";
      case "whisper-tiny" -> "models/download-whisper-tiny.sh";
      case "piper-en-lessac-medium" -> "models/download-piper-en-lessac-medium.sh";
      case "piper-ru-irina-medium" -> "models/download-piper-ru-irina-medium.sh";
      case "tiny-voca" -> "models/download-tiny-voca.sh";
      case "tiny-voca-ru" -> "models/download-tiny-voca-ru.sh";
      case "fasttext-lid-176" -> "models/download-fasttext-lid-176.sh";
      case "Tiny-LLM-ONNX" -> "models/download-tiny-llm-onnx.sh";
      case "SmolLM2-135M-Instruct-ONNX" -> "models/download-smollm2-135m-instruct-onnx.sh";
      default -> null;
    };
    return script == null
      ? "Run the matching models/download-*.sh (see models/README.md)."
      : "Run " + script + ".";
  }

  private static String stripModelsPrefix(final String key) {
    if (key.startsWith(DEFAULT_MODELS_DIR + "/")) {
      return key.substring(DEFAULT_MODELS_DIR.length() + 1);
    }
    return key;
  }

  private static boolean isModel(final Path path) {
    return isGgufFile(path) || isHfModelDir(path) || isDirWithGguf(path)
      || ModelSupport.isSynthesisCheckpoint(path)
      || ModelSupport.isTinyVocaCheckpoint(path)
      || ModelSupport.isClassificationCheckpoint(path);
  }

  private static boolean isGgufFile(final Path path) {
    return Files.isRegularFile(path)
      && path.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".gguf");
  }

  private static boolean isHfModelDir(final Path dir) {
    return Files.isDirectory(dir)
      && Files.isRegularFile(dir.resolve(CONFIG_JSON))
      && (hasSafetensors(dir) || hasOnnx(dir));
  }

  private static boolean isDirWithGguf(final Path dir) {
    if (!Files.isDirectory(dir)) {
      return false;
    }
    try (Stream<Path> stream = Files.list(dir)) {
      return stream.anyMatch(BundledModels::isGgufFile);
    } catch (Exception e) {
      return false;
    }
  }

  private static boolean hasSafetensors(final Path dir) {
    try (var stream = Files.list(dir)) {
      return stream.anyMatch(p -> p.getFileName().toString().endsWith(".safetensors"));
    } catch (Exception e) {
      return false;
    }
  }

  private static boolean hasOnnx(final Path dir) {
    if (Files.isRegularFile(dir.resolve("model.onnx"))
      || Files.isRegularFile(dir.resolve("model_fp16.onnx"))
      || Files.isRegularFile(dir.resolve("onnx").resolve("model.onnx"))
      || Files.isRegularFile(dir.resolve("onnx").resolve("model_fp16.onnx"))) {
      return true;
    }
    try (var stream = Files.list(dir)) {
      if (stream.anyMatch(
        p -> p.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx"))) {
        return true;
      }
    } catch (Exception ignored) {
      // fall through
    }
    Path onnxDir = dir.resolve("onnx");
    if (!Files.isDirectory(onnxDir)) {
      return false;
    }
    try (var stream = Files.list(onnxDir)) {
      return stream.anyMatch(
        p -> p.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx"));
    } catch (Exception e) {
      return false;
    }
  }
}
