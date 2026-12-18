package com.igormaznitsa.nanollvm.samples;

import com.igormaznitsa.nanollvm.chat.LlmListeners;
import com.igormaznitsa.nanollvm.llm.LLM;
import com.igormaznitsa.nanollvm.llm.SamplingParams;
import com.igormaznitsa.nanollvm.models.LlmModel;
import com.igormaznitsa.nanollvm.models.LlmModelFactory;
import com.igormaznitsa.nanollvm.samples.utils.BenchProfiler;
import com.igormaznitsa.nanollvm.samples.utils.BundledModels;
import com.igormaznitsa.nanollvm.utils.NanoLlvmProps;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.Set;
import java.util.stream.IntStream;

public final class Bench {

  static final String PROP_MAX_INPUT = "nanollvm.bench.maxInput";
  static final String PROP_MAX_OUTPUT = "nanollvm.bench.maxOutput";
  private static final String PROP_THREADS = "nanollvm.cpu.threads";
  private static final String PROP_WARMUPS = "nanollvm.bench.warmups";
  private static final String PROP_RUNS = "nanollvm.bench.runs";

  private static final int KV_BLOCK_SIZE = 256;
  private static final String PROMPT_WORDS = """
    In the library, a student opened a book about rivers, forests, and mountains.
    The author described how water travels from the hills to the sea, changing the land along
    the way. After reading, the student wrote a short summary and discussed what they learned
    with a friend.
    """;

  private Bench() {
  }

  public static void main(final String[] args) {
    Path path = BundledModels.resolveDefault(args);
    int numSeqs = args.length > 1 ? Integer.parseInt(args[1]) : 8;
    if (numSeqs < 1) {
      throw new IllegalArgumentException("Sequence count must be >= 1");
    }

    int input = inclusiveLimit(PROP_MAX_INPUT, 128, 16);
    int output = inclusiveLimit(PROP_MAX_OUTPUT, 64, 8);
    int threads = inclusiveLimit(PROP_THREADS, Runtime.getRuntime().availableProcessors(), 1);
    int warmups = inclusiveLimit(PROP_WARMUPS, 2, 0);
    int runs = inclusiveLimit(PROP_RUNS, 5, 1);
    int maxModelLen = Math.addExact(input, output);
    int kvBlocks = Math.multiplyExact(numSeqs, Math.ceilDiv(maxModelLen, KV_BLOCK_SIZE));
    System.out.printf(Locale.ROOT,
      "Bench: %s, %d seqs, %d prompt tokens, %d max new tokens, %d threads, %d warmups, %d runs%n",
      path, numSeqs, input, output, threads, warmups, runs);

    try (LlmModel model = LlmModelFactory.make(path, LlmListeners.toSystem());
         LLM llm = LLM.builder(model)
           .maxModelLen(maxModelLen)
           .maxNumSeqs(numSeqs)
           .kvcacheBlockSize(KV_BLOCK_SIZE)
           .numKvcacheBlocks(kvBlocks)
           .cpuThreads(threads)
           .listen(LlmListeners.toSystem())
           .build()) {
      List<Integer> vocabulary = llm.tokenizer().encode(PROMPT_WORDS);
      List<List<List<Integer>>> batches = IntStream.range(0, Math.addExact(warmups, runs))
        .mapToObj(i -> prompts(vocabulary, numSeqs, input, i))
        .toList();
      SamplingParams params = SamplingParams.builder().deterministic().maxTokens(output)
        .ignoreEos(true).build();
      for (int i = 0; i < warmups; i++) {
        llm.generateTokenIds(batches.get(i), params);
      }

      try (BenchProfiler profile = BenchProfiler.open()) {
        for (int i = 0; i < runs; i++) {
          measure(llm, batches.get(warmups + i), params, i + 1);
        }
      }
    }
  }

  static List<List<Integer>> prompts(
    final List<Integer> vocabulary, final int sequences, final int length, final int round
  ) {
    return IntStream.range(0, sequences)
      .mapToObj(i -> new Random(((long) round << 32) | i).ints(length, 0, vocabulary.size())
        .map(vocabulary::get)
        .boxed()
        .toList())
      .toList();
  }

  private static void measure(final LLM llm, final List<List<Integer>> prompts,
                              final SamplingParams params, final int run) {
    TokenTiming timing = new TokenTiming(prompts.size());
    long started = System.nanoTime();
    List<LLM.GenerationOutput> outputs = llm.generateTokenIds(prompts, params,
      (LLM.TokenEvent event) -> timing.recordToken(event.seqId(), System.nanoTime() - started));
    double seconds = (System.nanoTime() - started) / 1e9;
    int checksum = outputs.stream().map(LLM.GenerationOutput::tokenIds).toList().hashCode();
    System.out.printf(Locale.ROOT,
      "Run %d: %d tokens, first %.2f ms, all first %.2f ms, decode %.2f tok/s, total %.3f s, "
        + "ids %08x%n",
      run, timing.emitted, timing.first / 1e6, timing.allFirst / 1e6, timing.decodeRate(), seconds,
      checksum);
  }

  static final class TokenTiming {

    private final int sequences;
    private final Set<Integer> seen = new HashSet<>();
    private long first;
    private long allFirst;
    private long last;
    private int emitted;
    private int decoded;

    TokenTiming(final int sequences) {
      this.sequences = sequences;
    }

    void recordToken(final int sequenceId, final long elapsedNanos) {
      if (this.emitted++ == 0) {
        this.first = elapsedNanos;
      }
      if (this.seen.size() < this.sequences) {
        if (this.seen.add(sequenceId) && this.seen.size() == this.sequences) {
          this.allFirst = elapsedNanos;
        }
      } else {
        this.decoded++;
      }
      this.last = elapsedNanos;
    }

    double decodeRate() {
      return this.decoded == 0 || this.last == this.allFirst
        ? 0d : this.decoded * 1e9 / (this.last - this.allFirst);
    }
  }

  static int inclusiveLimit(final String key, final int fallback, final int minimum) {
    String raw = NanoLlvmProps.systemProperty(key);
    int value = raw == null ? fallback : Integer.parseInt(raw.strip());
    if (value < minimum) {
      throw new IllegalArgumentException("%s must be >= %d".formatted(key, minimum));
    }
    return value;
  }
}
