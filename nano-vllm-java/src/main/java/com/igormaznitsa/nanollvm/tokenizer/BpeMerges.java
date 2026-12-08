package com.igormaznitsa.nanollvm.tokenizer;

import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.Objects.requireNonNull;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;

/**
 * BPE merge ranks.
 *
 * @since 1.2.0
 */
final class BpeMerges {

  private static final int HEAP_THRESHOLD = 16;

  private final Map<String, Integer> ranks;

  BpeMerges(final Map<String, Integer> ranks) {
    this.ranks = Map.copyOf(requireNonNull(ranks, "ranks"));
  }

  static List<Integer> mergeByScore(
    final List<String> symbols,
    final TokenVocab vocab,
    final float[] scores
  ) {
    int n = symbols.size();
    if (n == 0) {
      return List.of();
    }
    if (n == 1) {
      Integer id = vocab.id(symbols.getFirst());
      return id == null ? List.of() : List.of(id);
    }
    String[] sym = symbols.toArray(new String[n]);
    int[] prev = new int[n];
    int[] next = new int[n];
    int[] version = new int[n];
    boolean[] alive = new boolean[n];
    for (int i = 0; i < n; i++) {
      prev[i] = i - 1;
      next[i] = i + 1 < n ? i + 1 : -1;
      alive[i] = true;
    }

    PriorityQueue<ScorePair> heap = new PriorityQueue<>(n);
    for (int i = 0; i + 1 < n; i++) {
      enqueueScorePair(heap, sym, i, i + 1, 0, 0, vocab, scores);
    }
    while (!heap.isEmpty()) {
      ScorePair top = heap.poll();
      int left = top.left;
      int right = top.right;
      if (!alive[left] || !alive[right] || next[left] != right
        || version[left] != top.leftVersion || version[right] != top.rightVersion) {
        continue;
      }
      sym[left] = sym[left] + sym[right];
      alive[right] = false;
      int after = next[right];
      next[left] = after;
      if (after >= 0) {
        prev[after] = left;
      }
      version[left]++;
      int before = prev[left];
      if (before >= 0) {
        enqueueScorePair(heap, sym, before, left, version[before], version[left], vocab, scores);
      }
      if (after >= 0) {
        enqueueScorePair(heap, sym, left, after, version[left], version[after], vocab, scores);
      }
    }

    List<Integer> ids = new ArrayList<>(n);
    for (int i = 0; i >= 0; i = next[i]) {
      Integer id = vocab.id(sym[i]);
      if (id != null) {
        ids.add(id);
      }
    }
    return ids;
  }

  private static void enqueueScorePair(
    final PriorityQueue<ScorePair> heap,
    final String[] sym,
    final int left,
    final int right,
    final int leftVersion,
    final int rightVersion,
    final TokenVocab vocab,
    final float[] scores
  ) {
    Integer id = vocab.id(sym[left] + sym[right]);
    if (id == null || id < 0 || id >= scores.length) {
      return;
    }
    heap.add(new ScorePair(scores[id], left, right, leftVersion, rightVersion));
  }

  private static void appendFallback(
    final List<Integer> ids,
    final String piece,
    final TokenVocab vocab,
    final boolean metaspaceBytes
  ) {
    if (metaspaceBytes) {
      for (byte b : piece.getBytes(UTF_8)) {
        Integer bid = vocab.id("<0x%02X>".formatted(b & 0xFF));
        if (bid != null) {
          ids.add(bid);
        }
      }
      return;
    }
    for (int i = 0; i < piece.length(); ) {
      int cp = piece.codePointAt(i);
      String symbol = new String(Character.toChars(cp));
      Integer bid = vocab.id(symbol);
      if (bid == null) {
        for (byte b : symbol.getBytes(UTF_8)) {
          Integer bb = vocab.id(Gpt2Bytes.symbol(b & 0xFF));
          if (bb != null) {
            ids.add(bb);
          }
        }
      } else {
        ids.add(bid);
      }
      i += Character.charCount(cp);
    }
  }

  List<String> merge(final List<String> tokens) {
    int n = tokens.size();
    if (n == 0) {
      return List.of();
    }
    if (n == 1) {
      return List.of(tokens.getFirst());
    }
    if (n <= HEAP_THRESHOLD) {
      return this.mergeShort(tokens);
    }
    return this.mergeWithHeap(tokens);
  }

  private List<String> mergeShort(final List<String> tokens) {
    int len = tokens.size();
    String[] word = tokens.toArray(new String[len]);
    while (len > 1) {
      int bestRank = Integer.MAX_VALUE;
      int bestIndex = -1;
      for (int i = 0; i < len - 1; i++) {
        Integer rank = this.ranks.get(word[i] + " " + word[i + 1]);
        if (rank != null && rank < bestRank) {
          bestRank = rank;
          bestIndex = i;
        }
      }
      if (bestIndex < 0) {
        break;
      }
      word[bestIndex] = word[bestIndex] + word[bestIndex + 1];
      int tail = len - bestIndex - 2;
      if (tail > 0) {
        System.arraycopy(word, bestIndex + 2, word, bestIndex + 1, tail);
      }
      len--;
    }
    List<String> result = new ArrayList<>(len);
    for (int i = 0; i < len; i++) {
      result.add(word[i]);
    }
    return result;
  }

  private List<String> mergeWithHeap(final List<String> tokens) {
    int n = tokens.size();
    String[] sym = tokens.toArray(new String[n]);
    int[] prev = new int[n];
    int[] next = new int[n];
    int[] version = new int[n];
    boolean[] alive = new boolean[n];
    for (int i = 0; i < n; i++) {
      prev[i] = i - 1;
      next[i] = i + 1 < n ? i + 1 : -1;
      alive[i] = true;
    }

    PriorityQueue<RankPair> heap = new PriorityQueue<>(n);
    for (int i = 0; i + 1 < n; i++) {
      this.enqueueRankPair(heap, sym, i, i + 1, 0, 0);
    }
    while (!heap.isEmpty()) {
      RankPair top = heap.poll();
      int left = top.left;
      int right = top.right;
      if (!alive[left] || !alive[right] || next[left] != right
        || version[left] != top.leftVersion || version[right] != top.rightVersion) {
        continue;
      }
      sym[left] = sym[left] + sym[right];
      alive[right] = false;
      int after = next[right];
      next[left] = after;
      if (after >= 0) {
        prev[after] = left;
      }
      version[left]++;
      int before = prev[left];
      if (before >= 0) {
        this.enqueueRankPair(heap, sym, before, left, version[before], version[left]);
      }
      if (after >= 0) {
        this.enqueueRankPair(heap, sym, left, after, version[left], version[after]);
      }
    }

    List<String> result = new ArrayList<>();
    for (int i = 0; i >= 0; i = next[i]) {
      result.add(sym[i]);
    }
    return result;
  }

  private void enqueueRankPair(
    final PriorityQueue<RankPair> heap,
    final String[] sym,
    final int left,
    final int right,
    final int leftVersion,
    final int rightVersion
  ) {
    Integer rank = this.ranks.get(sym[left] + " " + sym[right]);
    if (rank != null) {
      heap.add(new RankPair(rank, left, right, leftVersion, rightVersion));
    }
  }

  List<Integer> toIds(
    final List<String> merged,
    final TokenVocab vocab,
    final boolean byteFallback,
    final boolean metaspaceBytes
  ) {
    List<Integer> ids = new ArrayList<>(merged.size());
    for (String piece : merged) {
      Integer id = vocab.id(piece);
      if (id != null) {
        ids.add(id);
      } else if (byteFallback) {
        appendFallback(ids, piece, vocab, metaspaceBytes);
      }
    }
    return ids;
  }

  private record RankPair(int rank, int left, int right, int leftVersion, int rightVersion)
    implements Comparable<RankPair> {
    @Override
    public int compareTo(final RankPair other) {
      int byRank = Integer.compare(this.rank, other.rank);
      return byRank != 0 ? byRank : Integer.compare(this.left, other.left);
    }
  }

  private record ScorePair(float score, int left, int right, int leftVersion, int rightVersion)
    implements Comparable<ScorePair> {
    @Override
    public int compareTo(final ScorePair other) {
      int byScore = Float.compare(other.score, this.score);
      return byScore != 0 ? byScore : Integer.compare(this.left, other.left);
    }
  }
}
