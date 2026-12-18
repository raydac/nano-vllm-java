package com.igormaznitsa.nanollvm.samples;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;

class BenchTest {

  @Test
  void fixedLengthPromptsRepeatAcrossProcessesButChangeBetweenRuns() {
    List<Integer> vocabulary = List.of(1, 2, 3, 4, 5);
    List<List<Integer>> prompts = Bench.prompts(vocabulary, 2, 256, 1);
    assertEquals(List.of(256, 256), prompts.stream().map(List::size).toList());
    assertEquals(prompts, Bench.prompts(vocabulary, 2, 256, 1));
    assertNotEquals(prompts, Bench.prompts(vocabulary, 2, 256, 2));
    assertNotEquals(prompts.getFirst(), prompts.getLast());
  }

  @Test
  void decodeThroughputStartsAfterEachSequenceEmitsItsFirstToken() {
    Bench.TokenTiming timing = new Bench.TokenTiming(2);
    timing.recordToken(13, 100_000_000L);
    timing.recordToken(13, 120_000_000L);
    timing.recordToken(19, 200_000_000L);
    assertEquals(0d, timing.decodeRate());
    timing.recordToken(13, 225_000_000L);
    timing.recordToken(19, 250_000_000L);
    assertEquals(40d, timing.decodeRate());
  }

  @Test
  void unsetLimitKeepsTheDefault() {
    String previous = System.getProperty(Bench.PROP_MAX_INPUT);
    System.clearProperty(Bench.PROP_MAX_INPUT);
    try {
      assertEquals(128, Bench.inclusiveLimit(Bench.PROP_MAX_INPUT, 128, 16));
    } finally {
      if (previous == null) {
        System.clearProperty(Bench.PROP_MAX_INPUT);
      } else {
        System.setProperty(Bench.PROP_MAX_INPUT, previous);
      }
    }
  }

  @Test
  void configuredLimitReplacesTheDefault() {
    System.setProperty(Bench.PROP_MAX_OUTPUT, "32");
    try {
      assertEquals(32, Bench.inclusiveLimit(Bench.PROP_MAX_OUTPUT, 64, 8));
    } finally {
      System.clearProperty(Bench.PROP_MAX_OUTPUT);
    }
  }

  @Test
  void limitBelowTheMinimumIsRejected() {
    System.setProperty(Bench.PROP_MAX_OUTPUT, "4");
    try {
      assertThrows(
        IllegalArgumentException.class,
        () -> Bench.inclusiveLimit(Bench.PROP_MAX_OUTPUT, 64, 8));
    } finally {
      System.clearProperty(Bench.PROP_MAX_OUTPUT);
    }
  }
}
