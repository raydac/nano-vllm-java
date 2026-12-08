package com.igormaznitsa.nanollvm.tokenizer;

import static java.nio.charset.StandardCharsets.UTF_8;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * GPT-2 printable-byte mapping.
 *
 * @since 1.2.0
 */
final class Gpt2Bytes {

  private static final int CHAR_TABLE_SIZE = 384;
  private static final String[] ENCODER;
  private static final Map<String, Integer> DECODER;
  private static final short[] CHAR_DECODER;

  static {
    final String[] encoder = new String[256];
    final Map<String, Integer> decoder = new HashMap<>();
    final short[] charDecoder = new short[CHAR_TABLE_SIZE];
    Arrays.fill(charDecoder, (short) -1);

    List<Integer> bs = new ArrayList<>();
    for (int i = '!'; i <= '~'; i++) {
      bs.add(i);
    }
    for (int i = '¡'; i <= '¬'; i++) {
      bs.add(i);
    }
    for (int i = '®'; i <= 'ÿ'; i++) {
      bs.add(i);
    }
    List<Integer> cs = new ArrayList<>(bs);
    int n = 0;
    for (int b = 0; b < 256; b++) {
      if (!bs.contains(b)) {
        bs.add(b);
        cs.add(256 + n);
        n++;
      }
    }
    for (int i = 0; i < bs.size(); i++) {
      int codePoint = cs.get(i);
      int byteValue = bs.get(i);
      String ch = new String(Character.toChars(codePoint));
      encoder[byteValue] = ch;
      decoder.put(ch, byteValue);
      if (codePoint < CHAR_TABLE_SIZE) {
        charDecoder[codePoint] = (short) byteValue;
      }
    }

    ENCODER = encoder;
    DECODER = Map.copyOf(decoder);
    CHAR_DECODER = charDecoder;
  }

  private Gpt2Bytes() {
  }

  static String symbol(final int unsignedByte) {
    return ENCODER[unsignedByte & 0xFF];
  }

  static Integer unsignedByte(final String symbol) {
    return DECODER.get(symbol);
  }

  static int unsignedByte(final char symbol) {
    return symbol < CHAR_TABLE_SIZE ? CHAR_DECODER[symbol] : -1;
  }

  static List<String> utf8ToSymbols(final String text) {
    byte[] bytes = text.getBytes(UTF_8);
    List<String> tokens = new ArrayList<>(bytes.length);
    for (byte b : bytes) {
      tokens.add(ENCODER[b & 0xFF]);
    }
    return tokens;
  }
}
