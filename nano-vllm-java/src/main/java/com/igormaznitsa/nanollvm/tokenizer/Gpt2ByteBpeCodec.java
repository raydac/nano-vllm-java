package com.igormaznitsa.nanollvm.tokenizer;

import static java.util.Objects.requireNonNull;

import java.io.ByteArrayOutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * GPT-2 byte-level BPE.
 *
 * @since 1.2.0
 */
final class Gpt2ByteBpeCodec implements TokenCodec {

  private static final Pattern GPT2_PATTERN = Pattern.compile(
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
  );

  private final TokenVocab vocab;
  private final BpeMerges merges;
  private final boolean byteFallback;

  Gpt2ByteBpeCodec(final TokenVocab vocab, final BpeMerges merges, final boolean byteFallback) {
    this.vocab = requireNonNull(vocab, "vocab");
    this.merges = requireNonNull(merges, "merges");
    this.byteFallback = byteFallback;
  }

  /**
   * {@inheritDoc}
   */
  @Override
  public List<Integer> encode(final String text) {
    List<Integer> ids = new ArrayList<>();
    Matcher matcher = GPT2_PATTERN.matcher(text).useTransparentBounds(true);
    int length = text.length();
    int i = 0;
    while (i < length) {
      String special = this.vocab.matchAdded(text, i);
      if (special != null) {
        ids.add(this.vocab.id(special));
        i += special.length();
        continue;
      }
      int nextSpecial = this.vocab.findNextAdded(text, i);
      this.encodePlainSpan(text, i, nextSpecial, matcher, ids);
      i = nextSpecial;
    }
    return ids;
  }

  private void encodePlainSpan(
    final String text,
    final int from,
    final int to,
    final Matcher matcher,
    final List<Integer> ids
  ) {
    int pos = from;
    while (pos < to) {
      matcher.region(pos, to);
      if (!matcher.lookingAt()) {
        int cp = text.codePointAt(pos);
        String ch = new String(Character.toChars(cp));
        Integer id = this.vocab.id(ch);
        if (id != null) {
          ids.add(id);
        }
        pos += Character.charCount(cp);
        continue;
      }
      ids.addAll(this.merges.toIds(
        this.merges.merge(Gpt2Bytes.utf8ToSymbols(matcher.group())),
        this.vocab,
        this.byteFallback,
        false));
      pos = matcher.end();
    }
  }

  /**
   * {@inheritDoc}
   */
  @Override
  public String decode(final List<String> pieces) {
    String tokenString = MetaspaceText.concat(pieces);
    int length = tokenString.length();
    StringBuilder out = new StringBuilder(length);
    ByteArrayOutputStream bytes = new ByteArrayOutputStream(Math.min(length, 256));
    int i = 0;
    while (i < length) {
      String special = this.vocab.matchAdded(tokenString, i);
      if (special != null) {
        out.append(special);
        i += special.length();
        continue;
      }
      char ch = tokenString.charAt(i);
      int b = Gpt2Bytes.unsignedByte(ch);
      if (b < 0) {
        out.append(ch);
        i++;
        continue;
      }
      bytes.reset();
      while (i < length) {
        if (this.vocab.matchAdded(tokenString, i) != null) {
          break;
        }
        int next = Gpt2Bytes.unsignedByte(tokenString.charAt(i));
        if (next < 0) {
          break;
        }
        bytes.write(next);
        i++;
      }
      out.append(Utf8Complete.decode(bytes.toByteArray()));
    }
    return out.toString();
  }
}
