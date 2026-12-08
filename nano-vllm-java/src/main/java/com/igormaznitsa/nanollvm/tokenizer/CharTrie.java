package com.igormaznitsa.nanollvm.tokenizer;

import java.util.Arrays;
import java.util.Map;

final class CharTrie {

  private static final char[] EMPTY_CHARS = new char[0];
  private static final Node[] EMPTY_NODES = new Node[0];

  private final Node root = new Node();

  static CharTrie fromVocab(final Map<String, Integer> entries) {
    CharTrie trie = new CharTrie();
    for (Map.Entry<String, Integer> entry : entries.entrySet()) {
      String token = entry.getKey();
      if (!token.isEmpty()) {
        trie.insert(token, entry.getValue());
      }
    }
    return trie;
  }

  static CharTrie fromPrefixedVocab(final Map<String, Integer> entries, final String prefix) {
    CharTrie trie = new CharTrie();
    int prefixLen = prefix.length();
    for (Map.Entry<String, Integer> entry : entries.entrySet()) {
      String token = entry.getKey();
      if (token.length() > prefixLen && token.startsWith(prefix)) {
        trie.insert(token, prefixLen, entry.getValue());
      }
    }
    return trie;
  }

  Node root() {
    return this.root;
  }

  private void insert(final String key, final int tokenId) {
    this.insert(key, 0, tokenId);
  }

  private void insert(final String key, final int fromIndex, final int tokenId) {
    Node node = this.root;
    for (int i = fromIndex; i < key.length(); i++) {
      node = node.getOrCreateChild(key.charAt(i));
    }
    node.tokenId = tokenId;
  }

  static final class Node {
    int tokenId = -1;
    private char[] keys = EMPTY_CHARS;
    private Node[] children = EMPTY_NODES;

    Node next(final char ch) {
      char[] k = this.keys;
      int len = k.length;
      if (len == 0) {
        return null;
      }
      if (len <= 8) {
        for (int i = 0; i < len; i++) {
          if (k[i] == ch) {
            return this.children[i];
          }
        }
        return null;
      }
      int lo = 0;
      int hi = len - 1;
      while (lo <= hi) {
        int mid = (lo + hi) >>> 1;
        char c = k[mid];
        if (c < ch) {
          lo = mid + 1;
        } else if (c > ch) {
          hi = mid - 1;
        } else {
          return this.children[mid];
        }
      }
      return null;
    }

    private Node getOrCreateChild(final char ch) {
      int pos = Arrays.binarySearch(this.keys, ch);
      if (pos >= 0) {
        return this.children[pos];
      }
      int insertAt = -pos - 1;
      int oldLen = this.keys.length;
      char[] nextKeys = new char[oldLen + 1];
      Node[] nextChildren = new Node[oldLen + 1];
      System.arraycopy(this.keys, 0, nextKeys, 0, insertAt);
      System.arraycopy(this.children, 0, nextChildren, 0, insertAt);
      Node created = new Node();
      nextKeys[insertAt] = ch;
      nextChildren[insertAt] = created;
      int tail = oldLen - insertAt;
      if (tail > 0) {
        System.arraycopy(this.keys, insertAt, nextKeys, insertAt + 1, tail);
        System.arraycopy(this.children, insertAt, nextChildren, insertAt + 1, tail);
      }
      this.keys = nextKeys;
      this.children = nextChildren;
      return created;
    }
  }
}
