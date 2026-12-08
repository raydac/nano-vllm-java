package com.igormaznitsa.nanollvm.models.internal;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.internal.EmptyArrays;
import com.igormaznitsa.nanollvm.tensor.Tensor;

/**
 * Packed BitNet b1.58 ternary weight matrix {@code [packedRows * 4, columns]} kept in Hugging Face
 * uint8 4-rows-per-byte layout with its per-tensor {@code weight_scale}.
 */
public final class BitNetWeight {

  private static final byte[] RELEASED = EmptyArrays.BYTES;

  private final String name;
  private final int packedRows;
  private final int columns;
  private final float scale;
  private byte[] packed;

  public BitNetWeight(
    final String name,
    final byte[] packed,
    final int packedRows,
    final int columns,
    final float scale
  ) {
    this.name = requireNonNull(name, "name");
    this.packed = requireNonNull(packed, "packed");
    if (packedRows <= 0 || columns <= 0) {
      throw new IllegalArgumentException("BitNet weight shape must be positive");
    }
    if (this.packed.length != Math.multiplyExact(packedRows, columns)) {
      throw new IllegalArgumentException(
        "packed bytes %d != packedRows %d * columns %d for %s".formatted(
          this.packed.length, packedRows, columns, name));
    }
    this.packedRows = packedRows;
    this.columns = columns;
    this.scale = scale;
  }

  public String name() {
    return this.name;
  }

  public int packedRows() {
    return this.packedRows;
  }

  public int rows() {
    return Math.multiplyExact(this.packedRows, 4);
  }

  public int cols() {
    return this.columns;
  }

  public float scale() {
    return this.scale;
  }

  public byte[] rawPacked() {
    this.requirePacked();
    return this.packed;
  }

  public void dequantizeRow(final int row, final float[] dst) {
    this.requirePacked();
    int totalRows = this.rows();
    if (row < 0 || row >= totalRows) {
      throw new IndexOutOfBoundsException("BitNet row " + row);
    }
    if (dst.length < this.columns) {
      throw new IllegalArgumentException("dst shorter than BitNet row width");
    }
    int slot = row / this.packedRows;
    int stored = row - slot * this.packedRows;
    int shift = slot << 1;
    int rowBase = stored * this.columns;
    float s = this.scale;
    byte[] bytes = this.packed;
    for (int col = 0; col < this.columns; col++) {
      int trit = (((bytes[rowBase + col] & 0xFF) >>> shift) & 3) - 1;
      dst[col] = trit * s;
    }
  }

  public Tensor materialize() {
    this.requirePacked();
    return BitNetMath.unpackWeight(this.packed, this.packedRows, this.columns, this.scale);
  }

  public void releasePackedBytes() {
    this.packed = RELEASED;
  }

  public boolean isReleased() {
    return this.packed.length == 0;
  }

  private void requirePacked() {
    if (this.packed.length == 0) {
      throw new IllegalStateException("BitNet packed bytes already released: " + this.name);
    }
  }
}
