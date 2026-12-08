package com.igormaznitsa.nanollvm.tensor.kernels;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.models.internal.PackedWeight;
import com.igormaznitsa.nanollvm.tensor.LinearKernel;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime.PackedRowDequant;
import com.igormaznitsa.nanollvm.tensor.MatmulRuntime.PackedRowDot;
import com.igormaznitsa.nanollvm.tensor.Tensor;

/**
 * Packed GEMM configured with a row-dequant bound at construction (GGML type fixed in the lambda).
 */
public final class PackedLinearKernel implements LinearKernel {

  private final int inFeatures;
  private final int outFeatures;
  private final String name;
  private final PackedRowDequant dequant;
  private final PackedRowDot rowDot;

  private PackedLinearKernel(
    final int inFeatures,
    final int outFeatures,
    final String name,
    final PackedRowDequant dequant,
    final PackedRowDot rowDot
  ) {
    this.inFeatures = inFeatures;
    this.outFeatures = outFeatures;
    this.name = name;
    this.dequant = dequant;
    this.rowDot = rowDot;
  }

  public static PackedLinearKernel of(
    final PackedWeight weight,
    final String name,
    final PackedRowDequant dequant
  ) {
    return of(weight, name, dequant, null);
  }

  public static PackedLinearKernel of(
    final PackedWeight weight,
    final String name,
    final PackedRowDequant dequant,
    final PackedRowDot rowDot
  ) {
    requireNonNull(weight, "weight");
    requireNonNull(name, "name");
    requireNonNull(dequant, "dequant");
    if (weight.ndim() != 2) {
      throw new IllegalArgumentException("packed weight must be 2D");
    }
    return new PackedLinearKernel(weight.size(1), weight.size(0), name, dequant, rowDot);
  }

  public static PackedLinearKernel of(
    final int inFeatures,
    final int outFeatures,
    final String name,
    final PackedRowDequant dequant
  ) {
    requireNonNull(name, "name");
    requireNonNull(dequant, "dequant");
    if (inFeatures <= 0 || outFeatures <= 0) {
      throw new IllegalArgumentException("packed linear features must be positive");
    }
    return new PackedLinearKernel(inFeatures, outFeatures, name, dequant, null);
  }

  @Override
  public int inFeatures() {
    return this.inFeatures;
  }

  @Override
  public int outFeatures() {
    return this.outFeatures;
  }

  @Override
  public String name() {
    return this.name;
  }

  public Tensor materialize() {
    float[] data = new float[Math.multiplyExact(this.outFeatures, this.inFeatures)];
    float[] row = new float[this.inFeatures];
    for (int r = 0; r < this.outFeatures; r++) {
      this.dequant.dequantizeRow(r, row);
      System.arraycopy(row, 0, data, r * this.inFeatures, this.inFeatures);
    }
    return Tensor.of(data, this.outFeatures, this.inFeatures);
  }

  @Override
  public void apply(
    final float[] x, final int xOff,
    final float[] bias,
    final float[] y, final int yOff,
    final int rows,
    final MatmulRuntime matmul
  ) {
    if (this.rowDot != null && rows < 4) {
      matmul.linearPackedDot(
        x, xOff, this.rowDot, bias, y, yOff, rows, this.inFeatures, this.outFeatures);
      return;
    }
    matmul.linearPackedRows(
      x, xOff, this.dequant, bias, y, yOff, rows, this.inFeatures, this.outFeatures);
  }
}
