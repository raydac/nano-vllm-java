package com.igormaznitsa.nanollvm.tensor.vector;

import static com.igormaznitsa.nanollvm.internal.GgufDequant.BLOCK_Q4_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.BLOCK_Q6_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.QK_K;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.blockScaleF16;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.scaleMinK4;
import static com.igormaznitsa.nanollvm.internal.GgufDequant.scaleMinK4Min;
import static jdk.incubator.vector.VectorOperators.ADD;
import static jdk.incubator.vector.VectorOperators.B2I;
import static jdk.incubator.vector.VectorOperators.I2F;
import static jdk.incubator.vector.VectorOperators.LSHL;
import static jdk.incubator.vector.VectorOperators.LSHR;

import com.igormaznitsa.nanollvm.models.internal.PackedWeight;
import com.igormaznitsa.nanollvm.tensor.kernels.PackedLinearKernel;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorSpecies;

final class VectorKQuant {
  private static final VectorSpecies<Float> FLOATS = FloatVector.SPECIES_PREFERRED;
  private static final VectorSpecies<Integer> INTS = FLOATS.withLanes(int.class);
  private static final int LANES = FLOATS.length();
  private static final VectorSpecies<Byte> BYTES =
    LANES == 16 ? ByteVector.SPECIES_128 : ByteVector.SPECIES_64;

  private VectorKQuant() {
  }

  static PackedLinearKernel q4Kernel(final PackedWeight weight, final String name) {
    final int blocks = weight.size(1) / QK_K;
    final int stride = blocks * BLOCK_Q4_K;
    return PackedLinearKernel.of(weight, name,
      (row, dst, offset) -> projectQ4(weight.rawPacked(), row * stride, blocks, null, dst, offset),
      (row, x, offset) -> projectQ4(weight.rawPacked(), row * stride, blocks, x, null, offset));
  }

  static PackedLinearKernel q6Kernel(final PackedWeight weight, final String name) {
    final int blocks = weight.size(1) / QK_K;
    final int stride = blocks * BLOCK_Q6_K;
    return PackedLinearKernel.of(weight, name,
      (row, dst, offset) -> projectQ6(weight.rawPacked(), row * stride, blocks, null, dst, offset),
      (row, x, offset) -> projectQ6(weight.rawPacked(), row * stride, blocks, x, null, offset));
  }

  private static IntVector loadCodes(final byte[] packed, final int offset) {
    return (IntVector) ByteVector.fromArray(BYTES, packed, offset).convertShape(B2I, INTS, 0);
  }

  private static FloatVector floats(final IntVector codes) {
    return (FloatVector) codes.convert(I2F, 0);
  }

  private static float projectQ4(
    final byte[] packed, final int start, final int blocks,
    final float[] x, final float[] dst, final int offset
  ) {
    FloatVector lowSum = FloatVector.zero(FLOATS);
    FloatVector highSum = FloatVector.zero(FLOATS);
    for (int block = 0; block < blocks; block++) {
      final int base = start + block * BLOCK_Q4_K;
      final float scale = blockScaleF16(packed, base);
      final float min = blockScaleF16(packed, base + 2);
      for (int group = 0; group < 8; group += 2) {
        final float d0 = scale * scaleMinK4(group, packed, base + 4);
        final float m0 = min * scaleMinK4Min(group, packed, base + 4);
        final float d1 = scale * scaleMinK4(group + 1, packed, base + 4);
        final float m1 = min * scaleMinK4Min(group + 1, packed, base + 4);
        for (int lane = 0; lane < 32; lane += LANES) {
          final int index = offset + block * QK_K + group * 32 + lane;
          final IntVector codes = loadCodes(packed, base + 16 + group * 16 + lane);
          final FloatVector low = floats(codes.and(15)).mul(d0).sub(m0);
          final FloatVector high = floats(codes.lanewise(LSHR, 4).and(15)).mul(d1).sub(m1);
          if (dst != null) {
            low.intoArray(dst, index);
            high.intoArray(dst, index + 32);
          } else {
            lowSum = low.fma(FloatVector.fromArray(FLOATS, x, index), lowSum);
            highSum = high.fma(FloatVector.fromArray(FLOATS, x, index + 32), highSum);
          }
        }
      }
    }
    return dst == null ? lowSum.add(highSum).reduceLanes(ADD) : 0f;
  }

  private static float projectQ6(
    final byte[] packed, final int start, final int blocks,
    final float[] x, final float[] dst, final int offset
  ) {
    FloatVector lowSum = FloatVector.zero(FLOATS);
    FloatVector highSum = FloatVector.zero(FLOATS);
    for (int block = 0; block < blocks; block++) {
      final int base = start + block * BLOCK_Q6_K;
      final float scale = blockScaleF16(packed, base + BLOCK_Q6_K - 2);
      for (int pair = 0; pair < 4; pair++) {
        final int group = (pair / 2) * 128 + (pair % 2) * 32;
        for (int lane = 0; lane < 32; lane += LANES) {
          final int index = offset + block * QK_K + group + lane;
          final int scales = base + 192 + (group + lane) / 16;
          final IntVector nibbles = loadCodes(packed, base + pair * 32 + lane);
          final IntVector extra = loadCodes(packed, base + 128 + (pair / 2) * 32 + lane)
            .lanewise(LSHR, (pair % 2) * 2);
          final IntVector low = nibbles.and(15).or(extra.lanewise(LSHL, 4).and(48));
          final IntVector high = nibbles.lanewise(LSHR, 4).and(15).or(extra.and(48));
          final FloatVector lowWeights = floats(low.sub(32)).mul(scale * packed[scales]);
          final FloatVector highWeights = floats(high.sub(32)).mul(scale * packed[scales + 4]);
          if (dst != null) {
            lowWeights.intoArray(dst, index);
            highWeights.intoArray(dst, index + 64);
          } else {
            lowSum = lowWeights.fma(FloatVector.fromArray(FLOATS, x, index), lowSum);
            highSum = highWeights.fma(FloatVector.fromArray(FLOATS, x, index + 64), highSum);
          }
        }
      }
    }
    return dst == null ? lowSum.add(highSum).reduceLanes(ADD) : 0f;
  }
}
