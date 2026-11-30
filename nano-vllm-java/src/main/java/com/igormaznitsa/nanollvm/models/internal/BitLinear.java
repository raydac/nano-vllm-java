package com.igormaznitsa.nanollvm.models.internal;

import static java.util.Objects.requireNonNull;

import com.igormaznitsa.nanollvm.internal.Context;
import com.igormaznitsa.nanollvm.layers.Linear;
import com.igormaznitsa.nanollvm.layers.Norms.RMSNorm;
import com.igormaznitsa.nanollvm.tensor.Tensor;

/**
 * One BitNet projection: optional input RMSNorm, per-token int8 activation quant, then the
 * ternary matrix (scale already folded into the weight).
 */
final class BitLinear {

  private final Linear projection;
  private final RMSNorm norm;

  BitLinear(final Linear projection) {
    this(projection, null);
  }

  BitLinear(final Linear projection, final RMSNorm norm) {
    this.projection = requireNonNull(projection, "projection");
    this.norm = norm;
  }

  Tensor forward(final Tensor hidden, final Context context) {
    Tensor input = this.norm == null ? hidden : this.norm.forward(hidden);
    return this.projection.forward(BitNetMath.quantize(input), context);
  }
}
