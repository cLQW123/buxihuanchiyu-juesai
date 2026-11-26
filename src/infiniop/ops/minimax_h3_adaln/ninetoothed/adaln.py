"""Apply the compact H3 modulation table without expanding it per token."""
import ninetoothed as nt
import ninetoothed.language as ntl


def arrange_adaln(output, x, indices, shift, scale):
    block = (1, 256)
    return output.tile(block), x.tile(block), indices, shift, scale


def apply_adaln(output, x, indices, shift, scale):
    token = output.offsets(0)[:, None]
    feature = output.offsets(1)[None, :]
    row = indices[token]
    shift_value = shift[row, feature]
    scale_value = scale[row, feature]
    factor = (1.0 + ntl.cast(scale_value, ntl.float32)).to(x.dtype)
    scaled = (ntl.cast(x, ntl.float32) * ntl.cast(factor, ntl.float32)).to(x.dtype)
    output = ntl.cast(scaled, ntl.float32) + ntl.cast(shift_value, ntl.float32)


def arrange_residual(output, residual, update, indices, gate):
    block = (1, 256)
    return output.tile(block), residual.tile(block), update.tile(block), indices, gate


def apply_residual(output, residual, update, indices, gate):
    token = output.offsets(0)[:, None]
    feature = output.offsets(1)[None, :]
    row = indices[token]
    gate_value = gate[row, feature]
    gated = (ntl.cast(update, ntl.float32) * ntl.cast(gate_value, ntl.float32)).to(update.dtype)
    output = ntl.cast(residual, ntl.float32) + ntl.cast(gated, ntl.float32)


def premake(residual=False):
    output = nt.Tensor(2, dtype=nt.bfloat16)
    x = nt.Tensor(2, dtype=nt.bfloat16, other=0)
    indices = nt.Tensor(1, dtype=nt.int64, other=0)
    table = nt.Tensor(2, dtype=nt.bfloat16, other=0)
    if residual:
        update = nt.Tensor(2, dtype=nt.bfloat16, other=0)
        return arrange_residual, apply_residual, (output, x, update, indices, table)
    scale = nt.Tensor(2, dtype=nt.bfloat16, other=0)
    return arrange_adaln, apply_adaln, (output, x, indices, table, scale)
