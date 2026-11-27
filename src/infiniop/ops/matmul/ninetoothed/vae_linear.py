"""H3 video VAE BF16 linear projection with a single output store."""
import functools

import ninetoothed as nt
import ninetoothed.language as ntl
from ntops.kernels.mm import arrangement as arrange_mm


def arrangement(x, weight, output, bias, has_bias, *, rows, columns):
    x, weight, tiled_output, has_bias = arrange_mm(
        x, weight, output, has_bias, block_size_m=rows, block_size_n=columns, block_size_k=32)
    bias = bias.unsqueeze(0).expand((output.shape[0], -1)).tile((rows, columns))
    return x, weight, tiled_output, bias, has_bias


def application(x, weight, output, bias, has_bias):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)
    for block in range(x.shape[0]):
        accumulator += ntl.dot(x[block], weight[block])
    if has_bias:
        accumulator = accumulator + ntl.cast(bias, ntl.float32)
    output = accumulator


def premake(has_bias, rows=64, columns=128):
    tensors = (nt.Tensor(2, dtype=nt.bfloat16, other=0),
               nt.Tensor(2, dtype=nt.bfloat16, other=0),
               nt.Tensor(2, dtype=nt.bfloat16),
               nt.Tensor(1, dtype=nt.bfloat16, other=0),
               nt.Tensor(0, constexpr=True, value=has_bias))
    return functools.partial(arrangement, rows=rows, columns=columns), application, tensors
