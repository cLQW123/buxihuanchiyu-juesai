"""NineToothed BF16 SnakeBeta with the original intermediate rounding."""
import functools

import ninetoothed as nt
import ninetoothed.language as ntl
from ntops.kernels.element_wise import arrangement


def parameters(alpha, beta, frequency, inverse_gain):
    frequency = ntl.exp(ntl.cast(alpha, ntl.float32))
    gain = ntl.cast(ntl.exp(ntl.cast(beta, ntl.float32)), ntl.bfloat16)
    gain = ntl.cast(ntl.cast(gain, ntl.float32) + 1.0e-9, ntl.bfloat16)
    inverse_gain = 1.0 / ntl.cast(gain, ntl.float32)


def activation(x, frequency, inverse_gain, output):
    phase = ntl.cast(ntl.cast(x, ntl.float32) * ntl.cast(frequency, ntl.float32), ntl.bfloat16)
    sine = ntl.cast(ntl.sin(ntl.cast(phase, ntl.float32)), ntl.bfloat16)
    sine_f32 = ntl.cast(sine, ntl.float32)
    squared = ntl.cast(sine_f32 * sine_f32, ntl.bfloat16)
    delta = ntl.cast(ntl.cast(inverse_gain, ntl.float32) * ntl.cast(squared, ntl.float32), ntl.bfloat16)
    output = ntl.cast(x, ntl.float32) + ntl.cast(delta, ntl.float32)


def premake_parameters():
    tensors = tuple(nt.Tensor(1, dtype=nt.bfloat16) for _ in range(4))
    return functools.partial(arrangement, block_size=512), parameters, tensors


def premake_activation():
    tensors = tuple(nt.Tensor(3, dtype=nt.bfloat16) for _ in range(4))
    return functools.partial(arrangement, block_size=512), activation, tensors
