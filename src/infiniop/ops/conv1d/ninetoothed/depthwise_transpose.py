"""Compute all phases of depthwise ConvTranspose1D in one NineToothed launch."""
import functools

import ninetoothed as nt
from .depthwise import application_bias_bf16


def _view(tensor, shape, offsets):
    tensor._inputs.append([])
    view = nt.Tensor(shape=shape, dtype=tensor.dtype, source=tensor.source,
                     target_dims=tensor.target_dims, _offsets=offsets, _outputs=[tensor._inputs[0]])
    tensor._levels.append([view])
    return view


def arrangement(input, weight, bias, output, *, kernel_size, stride, padding, block_size):
    # Equal phase lengths let the reduction retain the phase-by-phase tap order.
    taps = kernel_size // stride
    windows_shape = (*output.shape, taps)

    def last_tap(position):
        phase = (position + padding) % stride
        return kernel_size - stride + phase

    def input_offsets(indices):
        batch, channel, position, tap = indices
        return ((batch, channel, (position + padding - last_tap(position)) // stride + tap),)

    def weight_offsets(indices):
        _, channel, position, tap = indices
        return ((channel, 0, last_tap(position) - tap * stride),)

    def tile_windows(tensor):
        tiled = tensor.tile((1, 1, block_size, -1)).squeeze(3)
        tiled.dtype = tiled.dtype.squeeze((0, 1))
        return tiled

    windows = tile_windows(_view(input, windows_shape, input_offsets))
    filters = tile_windows(_view(weight, windows_shape, weight_offsets))
    affine = bias[None, :, None].expand((output.shape[0], -1, output.shape[2])).tile((1, 1, block_size))
    affine.dtype = affine.dtype.squeeze((0, 1))
    result = output.tile((1, 1, block_size))
    result.dtype = result.dtype.squeeze((0, 1))
    return windows, filters, affine, result


def premake(kernel_size, stride, padding, block_size=64):
    if stride < 2 or kernel_size < stride or kernel_size % stride or padding < 0:
        raise ValueError('Depthwise transpose requires equal phase lengths and nonnegative padding')
    tensors = (nt.Tensor(3, dtype=nt.bfloat16, other=0), nt.Tensor(3, dtype=nt.bfloat16, other=0),
               nt.Tensor(1, dtype=nt.bfloat16, other=0), nt.Tensor(3, dtype=nt.bfloat16))
    config = dict(kernel_size=kernel_size, stride=stride, padding=padding, block_size=block_size)
    return functools.partial(arrangement, **config), application_bias_bf16, tensors
