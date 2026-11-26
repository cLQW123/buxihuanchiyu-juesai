"""Verify the H3 AdaLN AOT launchers against the original BF16 expressions."""
import ctypes
import json
import os
from pathlib import Path

import torch


class TensorArgument(ctypes.Structure):
    _fields_ = [('data', ctypes.c_void_p),
                ('shape', ctypes.POINTER(ctypes.c_uint64)),
                ('strides', ctypes.POINTER(ctypes.c_int64))]


def tensor_argument(tensor):
    shape = (ctypes.c_uint64 * tensor.ndim)(*tensor.shape)
    strides = (ctypes.c_int64 * tensor.ndim)(*tensor.stride())
    return TensorArgument(tensor.data_ptr(), shape, strides)


def main():
    directory = Path(os.environ['SGCUP_ROOT']) / 'build/h3-adaln'
    launchers = {}
    for key, name in (('modulate', 'minimax_h3_adaln_bf16'),
                      ('residual', 'minimax_h3_gated_residual_bf16')):
        library = ctypes.CDLL(str(directory / (name + '.so')))
        launch = getattr(library, 'launch_' + name)
        launch.argtypes = [ctypes.c_void_p] + [TensorArgument] * 5
        launch.restype = ctypes.c_int
        launchers[key] = launch

    torch.manual_seed(42)
    options = dict(device='cuda', dtype=torch.bfloat16)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    cases = []
    for tokens, width, rows, strided in ((1, 1, 1, False), (17, 257, 6, True),
                                          (128, 5376, 6, False), (1025, 769, 11, True)):
        x = torch.randn((tokens, width * 2 if strided else width), **options)
        x = x[:, ::2] if strided else x
        update = torch.randn_like(x)
        indices = torch.randint(rows, (tokens,), device='cuda')
        if strided:
            indices = torch.stack((indices, indices), dim=-1)[:, 0]
        table = torch.randn((rows, 6 * width), **options)
        shift, scale, gate = table[:, 3 * width:].split(width, dim=-1)
        output = torch.empty_like(x)
        targets = {
            'modulate': ((output, x, indices, shift, scale),
                         x * (1 + scale[indices]) + shift[indices]),
            'residual': ((output, x, update, indices, gate), x + update * gate[indices]),
        }
        for mode, (tensors, expected) in targets.items():
            status = launchers[mode](stream, *map(tensor_argument, tensors))
            if status:
                raise RuntimeError(f'H3 AdaLN {mode} launch status {status}')
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
            record = dict(mode=mode, tokens=tokens, width=width, rows=rows,
                          strided=strided, exact=True)
            cases.append(record)
            print('H3_ADALN_AOT_CASE', json.dumps(record), flush=True)

    (directory / 'validation.json').write_text(json.dumps({'cases': cases}, indent=2) + '\n')


if __name__ == '__main__':
    main()
