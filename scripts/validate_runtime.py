"""Check the rebuilt native dispatch on every allocated accelerator."""
import ctypes
import hashlib
import json
import os
from pathlib import Path

import torch

root = Path(os.environ['SGCUP_ROOT']).resolve()
prefix = Path(os.environ['INFINI_ROOT']).resolve()
for name in ('libinfinirt.so', 'libinfiniop.so', 'libinfinicore_cpp_api.so',
             'mha_ninetoothed.so'):
    ctypes.CDLL(str(prefix / 'lib' / name), mode=ctypes.RTLD_GLOBAL)
infiniop = ctypes.CDLL(str(prefix / 'lib/libinfiniop.so'))
if not hasattr(infiniop, 'launch_flash_attention_bf16_bshd_128_32_contiguous'):
    raise RuntimeError('The rebuilt InfiniCore library lacks the 128 × 32 attention variant')
import infinicore as core
from infinicore.lib import _infinicore
from infinicore.utils import to_infinicore_dtype
import _infinilm

modules = {
    'InfiniCore': Path(_infinicore.__file__).resolve(),
    'InfiniLM': Path(_infinilm.__file__).resolve(),
}
assert modules['InfiniCore'] == (root / 'Projects/InfiniCore/python/infinicore/lib/_infinicore.so').resolve(), modules
assert modules['InfiniLM'] == (root / 'build/python/_infinilm.so').resolve(), modules
assert torch.cuda.device_count() == 8
records = []


def storage(tensor):
    return core.strided_from_blob(
        tensor.data_ptr(), list(tensor.shape), list(tensor.stride()),
        dtype=to_infinicore_dtype(tensor.dtype),
        device=core.device('cuda', tensor.device.index))


def check(name, actual, expected, device, *, exact=False):
    core.sync_stream()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(actual, expected, atol=0 if exact else .02,
                               rtol=0 if exact else .02)
    record = {'name': name, 'device': device, 'shape': list(actual.shape),
              'max_abs_error': (actual.float() - expected.float()).abs().max().item(),
              'exact': exact, 'pass': True}
    records.append(record)
    print('REBUILT_NATIVE_CASE', json.dumps(record), flush=True)


with torch.inference_mode():
    for device in (0, 7):
        torch.cuda.set_device(device)
        target = core.device('cuda', device)
        core.set_device(target)
        live = core.ones((8192,), dtype=core.float32, device=target)
        scratch = core.empty((32 * 1024 * 1024,), dtype=core.float32, device=target)
        del scratch
        before = torch.cuda.mem_get_info(device)[0]
        core.trim_memory(target)
        after = torch.cuda.mem_get_info(device)[0]
        if after - before < 128 * 1024 * 1024:
            raise RuntimeError(f'Device {device} did not release the unused scratch allocation')
        actual = torch.empty(8192, device=device)
        storage(actual).copy_(live)
        check('trim-preserves-live-tensors', actual, torch.ones_like(actual), device, exact=True)
        print('NATIVE_ALLOCATOR_TRIM', json.dumps({'device': device, 'freed_bytes': after - before}), flush=True)

    for device in range(8):
        torch.cuda.set_device(device)
        core.set_device(core.device('cuda', device))
        torch_device = torch.device('cuda', device)
        torch.manual_seed(42 + device)
        for width in (64, 72, 128):
            for causal in (False, True):
                q = torch.randn((1, 17, 4, width), device=torch_device, dtype=torch.bfloat16)
                k = torch.randn((1, 17, 2, width), device=torch_device, dtype=torch.bfloat16)
                v = torch.randn_like(k)
                output = torch.empty_like(q)
                repeated_k = k.repeat_interleave(2, dim=2).transpose(1, 2)
                repeated_v = v.repeat_interleave(2, dim=2).transpose(1, 2)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), repeated_k, repeated_v,
                    is_causal=causal).transpose(1, 2)
                torch.cuda.synchronize(device)
                core.mha(storage(q), storage(k), storage(v), scale=width ** -.5,
                         is_causal=causal, out=storage(output))
                check(f'mha-head{width}-causal{causal}', output, expected, device)
        for length in (1, 7):
            kc = torch.randn((2, 2, 48, 128), device=torch_device, dtype=torch.bfloat16)
            vc = torch.randn_like(kc)
            k = torch.randn((2, 2, length, 128), device=torch_device, dtype=torch.bfloat16)
            v = torch.randn_like(k)
            past = torch.tensor([0, 31], device=torch_device, dtype=torch.int64)
            kr, vr = kc.clone(), vc.clone()
            for batch, offset in enumerate((0, 31)):
                kr[batch, :, offset:offset + length] = k[batch]
                vr[batch, :, offset:offset + length] = v[batch]
            torch.cuda.synchronize(device)
            core.kv_caching(*(storage(t) for t in (kc, vc, k, v, past)))
            check(f'kv-key-len{length}', kc, kr, device, exact=True)
            check(f'kv-value-len{length}', vc, vr, device, exact=True)
        up = torch.randn((1, 17, 512), device=torch_device, dtype=torch.bfloat16)
        gate = torch.randn_like(up)
        output = torch.empty_like(up)
        expected = up * torch.nn.functional.silu(gate)
        torch.cuda.synchronize(device)
        core.nn.functional.swiglu(storage(up), storage(gate), out=storage(output))
        check('swiglu', output, expected, device)

    # Pack the modalities into private storage, including gaps and uneven lengths.
    torch.cuda.set_device(0)
    core.set_device(core.device('cuda', 0))
    packed = torch.zeros((1, 23, 5376), device='cuda', dtype=torch.bfloat16)
    expected = packed.clone()
    for indices in ([0, 4, 15], [1, 2, 6, 8, 11, 16, 18, 22], [3, 7, 17, 20]):
        index = torch.tensor(indices, device='cuda', dtype=torch.long)
        source = torch.randn((1, len(indices), 5376), device='cuda', dtype=torch.bfloat16)
        expected.index_copy_(1, index, source)
        torch.cuda.synchronize(0)
        destination = storage(packed)
        core.index_copy(destination, 1, storage(index), storage(source), out=destination)
    check('h3-in-place-modality-packing', packed, expected, 0, exact=True)

    # Compare both generated AOT variants through the native dispatcher with
    # a tail tile and the packed H3 head layout.
    device = 0
    torch.cuda.set_device(device)
    core.set_device(core.device('cuda', device))
    q, k, v = (torch.randn((1, 4097, 7, 128), device='cuda', dtype=torch.bfloat16)
               for _ in range(3))
    narrow, wide = torch.empty_like(q), torch.empty_like(q)
    torch.cuda.synchronize(device)
    optimization_mode = os.environ['SGCUP_H3_OPTIMIZATIONS']
    try:
        for mode, output in (('0', narrow), ('1', wide)):
            os.environ['SGCUP_H3_OPTIMIZATIONS'] = mode
            core.mha(storage(q), storage(k), storage(v), scale=128 ** -.5,
                     is_causal=False, out=storage(output))
        check('h3-attention-query-tile64', wide, narrow, device, exact=True)
    finally:
        os.environ['SGCUP_H3_OPTIMIZATIONS'] = optimization_mode

    # Q and K have contiguous BSHD storage. V is a view into packed QKV.
    q, k = (torch.randn((1, 16821, 7, 128), device='cuda', dtype=torch.bfloat16) for _ in range(2))
    v = torch.randn((1, 16821, 3, 7, 128), device='cuda', dtype=torch.bfloat16)[:, :, 2]
    previous, current, wide = (torch.empty_like(q) for _ in range(3))
    torch.cuda.synchronize(device)
    contiguous_mode = os.environ.get('SGCUP_H3_CONTIGUOUS_ATTENTION')
    wide_mode = os.environ.get('SGCUP_H3_WIDE_ATTENTION')
    try:
        os.environ['SGCUP_H3_OPTIMIZATIONS'] = '1'
        for contiguous, use_wide, output in (('0', '0', previous), ('1', '0', current), ('1', '1', wide)):
            os.environ['SGCUP_H3_CONTIGUOUS_ATTENTION'] = contiguous
            os.environ['SGCUP_H3_WIDE_ATTENTION'] = use_wide
            core.mha(storage(q), storage(k), storage(v), scale=128 ** -.5,
                     is_causal=False, out=storage(output))
        check('h3-attention-contiguous-bshd', current, previous, device, exact=True)
        check('h3-attention-contiguous-query-tile128', wide, current, device, exact=True)
    finally:
        os.environ['SGCUP_H3_OPTIMIZATIONS'] = optimization_mode
        if contiguous_mode is None:
            os.environ.pop('SGCUP_H3_CONTIGUOUS_ATTENTION', None)
        else:
            os.environ['SGCUP_H3_CONTIGUOUS_ATTENTION'] = contiguous_mode
        if wide_mode is None:
            os.environ.pop('SGCUP_H3_WIDE_ATTENTION', None)
        else:
            os.environ['SGCUP_H3_WIDE_ATTENTION'] = wide_mode

manifest = {'scope': 'rebuilt native dispatch on all eight devices',
            'modules': {name: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                        for name, path in modules.items()},
            'cases': records, 'pass': True}
(root / 'build/runtime-validation.json').write_text(json.dumps(manifest, indent=2))
print('EIGHT_DEVICE_REBUILT_RUNTIME_PASSED', len(records), flush=True)
