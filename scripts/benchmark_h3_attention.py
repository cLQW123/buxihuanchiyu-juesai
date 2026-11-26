"""Compare the two NineToothed attention tiles used by the FL2VA build."""
import json
import math
import statistics

import ninetoothed as nt
import torch
from infiniop.ops.flash_attention.ninetoothed.flash_attention_scaled import premake
from ninetoothed._compile_triton import install_hygon_llvm_compatibility


def main():
    install_hygon_llvm_compatibility()
    torch.manual_seed(42)
    device = torch.device('cuda')
    for length in (1025, 21923):
        shape = (1, 7, length, 128)
        q, k, v = (torch.randn(shape, dtype=torch.bfloat16, device=device) for _ in range(3))
        kv_len = torch.tensor([length], dtype=torch.int32, device=device)
        unused_mask = torch.empty((1, 1, 1, 1), dtype=q.dtype, device=device)
        previous, current = torch.empty_like(q), torch.empty_like(q)
        for tile, output in ((32, previous), (64, current)):
            attention = nt.make(*premake(with_kv_cache=0, emb_dim=128, is_causal=0,
                                         with_attn_mask=0, causal_variant=2, dtype=nt.bfloat16,
                                         block_size_m=tile, block_size_n=32),
                                kernel_name=f'h3_attention_query_tile_{tile}', num_warps=4, num_stages=1)
            args = (q, k, v, kv_len, unused_mask, 0, 1 / math.sqrt(128), output, 0, 2)
            attention(*args)
            torch.cuda.synchronize()
            durations = []
            for _ in range(5):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                attention(*args)
                end.record()
                end.synchronize()
                durations.append(start.elapsed_time(end))
            print(json.dumps({'shape': shape, 'query_tile': tile, 'kv_tile': 32,
                              'median_ms': statistics.median(durations), 'samples_ms': durations}), flush=True)
        torch.testing.assert_close(current, previous, atol=0, rtol=0)
        print(json.dumps({'shape': shape, 'exact_match': True}), flush=True)


if __name__ == '__main__':
    main()
