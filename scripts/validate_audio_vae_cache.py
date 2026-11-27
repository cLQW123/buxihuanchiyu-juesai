"""Measure audio VAE kernel-cache reuse in fresh Python processes."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import ninetoothed as nt
import torch
import triton
from diffusers import AutoencoderKLMiniMaxH3Audio
from infinilm.multimodal.ninetoothed_vae_audio import NineToothedVAEAudioMode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True, type=Path)
    parser.add_argument('--allocate-symbols', type=int, default=0)
    parser.add_argument('--latent-length', type=int, default=207)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.allocate_symbols < 0 or args.latent_length < 1:
        parser.error('The symbol count must be nonnegative and the latent length positive')

    # Other code may construct NineToothed expressions before audio decoding.
    for _ in range(args.allocate_symbols):
        nt.Tensor(1)
    vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(args.model_path / 'audio_vae',
                                                    dtype=torch.bfloat16, local_files_only=True)
    vae.to(device='cuda', dtype=torch.bfloat16).eval().requires_grad_(False)
    torch.manual_seed(42)
    latent = torch.randn((2, vae.config.latent_channels, args.latent_length),
                         device='cuda', dtype=torch.bfloat16)

    cache = {'hits': 0, 'misses': 0}

    def observe(*, cache_hit, **_):
        cache['hits' if cache_hit else 'misses'] += 1

    triton.knobs.compilation.listener = observe
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), NineToothedVAEAudioMode() as mode:
        result = vae.decode(latent).sample
    torch.cuda.synchronize()
    record = {'shape': list(result.shape), 'latent_shape': list(latent.shape),
              'decode_seconds': time.perf_counter() - started, 'compiler': cache,
              'symbols_allocated_first': args.allocate_symbols, 'op_counts': dict(mode.operations),
              'output_sha256': hashlib.sha256(result.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    print('AUDIO_CACHE', json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
