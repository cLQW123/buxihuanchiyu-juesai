"""Measure audio VAE kernel-cache reuse in fresh Python processes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import ninetoothed as nt
import torch
import triton
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
    MINIMAX_H3_FPS,
    align_num_frames,
    audio_latent_num_frames,
)
from infinilm.multimodal.ninetoothed_vae_audio import NineToothedVAEAudioMode, install_audio_activation_dispatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True, type=Path)
    parser.add_argument('--allocate-symbols', type=int, default=0)
    length = parser.add_mutually_exclusive_group()
    length.add_argument('--latent-length', type=int, help='Explicit audio latent length (default: 207)')
    length.add_argument('--video-frames', type=int, help='Derive the audio length from a FL2VA frame request')
    length.add_argument('--all-video-frames', action='store_true',
                        help='Compile every aligned frame count in the FL2VA duration range')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--fuse-snake-beta', action='store_true')
    parser.add_argument('--vector-phases', action='store_true')
    parser.add_argument('--tune-conv', action='store_true')
    parser.add_argument('--compile-from-config', action='store_true',
                        help='Populate compiler caches with freshly initialized parameters for this shape')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    latent_length = 207 if args.latent_length is None else args.latent_length
    if args.allocate_symbols < 0 or latent_length < 1 or args.repeat < 1:
        parser.error('The symbol count must be nonnegative. The latent length and repeat count must be positive')
    if args.all_video_frames and (not args.compile_from_config or args.repeat != 1):
        parser.error('--all-video-frames requires --compile-from-config and one pass per length')
    if args.video_frames is not None or args.all_video_frames:
        if args.video_frames is not None and args.video_frames < 1:
            parser.error('The video frame request must be positive')
        video_config = AutoencoderKLMiniMaxH3.load_config(args.model_path / 'vae', local_files_only=True)
        clip_length = video_config['clip_length']
        latent_chunk = math.ceil(clip_length / math.prod(video_config['temporal_downsample_factors']))
        if args.all_video_frames:
            first = align_num_frames(math.ceil(5 * MINIMAX_H3_FPS), clip_length, latent_chunk)
            last = math.floor(15 * MINIMAX_H3_FPS)
            requests = range(first, last + 1, clip_length)
        else:
            requests = (args.video_frames,)
        lengths = []
        for requested in requests:
            aligned = align_num_frames(requested, clip_length, latent_chunk)
            if not 5 <= aligned / MINIMAX_H3_FPS <= 15:
                parser.error(f'{requested} frames align to {aligned}, outside FL2VA duration limits')
            lengths.append((audio_latent_num_frames(aligned), {
                'requested_video_frames': requested, 'aligned_video_frames': aligned}))
    else:
        lengths = [(latent_length, {})]

    # Other code may construct NineToothed expressions before audio decoding.
    for _ in range(args.allocate_symbols):
        nt.Tensor(1)
    if args.compile_from_config:
        config = AutoencoderKLMiniMaxH3Audio.load_config(args.model_path / 'audio_vae', local_files_only=True)
        vae = AutoencoderKLMiniMaxH3Audio.from_config(config)
    else:
        vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(args.model_path / 'audio_vae',
                                                        dtype=torch.bfloat16, local_files_only=True)
    vae.to(device='cuda', dtype=torch.bfloat16).eval().requires_grad_(False)
    if args.fuse_snake_beta:
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioSnakeBeta
        install_audio_activation_dispatch(MiniMaxH3AudioSnakeBeta)

    cases = [measure(vae, length, request, args) for length, request in lengths]
    record = {'cases': cases} if args.all_video_frames else cases[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + '\n')


def measure(vae, latent_length, frame_request, args):
    torch.manual_seed(42)
    latent = torch.randn((2, vae.config.latent_channels, latent_length),
                         device='cuda', dtype=torch.bfloat16)
    cache = {'hits': 0, 'misses': 0}

    def observe(*, cache_hit, **_):
        cache['hits' if cache_hit else 'misses'] += 1

    triton.knobs.compilation.listener = observe
    durations = []
    for _ in range(args.repeat):
        torch.cuda.synchronize()
        started = time.perf_counter()
        mode = NineToothedVAEAudioMode(fuse_snake_beta=args.fuse_snake_beta, vector_phases=args.vector_phases,
                                      tune_conv=args.tune_conv)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16), mode:
            result = vae.decode(latent).sample
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - started)
    record = {'shape': list(result.shape), 'latent_shape': list(latent.shape),
              'decode_seconds': durations[-1], 'compiler': cache,
              'symbols_allocated_first': args.allocate_symbols, 'op_counts': dict(mode.operations),
              'compile_from_config': args.compile_from_config, **frame_request}
    if args.repeat > 1:
        record['decode_passes_seconds'] = durations
    if not args.compile_from_config:
        record['output_sha256'] = hashlib.sha256(result.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
    print('AUDIO_CACHE', json.dumps(record), flush=True)
    return record


if __name__ == '__main__':
    main()
