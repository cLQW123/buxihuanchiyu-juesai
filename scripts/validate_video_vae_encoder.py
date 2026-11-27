"""Measure same-shape tile batching with the real video VAE encoder."""
import argparse
import json
from pathlib import Path
import time

import torch
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoCausalConv3d
from infinilm.multimodal.ninetoothed_vae_encoder import NineToothedVAEEncoderMode, install_encoder_padding_dispatch
from infinilm.multimodal.ninetoothed_vae_tiles import encoder_tile_batches, install_encoder_tile_dispatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fuse-padding', action='store_true')
    parser.add_argument('--tune-conv', action='store_true')
    parser.add_argument('--batch-sizes', type=int, nargs='+', choices=(1, 2, 3, 4), default=(1, 2, 4))
    parser.add_argument('--device-counts', type=int, nargs='+', choices=(1, 2, 3, 4), default=(1,))
    args = parser.parse_args()
    device = torch.device('cuda:0')
    vae = AutoencoderKLMiniMaxH3.from_pretrained(args.model_path / 'vae', dtype=torch.bfloat16,
                                                local_files_only=True)
    vae.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    vae.enable_tiling()
    install_encoder_tile_dispatch(type(vae))
    install_encoder_padding_dispatch(MiniMaxH3VideoCausalConv3d)
    baseline = (1, 1, False, False)
    configurations = dict.fromkeys([baseline, *((size, devices, args.fuse_padding, args.tune_conv)
                                                for size in args.batch_sizes for devices in args.device_counts)])
    generator = torch.Generator(device=device).manual_seed(42)
    records = []
    with torch.cuda.device(device), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for height, width in ((928, 768), (768, 768), (1024, 1024), (176, 192)):
            pixels = torch.rand((1, 3, 1, height, width), device=device, generator=generator)
            pixels = pixels.mul(2).sub(1).to(torch.bfloat16)
            expected = None
            for repeat in range(2):
                for batch_size, devices, fuse_padding, tune_conv in configurations:
                    mode = NineToothedVAEEncoderMode(fuse_encoder_padding=fuse_padding, tune_encoder_conv=tune_conv)
                    counters = dict(encoder_batches=0, scheduled_tiles=0)
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    started = time.perf_counter()
                    with mode, encoder_tile_batches(batch_size, counters, tuple(range(devices))):
                        actual = vae.encode(pixels).latent_dist.parameters
                    torch.cuda.synchronize(device)
                    seconds = time.perf_counter() - started
                    if expected is None:
                        expected = actual
                        serial_convolutions = mode.operations['aten.conv3d.default']
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    expected_convolutions = serial_convolutions
                    if counters['scheduled_tiles']:
                        per_tile, remainder = divmod(serial_convolutions, counters['scheduled_tiles'])
                        assert remainder == 0, counters
                        expected_convolutions = per_tile * counters['encoder_batches']
                    fused_convolutions = mode.operations['ninetoothed.conv3d_padded']
                    assert mode.operations['aten.conv3d.default'] + fused_convolutions == expected_convolutions, counters
                    assert not fuse_padding or fused_convolutions > 0
                    record = dict(height=height, width=width, repeat=repeat, batch_size=batch_size,
                                  seconds=seconds, exact=True, convolutions=expected_convolutions,
                                  padded_convolutions=fused_convolutions,
                                  tuned_convolutions=mode.operations['ninetoothed.conv3d_tile64x128'],
                                  peak_gpu_bytes=torch.cuda.max_memory_allocated(device), **counters)
                    records.append(record)
                    print('VIDEO_VAE_ENCODER_CASE', json.dumps(record), flush=True)
                    del actual
            del expected
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
