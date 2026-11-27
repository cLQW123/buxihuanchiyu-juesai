"""Compare original and optimized NineToothed video VAE decoding on one clip."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from diffusers import AutoencoderKLMiniMaxH3
from infiniop.ops.matmul.ninetoothed.matmul_accumulate_f32 import premake as previous_linear
from infiniop.ops.matmul.ninetoothed.vae_linear import premake as fused_linear
from infinilm.multimodal.ninetoothed_vae_encoder import _kernel, pointwise
from infinilm.multimodal.ninetoothed_vae_tiles import VideoTileDecoder, install_tile_dispatch
from infinilm.multimodal.ninetoothed_vae_video import NineToothedVAEVideoMode


def validate_linear(device):
    results = []
    for rows, inner, columns in ((1, 24, 2048), (129, 257, 511), (1797, 2048, 2048)):
        options = dict(device=device, dtype=torch.bfloat16)
        x = torch.randn((rows, inner), **options)
        weight = torch.randn((columns, inner), **options).t()
        bias = torch.randn(columns * 2, **options)[::2]
        accumulator = torch.empty((rows, columns), device=device, dtype=torch.float32)
        actual = torch.empty_like(accumulator, dtype=torch.bfloat16)
        _kernel(previous_linear)(x, weight, accumulator, 2)
        for has_bias in (False, True):
            expected = pointwise(accumulator, 1, bias) if has_bias else accumulator
            expected = pointwise(expected, 0, dtype=torch.bfloat16)
            affine = bias if has_bias else actual[0]
            _kernel(fused_linear, has_bias)(x, weight, actual, affine, has_bias)
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            record = dict(shape=(rows, inner, columns), bias=has_bias, exact=True)
            results.append(record)
            print('VIDEO_VAE_LINEAR_CASE', json.dumps(record), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    devices = tuple(dict.fromkeys(map(int, args.gpus.split(','))))
    if len(devices) < 2:
        raise ValueError('At least two visible GPUs are required for this A/B test')
    primary = torch.device('cuda', devices[0])
    vae = AutoencoderKLMiniMaxH3.from_pretrained(args.model_path / 'vae',
                                                dtype=torch.bfloat16, local_files_only=True)
    vae.to(device=primary, dtype=torch.bfloat16).eval().requires_grad_(False)
    install_tile_dispatch(type(vae))
    torch.manual_seed(42)
    switches = ('SGCUP_VIDEO_VAE_FUSED_LINEAR', 'SGCUP_VIDEO_VAE_ATTENTION_TILES')
    original = {name: os.environ.get(name) for name in switches}
    cases = []
    try:
        with torch.cuda.device(primary), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            linear_cases = validate_linear(primary)
            # Exercise full and tail tiles without retaining an entire generated video.
            for shape in ((1, 24, 7, 58, 48), (1, 24, 5, 24, 41), (1, 24, 5, 64, 64)):
                latent = torch.randn(shape, dtype=torch.bfloat16, device=primary)
                reference = None
                for name, fused, parallel in (('previous', False, False), ('fused', True, False),
                                              ('parallel', True, True), ('previous', False, False),
                                              ('fused', True, False), ('parallel', True, True)):
                    os.environ['SGCUP_VIDEO_VAE_FUSED_LINEAR'] = str(int(fused))
                    os.environ['SGCUP_VIDEO_VAE_ATTENTION_TILES'] = str(int(fused))
                    mode = NineToothedVAEVideoMode()
                    torch.cuda.synchronize(primary)
                    started = time.perf_counter()
                    replica_ids = []
                    scheduled_tiles = decoder_batches = None
                    if parallel:
                        with mode, VideoTileDecoder(mode, devices) as dispatch:
                            output = vae._decode_clip(latent)
                            replica_ids = [device.index for device in dispatch.replicas]
                            scheduled_tiles = dispatch.scheduled_tiles
                            decoder_batches = dispatch.decoder_batches
                    else:
                        with mode:
                            output = vae._decode_clip(latent)
                    torch.cuda.synchronize(primary)
                    seconds = time.perf_counter() - started
                    if reference is None:
                        reference = output
                        linear_calls = mode.operations['aten.linear.default']
                    torch.testing.assert_close(reference, output, rtol=0, atol=0)
                    executed_calls = mode.operations['aten.linear.default']
                    expected_calls = linear_calls
                    if scheduled_tiles and decoder_batches:
                        if linear_calls % scheduled_tiles:
                            raise RuntimeError('Unmatched decoder tile coverage')
                        expected_calls = (linear_calls // scheduled_tiles) * decoder_batches
                    if executed_calls != expected_calls:
                        raise RuntimeError('Decoder linear work differs from the serial path')
                    record = dict(mode=name, latent_shape=shape, output_shape=list(output.shape),
                                  seconds=seconds, exact=True, replicas=replica_ids, linear_calls=executed_calls,
                                  scheduled_tiles=scheduled_tiles, decoder_batches=decoder_batches)
                    cases.append(record)
                    print('VIDEO_VAE_CASE', json.dumps(record), flush=True)
                    del output
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'linear_cases': linear_cases, 'cases': cases}, indent=2) + '\n')


if __name__ == '__main__':
    main()
