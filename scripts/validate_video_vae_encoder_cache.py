"""Compare isolated cold and prebuilt NineToothed video encoder caches."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import triton
from diffusers import AutoencoderKLMiniMaxH3
from infinilm.multimodal.ninetoothed_vae_encoder import NineToothedVAEEncoderMode
from infinilm.multimodal.ninetoothed_vae_tiles import encoder_tile_batches, install_encoder_tile_dispatch


def measure(operation):
    compiler = {"hits": 0, "misses": 0}

    def observe(*, cache_hit, **_):
        compiler["hits" if cache_hit else "misses"] += 1

    triton.knobs.compilation.listener = observe
    torch.cuda.synchronize()
    start = perf_counter()
    with NineToothedVAEEncoderMode(tune_encoder_conv=True) as mode:
        output = operation()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    return output, {"seconds": seconds, "compiler": compiler, "operations": dict(mode.operations)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--compile-from-config", action="store_true",
                        help="Fill compiler caches using fresh weights and standard tile shapes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, nargs=2, default=(768, 928))
    args = parser.parse_args()
    model = args.model_path / "vae"
    if args.compile_from_config:
        config = AutoencoderKLMiniMaxH3.load_config(model, local_files_only=True)
        vae = AutoencoderKLMiniMaxH3.from_config(config)
    else:
        vae = AutoencoderKLMiniMaxH3.from_pretrained(model, dtype=torch.bfloat16, local_files_only=True)
    vae.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    cases = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        if args.compile_from_config:
            height, width = vae.tile_sample_min_height, vae.tile_sample_min_width
            for batch_size in (2, 1):
                pixels = torch.zeros((batch_size, vae.config.in_channels, 1, height, width),
                                     dtype=torch.bfloat16, device="cuda")
                _, record = measure(lambda: vae.quant_conv(vae.encoder(pixels)))
                cases.append({"tile_hw": [height, width], "batch_size": batch_size,
                              "compile_from_config": True, **record})
        else:
            vae.enable_tiling()
            install_encoder_tile_dispatch(type(vae))
            generator = torch.Generator(device="cuda").manual_seed(42)
            pixels = torch.randn((1, vae.config.in_channels, 1, *args.size),
                                 dtype=torch.bfloat16, device="cuda", generator=generator)
            counters = {"encoder_batches": 0, "scheduled_tiles": 0}
            with encoder_tile_batches(2, counters, (0,)):
                moments, record = measure(lambda: vae.encode(pixels).latent_dist.parameters)
            digest = hashlib.sha256(moments.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
            cases.append({"canvas_hw": args.size, "output_sha256": digest, **counters, **record})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, indent=2) + "\n")
    for record in cases:
        print("V9_ENCODER_CACHE", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
