"""Install strict NineToothed VAE execution without changing evaluator code."""
from collections import Counter
from contextlib import nullcontext
import functools
import json
from pathlib import Path
import time

from .ninetoothed_vae_encoder import NineToothedVAEEncoderMode, install_encoder_padding_dispatch
from .ninetoothed_vae_video import NineToothedVAEVideoMode
from .ninetoothed_vae_audio import NineToothedVAEAudioMode, install_audio_activation_dispatch
from .ninetoothed_vae_tiles import (
    VideoTileDecoder,
    encoder_tile_batches,
    install_encoder_tile_dispatch,
    install_tile_dispatch,
)


def install_ninetoothed_vae(video_class, audio_class, evidence_path, *, video_device_ids=(),
                           encoder_batch_size=1, encoder_device_ids=(),
                           fuse_encoder_padding=False, tune_encoder_conv=False,
                           fuse_snake_beta=False, vector_audio_phases=False, tune_audio_conv=False):
    """Wrap neural methods; fail on unsupported compute and retain audit data.

    Caller controls dtype/device placement and performs normal model loading.
    Media output and scheduler numerical coverage are audited separately.
    """
    evidence = Path(evidence_path)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    counters = Counter()
    stages = []
    methods = []
    batch_encoder_tiles = encoder_batch_size > 1 or len(encoder_device_ids) > 1
    if batch_encoder_tiles:
        install_encoder_tile_dispatch(video_class)
    if fuse_encoder_padding:
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoCausalConv3d
        install_encoder_padding_dispatch(MiniMaxH3VideoCausalConv3d)
    if fuse_snake_beta:
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import MiniMaxH3AudioSnakeBeta
        install_audio_activation_dispatch(MiniMaxH3AudioSnakeBeta)
    if len(video_device_ids) > 1:
        install_tile_dispatch(video_class)
    for model_class, name, mode_class in (
        (video_class, "encode", NineToothedVAEEncoderMode),
        (video_class, "decode", NineToothedVAEVideoMode),
        (audio_class, "decode", NineToothedVAEAudioMode),
    ):
        original = getattr(model_class, name)
        label = model_class.__name__ + "." + name

        def wrap(original, label, mode_class):
            @functools.wraps(original)
            def execute(*args, **kwargs):
                if mode_class is NineToothedVAEAudioMode:
                    mode = mode_class(fuse_snake_beta=fuse_snake_beta, vector_phases=vector_audio_phases,
                                      tune_conv=tune_audio_conv)
                elif mode_class is NineToothedVAEEncoderMode:
                    mode = mode_class(fuse_encoder_padding=fuse_encoder_padding, tune_encoder_conv=tune_encoder_conv)
                else:
                    mode = mode_class()
                started = time.perf_counter()
                item = {"stage": label, "status": "started"}
                try:
                    parallel = (VideoTileDecoder(mode, video_device_ids)
                                if mode_class is NineToothedVAEVideoMode and len(video_device_ids) > 1
                                else nullcontext())
                    encoding = (encoder_tile_batches(encoder_batch_size, item, encoder_device_ids)
                                if mode_class is NineToothedVAEEncoderMode and batch_encoder_tiles
                                else nullcontext())
                    if mode_class is NineToothedVAEEncoderMode:
                        item.update(scheduled_tiles=0, encoder_batches=0, tile_devices=[])
                    with mode, parallel, encoding:
                        result = original(*args, **kwargs)
                        if isinstance(parallel, VideoTileDecoder):
                            item['tile_devices'] = [device.index for device in parallel.replicas]
                            item['tile_batch_limit'] = parallel.batch_tiles
                            item['scheduled_tiles'] = parallel.scheduled_tiles
                            item['decoder_batches'] = parallel.decoder_batches
                    item["status"] = "completed"
                    return result
                except BaseException as error:
                    item["status"] = "failed"
                    item["error"] = repr(error)
                    raise
                finally:
                    item["host_seconds"] = time.perf_counter() - started
                    item["op_counts"] = dict(mode.operations)
                    counters.update(mode.operations)
                    stages.append(item)
                    evidence.write_text(json.dumps({
                        "scope": "neural VAE methods; scheduler and other boundaries audited separately",
                        "fallback": "unsupported numerical operations raise",
                        "stages": stages, "op_counts": dict(counters),
                    }, indent=2))
                    print("NINETOOTHED_VAE_STAGE", json.dumps(item), flush=True)
            return execute

        setattr(model_class, name, wrap(original, label, mode_class))
        methods.append((model_class, name, original))
    return methods
