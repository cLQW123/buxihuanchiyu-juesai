"""Schedule independent MiniMax-H3 video VAE tiles across local devices."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import copy
import functools

import torch
from torch.utils._python_dispatch import _disable_current_modes

from .ninetoothed_vae_video import NineToothedVAEVideoMode


_active_decoder = ContextVar('h3_video_tile_decoder', default=None)


def install_tile_dispatch(video_class):
    original = video_class._decode_clip

    @functools.wraps(original)
    def decode_clip(model, latent):
        active = _active_decoder.get()
        if active is None or not model.use_tiling:
            return original(model, latent)
        return active.decode_clip(model, latent, original)

    video_class._decode_clip = decode_clip


class VideoTileDecoder:
    def __init__(self, mode, device_ids):
        self.mode = mode
        self.device_ids = device_ids
        self.replicas = {}
        self.pool = ThreadPoolExecutor(max_workers=min(3, len(device_ids) - 1))

    def __enter__(self):
        self.token = _active_decoder.set(self)
        return self

    def __exit__(self, *exception):
        _active_decoder.reset(self.token)
        self.pool.shutdown(wait=True, cancel_futures=exception[0] is not None)
        self.replicas.clear()

    def usable_devices(self, model, primary, tiles):
        if self.replicas:
            return tuple(self.replicas)
        if tiles < 2 or primary.index not in self.device_ids:
            return ()

        modules = (model.post_quant_conv, model.decoder)
        tensors = [tensor for module in modules
                   for tensor in (*module.parameters(), *module.buffers())]
        # Account for the model copy and temporary decoder activations on each DCU.
        weight_bytes = sum(tensor.nbytes for tensor in tensors)
        minimum_free = weight_bytes + (2 << 30)
        for index in self.device_ids:
            device = torch.device('cuda', index)
            if device == primary or torch.cuda.mem_get_info(device)[0] < minimum_free:
                continue
            if len(self.replicas) >= min(3, tiles - 1):
                break
            with _disable_current_modes(), torch.cuda.device(device):
                try:
                    memo = {id(tensor): tensor.detach().to(device) for tensor in tensors}
                    for tensor in tensors:
                        if isinstance(tensor, torch.nn.Parameter):
                            memo[id(tensor)] = torch.nn.Parameter(memo[id(tensor)], requires_grad=False)
                    self.replicas[device] = copy.deepcopy(modules, memo)
                except torch.OutOfMemoryError:
                    # Keep the original placement usable even when other ranks are full.
                    continue
                finally:
                    memo = None
        return tuple(self.replicas)

    def worker(self, device, work, primary, autocast, dtype):
        post_quant, decoder = self.replicas[device]
        mode = NineToothedVAEVideoMode()
        results = []
        with torch.cuda.device(device), torch.inference_mode(), torch.autocast('cuda', dtype=dtype, enabled=autocast):
            for index, tile in work:
                local = tile.to(device)
                with mode:
                    decoded = decoder(post_quant(local))
                results.append((index, decoded.to(primary)))
        return results, mode.operations

    def decode_clip(self, model, latent, original):
        if latent.device.type != 'cuda' or latent.shape[0] != 1 or not torch.is_inference_mode_enabled():
            return original(model, latent)

        ratio = model.spatial_compression_ratio
        ys, heights, y_overlaps = model._split_tiles(
            latent.shape[-2] * ratio, model.tile_sample_min_height, model.tile_sample_min_overlap_height)
        xs, widths, x_overlaps = model._split_tiles(
            latent.shape[-1] * ratio, model.tile_sample_min_width, model.tile_sample_min_overlap_width)
        count = len(ys) * len(xs)
        devices = self.usable_devices(model, latent.device, count)
        if not devices:
            return original(model, latent)

        tiles = [latent[..., y // ratio:y // ratio + height // ratio,
                        x // ratio:x // ratio + width // ratio]
                 for y, height in zip(ys, heights) for x, width in zip(xs, widths)]
        output = [None] * count
        workers = len(devices) + 1
        indexed_tiles = list(enumerate(tiles))
        autocast = torch.is_autocast_enabled('cuda')
        dtype = torch.get_autocast_dtype('cuda')
        # Complete upstream producers before peer transfers read the tile views.
        torch.cuda.current_stream(latent.device).synchronize()
        futures = [self.pool.submit(self.worker, device, indexed_tiles[rank::workers],
                                    latent.device, autocast, dtype)
                   for rank, device in enumerate(devices, 1)]
        for index, tile in indexed_tiles[::workers]:
            output[index] = model.decoder(model.post_quant_conv(tile))
        for future in futures:
            decoded, operations = future.result()
            self.mode.operations.update(operations)
            for index, tile in decoded:
                output[index] = tile

        rows = [output[start:start + len(xs)] for start in range(0, count, len(xs))]
        return model._stitch_tiles(rows, y_overlaps, x_overlaps)
