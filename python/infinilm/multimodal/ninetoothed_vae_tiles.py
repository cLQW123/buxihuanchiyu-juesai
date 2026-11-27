"""Schedule independent MiniMax-H3 video VAE tiles across local devices."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import functools
import os

import torch
from torch.utils._python_dispatch import _disable_current_modes, _get_current_dispatch_mode

from .ninetoothed_vae_encoder import NineToothedVAEEncoderMode
from .ninetoothed_vae_video import NineToothedVAEVideoMode


_active_decoder = ContextVar('h3_video_tile_decoder', default=None)
_active_encoder = ContextVar('h3_video_tile_encoder', default=None)


def _module_tensors(modules):
    return [tensor for module in modules for tensor in (*module.parameters(), *module.buffers())]


def _replicate_modules(modules, tensors, device):
    with _disable_current_modes(), torch.cuda.device(device):
        memo = {id(tensor): tensor.detach().to(device) for tensor in tensors}
        for tensor in tensors:
            if isinstance(tensor, torch.nn.Parameter):
                memo[id(tensor)] = torch.nn.Parameter(memo[id(tensor)], requires_grad=False)
        return copy.deepcopy(modules, memo)


def _run_encoder_tiles(groups, modules, device, primary, batch_size):
    encoder, quant_conv = modules
    results = []
    batches = 0
    for group in groups:
        for start in range(0, len(group), batch_size):
            indices, tiles = zip(*group[start:start + batch_size])
            if device != primary:
                with _disable_current_modes():
                    tiles = tuple(tile.to(device) for tile in tiles)
            packed = tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=0)
            moments = quant_conv(encoder(packed))
            if device != primary:
                with _disable_current_modes():
                    moments = moments.to(primary)
            results.extend((position, moments[index:index + 1]) for index, position in enumerate(indices))
            batches += 1
    return results, batches


def _encode_on_replica(groups, modules, device, primary, batch_size, autocast, dtype, fuse_padding, tune_conv):
    mode = NineToothedVAEEncoderMode(fuse_encoder_padding=fuse_padding, tune_encoder_conv=tune_conv)
    with torch.cuda.device(device), torch.inference_mode(), torch.autocast('cuda', dtype=dtype, enabled=autocast), mode:
        result, batches = _run_encoder_tiles(groups, modules, device, primary, batch_size)
    return result, batches, mode.operations


def install_encoder_tile_dispatch(video_class):
    original = video_class._encode_clip

    @functools.wraps(original)
    def encode_clip(model, pixels):
        active = _active_encoder.get()
        if (active is None or not model.use_tiling or pixels.device.type != 'cuda'
                or pixels.shape[0] != 1 or pixels.shape[2] != 1
                or not torch.is_inference_mode_enabled()):
            return original(model, pixels)

        batch_size, counters, device_ids = active
        ys, heights, y_overlaps = model._split_tiles(
            pixels.shape[-2], model.tile_sample_min_height, model.tile_sample_min_overlap_height)
        xs, widths, x_overlaps = model._split_tiles(
            pixels.shape[-1], model.tile_sample_min_width, model.tile_sample_min_overlap_width)
        count = len(ys) * len(xs)
        primary = pixels.device
        activation_headroom = (batch_size + 1) * (1 << 30)
        if count < 2 or torch.cuda.mem_get_info(primary)[0] < activation_headroom:
            return original(model, pixels)

        groups = {}
        for row, (y, height) in enumerate(zip(ys, heights)):
            for column, (x, width) in enumerate(zip(xs, widths)):
                tile = pixels[..., y:y + height, x:x + width]
                groups.setdefault(tile.shape, []).append((row * len(xs) + column, tile))
        modules = (model.encoder, model.quant_conv)
        replicas = {}
        mode = _get_current_dispatch_mode()
        if len(device_ids) > 1 and primary.index in device_ids:
            tensors = _module_tensors(modules)
            minimum = sum(tensor.nbytes for tensor in tensors) + activation_headroom
            max_replicas = max(map(len, groups.values())) - 1
            for index in device_ids:
                if len(replicas) == max_replicas:
                    break
                device = torch.device('cuda', index)
                if device == primary or torch.cuda.mem_get_info(device)[0] < minimum:
                    continue
                try:
                    replicas[device] = _replicate_modules(modules, tensors, device)
                except torch.OutOfMemoryError:
                    continue

        # Restore the original row/column ordering before blending overlaps.
        topology = 1 + len(replicas)
        assigned = [[group[rank::topology] for group in groups.values()] for rank in range(topology)]
        if replicas:
            torch.cuda.current_stream(primary).synchronize()
            with ThreadPoolExecutor(max_workers=len(replicas)) as pool:
                futures = [pool.submit(_encode_on_replica, assigned[rank], replica, device, primary, batch_size,
                                       torch.is_autocast_enabled('cuda'), torch.get_autocast_dtype('cuda'),
                                       mode.fuse_encoder_padding, mode.tune_encoder_conv)
                           for rank, (device, replica) in enumerate(replicas.items(), 1)]
                results, batches = _run_encoder_tiles(assigned[0], modules, primary, primary, batch_size)
                for future in futures:
                    tiles, calls, operations = future.result()
                    results.extend(tiles)
                    batches += calls
                    mode.operations.update(operations)
        else:
            results, batches = _run_encoder_tiles(assigned[0], modules, primary, primary, batch_size)
        ordered = [None] * count
        for index, tile in results:
            ordered[index] = tile
        rows = [ordered[start:start + len(xs)] for start in range(0, count, len(xs))]
        ratio = model.spatial_compression_ratio
        counters['scheduled_tiles'] += count
        counters['encoder_batches'] += batches
        counters['tile_devices'] = [primary.index, *(device.index for device in replicas)]
        return model._stitch_tiles(rows, [value // ratio for value in y_overlaps],
                                   [value // ratio for value in x_overlaps])

    video_class._encode_clip = encode_clip


@contextmanager
def encoder_tile_batches(batch_size, counters, device_ids=()):
    setting = (batch_size, counters, device_ids) if batch_size > 1 or len(device_ids) > 1 else None
    token = _active_encoder.set(setting)
    try:
        yield
    finally:
        _active_encoder.reset(token)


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
        self.scheduled_tiles = 0
        self.decoder_batches = 0
        self.devices = int(os.getenv('SGCUP_VIDEO_VAE_DEVICES', '2'))
        self.batch_tiles = int(os.getenv('SGCUP_VIDEO_VAE_TILE_BATCH', '4'))
        if not 1 <= self.devices <= 4 or not 1 <= self.batch_tiles <= 4:
            raise ValueError('Video VAE device count and tile batch must be between 1 and 4')
        self.pool = ThreadPoolExecutor(max_workers=max(1, min(self.devices, len(device_ids)) - 1))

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
        tensors = _module_tensors(modules)
        # Account for the model copy and temporary decoder activations on each DCU.
        weight_bytes = sum(tensor.nbytes for tensor in tensors)
        minimum_free = weight_bytes + (self.batch_tiles + 1) * (1 << 30)
        for index in self.device_ids:
            device = torch.device('cuda', index)
            if device == primary or torch.cuda.mem_get_info(device)[0] < minimum_free:
                continue
            if len(self.replicas) >= min(self.devices - 1, tiles - 1):
                break
            try:
                self.replicas[device] = _replicate_modules(modules, tensors, device)
            except torch.OutOfMemoryError:
                # Keep the original placement usable even when other ranks are full.
                continue
        return tuple(self.replicas)

    def worker(self, device, work, primary, autocast, dtype):
        post_quant, decoder = self.replicas[device]
        mode = NineToothedVAEVideoMode()
        with torch.cuda.device(device), torch.inference_mode(), torch.autocast('cuda', dtype=dtype, enabled=autocast):
            with mode:
                return self.run_tiles(work, post_quant, decoder, device, primary), mode.operations

    def run_tiles(self, work, post_quant, decoder, device, primary):
        results = []
        for start in range(0, len(work), self.batch_tiles):
            group = work[start:start + self.batch_tiles]
            # Transfers preserve dtype under the strict dispatcher. Each item
            # retains its own batch axis throughout attention and normalization.
            with _disable_current_modes():
                local = [tile if tile.device == device else tile.to(device) for _, tile in group]
            packed = local[0] if len(local) == 1 else torch.cat(local, dim=0)
            decoded = decoder(post_quant(packed))
            if device != primary:
                with _disable_current_modes():
                    decoded = decoded.to(primary)
            results.extend((index, decoded[i:i + 1]) for i, (index, _) in enumerate(group))
        return results

    def decode_clip(self, model, latent, original):
        if latent.device.type != 'cuda' or latent.shape[0] != 1 or not torch.is_inference_mode_enabled():
            return original(model, latent)

        ratio = model.spatial_compression_ratio
        ys, heights, y_overlaps = model._split_tiles(
            latent.shape[-2] * ratio, model.tile_sample_min_height, model.tile_sample_min_overlap_height)
        xs, widths, x_overlaps = model._split_tiles(
            latent.shape[-1] * ratio, model.tile_sample_min_width, model.tile_sample_min_overlap_width)
        count = len(ys) * len(xs)
        if self.scheduled_tiles == 0 and self.batch_tiles > 1:
            # The primary must also have room for the grouped activations.
            if torch.cuda.mem_get_info(latent.device)[0] < (self.batch_tiles + 1) * (1 << 30):
                self.batch_tiles = 1
        devices = self.usable_devices(model, latent.device, count)
        if not devices and (self.batch_tiles == 1 or count == 1):
            return original(model, latent)

        tiles = [latent[..., y // ratio:y // ratio + height // ratio,
                        x // ratio:x // ratio + width // ratio]
                 for y, height in zip(ys, heights) for x, width in zip(xs, widths)]
        output = [None] * count
        workers = len(devices) + 1
        indexed_tiles = list(enumerate(tiles))
        self.scheduled_tiles += count
        self.decoder_batches += sum(
            (len(indexed_tiles[rank::workers]) + self.batch_tiles - 1) // self.batch_tiles
            for rank in range(workers))
        autocast = torch.is_autocast_enabled('cuda')
        dtype = torch.get_autocast_dtype('cuda')
        # Complete upstream producers before peer transfers read the tile views.
        if devices:
            torch.cuda.current_stream(latent.device).synchronize()
        futures = [self.pool.submit(self.worker, device, indexed_tiles[rank::workers],
                                    latent.device, autocast, dtype)
                   for rank, device in enumerate(devices, 1)]
        local = self.run_tiles(indexed_tiles[::workers], model.post_quant_conv,
                               model.decoder, latent.device, latent.device)
        for index, tile in local:
            output[index] = tile
        for future in futures:
            decoded, operations = future.result()
            self.mode.operations.update(operations)
            for index, tile in decoded:
                output[index] = tile

        rows = [output[start:start + len(xs)] for start in range(0, count, len(xs))]
        return model._stitch_tiles(rows, y_overlaps, x_overlaps)
