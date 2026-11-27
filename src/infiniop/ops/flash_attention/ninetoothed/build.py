import concurrent.futures
import os

import ninetoothed

import infiniop.ninetoothed.build

from . import flash_attention
from .flash_attention import CausalVariant


def _build_contiguous(premake, variant, kernel_name, output_dir):
    os.environ["NINETOOTHED_AOT_VARIANT_PROFILE"] = "contiguous"
    ninetoothed.make(*premake(**variant), caller="cuda", kernel_name=kernel_name,
                     output_dir=output_dir, num_warps=4, num_stages=1)


def build():

    env_vars_to_check = ["MACA_HOME", "MACA_PATH", "MACA_ROOT"]
    if any(var in os.environ for var in env_vars_to_check):
        return

    if os.getenv("INFINICORE_NINETOOTHED_PROFILE") == "fl2va":
        from .flash_attention_scaled import premake
        output_dir = infiniop.ninetoothed.build.BUILD_DIRECTORY_PATH
        variant = dict(with_kv_cache=0, emb_dim=128, is_causal=0, with_attn_mask=0,
                       causal_variant=2, dtype=ninetoothed.bfloat16, block_size_m=64, block_size_n=32)
        infiniop.ninetoothed.build.build(
            premake,
            dict(with_kv_cache=(0,), emb_dim=(64, 72, 128), is_causal=(0, 1),
                 with_attn_mask=(0,), causal_variant=(2,),
                 dtype=(ninetoothed.bfloat16,), block_size_m=(32,), block_size_n=(32,)),
            caller="cuda", op_name="flash_attention", output_dir=output_dir,
            extra_variants=(variant,),
        )
        pending = []
        for rows in (64, 128):
            name = f"flash_attention_bf16_bshd_{rows}_32_contiguous"
            if not all((output_dir / f"{name}.{suffix}").is_file() for suffix in ("h", "so")):
                pending.append((dict(variant, block_size_m=rows), name))
        if pending:
            # The worker for this op may build another op after returning to the outer pool.
            with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
                for parameters, name in pending:
                    executor.submit(_build_contiguous, premake, parameters, name, output_dir).result()
        return

    with_kv_cache_values = (0,)
    emb_dim_values = (16, 32, 64, 128, 256)
    is_causal_values = (0, 1)
    with_attn_mask_values = (0,)
    causal_variant_values = (CausalVariant.UPPER_LEFT, CausalVariant.LOWER_RIGHT)
    dtype_values = (ninetoothed.float16, ninetoothed.bfloat16, ninetoothed.float32)
    block_size_m_values = (256,)
    block_size_n_values = (64,)

    constexpr_param_grid = {
        "with_kv_cache": with_kv_cache_values,
        "emb_dim": emb_dim_values,
        "is_causal": is_causal_values,
        "with_attn_mask": with_attn_mask_values,
        "causal_variant": causal_variant_values,
        "dtype": dtype_values,
        "block_size_m": block_size_m_values,
        "block_size_n": block_size_n_values,
    }

    infiniop.ninetoothed.build.build(
        flash_attention.premake,
        constexpr_param_grid,
        caller="cuda",
        op_name="flash_attention",
        output_dir=infiniop.ninetoothed.build.BUILD_DIRECTORY_PATH,
    )
