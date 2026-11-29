"""Check fixed backend selection and hash this build's required libraries.

This is a provenance check, not a replacement for GPU numerical validation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def collect_runtime_policy(root, prefix):
    root, prefix = Path(root).resolve(), Path(prefix).resolve()
    if prefix != (root / 'build/install').resolve():
        raise RuntimeError('The submitted install prefix must be this source build: ' + str(prefix))
    switches = {name: os.environ.get(name) for name in
                ('INFINILM_HYGON_NINETOOTHED_FLASH', 'SGCUP_TP_FP32')}
    if switches != {'INFINILM_HYGON_NINETOOTHED_FLASH': '1', 'SGCUP_TP_FP32': '0'}:
        raise RuntimeError('Source scripts/env.sh to select the submitted numerical paths: ' + repr(switches))
    optimization_mode = os.environ.get('SGCUP_H3_OPTIMIZATIONS')
    if optimization_mode not in ('0', '1'):
        raise RuntimeError('SGCUP_H3_OPTIMIZATIONS must be 1 (finals) or 0 (preliminary comparison)')
    switches['SGCUP_H3_OPTIMIZATIONS'] = optimization_mode
    for name, default in (('SGCUP_VIDEO_VAE_PARALLEL', '1'), ('SGCUP_VIDEO_VAE_FUSED_LINEAR', '1'),
                          ('SGCUP_VIDEO_VAE_ATTENTION_TILES', '1'), ('SGCUP_TRIM_BEFORE_VIDEO_DECODE', '1'),
                          ('SGCUP_VIDEO_VAE_ENCODER_FUSED_PADDING', '0'),
                          ('SGCUP_VIDEO_VAE_ENCODER_CONV_TILING', '1'),
                          ('SGCUP_H3_COMBINED_OUTPUT_COPIES', '0'),
                          ('SGCUP_H3_CONTIGUOUS_ATTENTION', '1'),
                          ('SGCUP_H3_WIDE_ATTENTION', '1'),
                          ('SGCUP_H3_ROUNDED_ROPE', optimization_mode),
                          ('SGCUP_H3_TEXT_PROJECTIONS', '0'),
                          ('SGCUP_RELEASE_CONDITION_ENCODER', '1'),
                          ('SGCUP_DEFER_H3_LOAD', '1'),
                          ('SGCUP_FL2VA_WEIGHT_LOAD', '1'),
                          ('SGCUP_QWEN_QKV', '1'),
                          ('SGCUP_AUDIO_VAE_FUSED_SNAKE', '0'), ('SGCUP_AUDIO_VAE_VECTOR_PHASES', '0'),
                          ('SGCUP_AUDIO_VAE_CONV_TILING', '0')):
        value = os.environ.get(name, default)
        if value not in ('0', '1'):
            raise RuntimeError(f'{name} must be 0 or 1')
        switches[name] = value
    for name, default in (('SGCUP_VIDEO_VAE_DEVICES', '2'), ('SGCUP_VIDEO_VAE_TILE_BATCH', '4'),
                          ('SGCUP_VIDEO_VAE_ENCODER_DEVICES', '1'),
                          ('SGCUP_VIDEO_VAE_ENCODER_TILE_BATCH', '2')):
        value = os.environ.get(name, default)
        if value not in ('1', '2', '3', '4'):
            raise RuntimeError(f'{name} must be between 1 and 4')
        switches[name] = value
    if os.environ.get('SGCUP_TP_MATMUL_KERNEL_DIR'):
        raise RuntimeError('The disabled optional FP32 path must not retain an external kernel directory')
    for name, relative in (('SGCUP_H3_ROPE_KERNEL_DIR', 'build/h3-rope'),
                           ('SGCUP_H3_ADALN_KERNEL_DIR', 'build/h3-adaln'),
                           ('SGCUP_QWEN_RMS_KERNEL_DIR', 'build/qwen-rms')):
        if Path(os.environ.get(name, '/missing-sgcup-kernel-directory')).resolve() != (root / relative).resolve():
            raise RuntimeError(name + ' must select this source build')

    paths = [prefix / 'lib' / name for name in
             ('libinfinirt.so', 'libinfiniop.so', 'libinfiniccl.so',
              'libinfinicore_cpp_api.so', 'mha_ninetoothed.so')]
    paths += [root / relative for relative in
              ('build/python/_infinilm.so',
               'Projects/InfiniCore/python/infinicore/lib/_infinicore.so',
               'build/h3-rope/minimax_h3_rope_cache_16_10000_F64_BF16_v65.so',
               'build/h3-adaln/minimax_h3_adaln_bf16.so',
               'build/h3-adaln/minimax_h3_gated_residual_bf16.so',
               'build/qwen-rms/sgcup_qwen_rms_v140_128.so',
               'build/qwen-rms/sgcup_qwen_rms_v140_5120.so')]
    if switches['SGCUP_H3_ROUNDED_ROPE'] == '1':
        paths.append(root / 'build/h3-rope/minimax_h3_apply_rope_bf16.so')
    if switches['SGCUP_QWEN_QKV'] == '1' or switches['SGCUP_H3_TEXT_PROJECTIONS'] == '1':
        if Path(os.environ.get('SGCUP_QWEN_QKV_KERNEL_DIR', '/missing-sgcup-kernel-directory')).resolve() != (
                root / 'build/qwen-qkv').resolve():
            raise RuntimeError('SGCUP_QWEN_QKV_KERNEL_DIR must select this source build')
        paths.append(root / 'build/qwen-qkv/sgcup_qwen_qkv_bf16.so')
    if switches['SGCUP_H3_TEXT_PROJECTIONS'] == '1':
        if Path(os.environ.get('SGCUP_H3_TEXT_KERNEL_DIR', '/missing-sgcup-kernel-directory')).resolve() != (
                root / 'build/h3-text').resolve():
            raise RuntimeError('SGCUP_H3_TEXT_KERNEL_DIR must select this source build')
        paths.append(root / 'build/h3-text/sgcup_h3_context_bf16.so')
    generated = root / 'Projects/InfiniCore/build/ninetoothed'
    for name in ('flash_attention_0_128_0_0_2_INFINI_DTYPE_BF16_64_32.so',
                 'flash_attention_bf16_bshd_64_32_contiguous.so'):
        if not (generated / name).is_file():
            raise RuntimeError(f'Missing the generated H3 attention kernel {name}')
    if (switches['SGCUP_H3_WIDE_ATTENTION'] == '1'
            and not (generated / 'flash_attention_bf16_bshd_128_32_contiguous.so').is_file()):
        raise RuntimeError('Missing the generated 128 × 32 H3 attention kernel')
    for operation in ('kv_caching', 'flash_attention', 'swiglu'):
        kernels = sorted(generated.glob(operation + '_*.so'))
        if not kernels:
            raise RuntimeError('Missing this build\'s NineToothed AOT kernels: ' + operation)
        paths += kernels

    libraries = {}
    for path in paths:
        actual = path.resolve()
        if not actual.is_relative_to(root) or not actual.is_file() or actual.stat().st_size == 0:
            raise RuntimeError('A required library is missing or outside this source build: ' + str(path))
        digest = hashlib.sha256()
        with actual.open('rb') as content:
            for chunk in iter(lambda: content.read(1024 * 1024), b''):
                digest.update(chunk)
        libraries[str(path.relative_to(root))] = {
            'path': str(actual), 'bytes': actual.stat().st_size, 'sha256': digest.hexdigest()}
    return {'scope': 'fixed backend selection and source-build library provenance',
            'switches': switches,
            'attention': 'NineToothed Hygon flash attention and MHA registration plugin',
            'tensor_parallel_linear': 'original InfiniCore GEMM followed by allreduce',
            'condition_qkv': ('NineToothed BF16 projection with FP32 accumulation'
                              if switches['SGCUP_QWEN_QKV'] == '1' else 'original InfiniCore GEMM'),
            'h3_text_projections': ('NineToothed BF16 context and refiner QKV with FP32 accumulation'
                                    if switches['SGCUP_H3_TEXT_PROJECTIONS'] == '1' else 'original InfiniCore GEMM'),
            'optional_fp32_matmul': 'disabled',
            'pythonpath': os.environ.get('PYTHONPATH', '').split(os.pathsep),
            'libraries': libraries}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    receipt = collect_runtime_policy(os.environ['SGCUP_ROOT'], os.environ['INFINI_ROOT'])
    if args.output:
        args.output.write_text(json.dumps(receipt, indent=2))
    print('SUBMITTED_RUNTIME_POLICY_VERIFIED', json.dumps(receipt), flush=True)
