"""Generate and compare matched FL2VA cases with fresh output and timing records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from check_inputs import ROOT, first_frame_record, model_record, resolve_first_frame
from create_reference import COMPARE_SHA


GPU_LIST = '0,1,2,3,4,5,6,7'
ENTRY_DIR = ROOT / 'Projects/InfiniLM/examples'
TIMING = re.compile(r'^\s*([a-z][a-z0-9_.]*)\s+(\d+\.\d+) s(?: \((\d+) calls?[^\n]*\))?', re.M)


def read_cases(path):
    cases = json.loads(path.read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError('The case file must contain a nonempty JSON array')
    ids = set()
    for case in cases:
        identifier = case['id']
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', identifier) or identifier in ids:
            raise ValueError(f'Invalid or duplicate case id: {identifier!r}')
        ids.add(identifier)
        if not isinstance(case['text'], str) or not case['text'].strip():
            raise ValueError(f'{identifier} requires a nonempty text prompt')
        for field in ('seed', 'num_frames', 'steps', 'height', 'width'):
            if field not in case and field in ('height', 'width'):
                continue
            if type(case[field]) is not int or case[field] < int(field != 'seed'):
                raise ValueError(f'{identifier} has invalid {field}')
        if ('height' in case) != ('width' in case) or case['steps'] < 2:
            raise ValueError(f'{identifier} requires both dimensions if provided and at least two steps')
        frame = case.get('first_frame')
        case['first_frame'] = str(resolve_first_frame(path.parent / frame if frame else None))
    return cases


def write_json(path, record):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def run_stage(command, log, env=None, sample=False):
    counters = sorted(Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_used'))
    samples = []

    def collect():
        values = {}
        for counter in counters:
            try:
                values[counter.parents[1].name] = int(counter.read_text())
            except (OSError, ValueError):
                continue
        if values:
            samples.append({'elapsed_seconds': time.monotonic() - started, 'devices_bytes': values})

    started = time.monotonic()
    with log.open('w') as stream:
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env) as process:
            if sample:
                while True:
                    collect()
                    try:
                        status = process.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            else:
                status = process.wait()
    result = {'command': command, 'exit': status, 'wall_seconds': time.monotonic() - started}
    if samples:
        write_json(log.with_suffix('.vram.json'), samples)
        result['vram'] = {
            'scope': 'periodic device-level sysfs samples in bytes',
            'sample_count': len(samples),
            'max_device_bytes': max(max(item['devices_bytes'].values()) for item in samples),
            'max_sum_bytes': max(sum(item['devices_bytes'].values()) for item in samples),
        }
    return result


def generation_record(path, video, record):
    metrics = {}
    for name, duration, calls in TIMING.findall(path.read_text(errors='replace')):
        metrics[name] = {'seconds': float(duration)}
        if calls:
            metrics[name]['calls'] = int(calls)
    if record['exit'] != 0 or not video.is_file() or not video.stat().st_size:
        raise RuntimeError(f'Generation failed, see {path}')
    if not {'generation.pipeline_total', 'total.end_to_end', 'output.media_encode'} <= metrics.keys():
        raise RuntimeError(f'Incomplete timing report, see {path}')
    record['timings'] = metrics
    record['generation_and_media_seconds'] = (
        metrics['generation.pipeline_total']['seconds'] + metrics['output.media_encode']['seconds'])
    with video.open('rb') as stream:
        record['video_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_pair(directory, case, model, reference, video):
    log = directory / 'compare.log'
    compare = [sys.executable, str(ENTRY_DIR / 'minimax_h3_compare.py'), '--tasks', 'fl2va',
               '--model-path', model, '--first-frame', case['first_frame'],
               '--reference-fl2va-video', str(reference), '--infinilm-fl2va-video', str(video),
               '--output-dir', str(directory / 'comparison')]
    check = run_stage(compare, log)
    report = log.read_text(errors='replace').rsplit('[result] MiniMax-H3 video comparison', 1)
    ssim = re.search(r'Average SSIM:\s*([+-]?\d+(?:\.\d+)?)%', report[-1])
    if (check['exit'] or len(report) != 2 or not ssim
            or not all(re.search(rf'\b{field}:\s+PASS\b', report[-1]) for field in ('Size', 'Length'))):
        raise RuntimeError(f'Video comparison failed, see {log}')
    media = directory / 'media.json'
    specification = run_stage([sys.executable, str(ROOT / 'scripts/verify_media.py'),
                               '--reference', str(reference), '--video', str(video),
                               '--num-frames', str(case['num_frames']), '--output', str(media)],
                              directory / 'media.log')
    if specification['exit']:
        raise RuntimeError(f'Media specification check failed, see {directory / "media.log"}')
    return {'ssim_percent': float(ssim[1]), 'media': json.loads(media.read_text()),
            'comparison': check, 'specification': specification}


def run_case(case, model, directory, record, compare_preliminary):
    fixed = ['--model-path', model, '--first-frame', case['first_frame'], '--text=' + case['text'],
             '--seed', str(case['seed']), '--num-frames', str(case['num_frames']),
             '--steps', str(case['steps'])]
    for dimension in ('height', 'width'):
        if dimension in case:
            fixed += [f'--{dimension}', str(case[dimension])]
    reference_directory = directory / 'reference'
    command = [sys.executable, str(ROOT / 'scripts/create_reference.py'), *fixed,
               '--output-dir', str(reference_directory)]
    record['reference'] = run_stage(command, directory / 'reference-controller.log', sample=True)
    reference = reference_directory / 'reference.mp4'
    generation_record(reference_directory / 'generation.log', reference, record['reference'])
    for target in ('finals', 'preliminary') if compare_preliminary else ('finals',):
        target_dir = directory / target
        target_dir.mkdir()
        video = target_dir / 'generated.mp4'
        log = target_dir / 'generation.log'
        env = os.environ.copy()
        env['SGCUP_H3_OPTIMIZATIONS'] = '1' if target == 'finals' else '0'
        if target == 'preliminary':
            env['SGCUP_VIDEO_VAE_PARALLEL'] = '0'
            env['SGCUP_VIDEO_VAE_FUSED_LINEAR'] = '0'
            env['SGCUP_VIDEO_VAE_ATTENTION_TILES'] = '0'
            env['SGCUP_VIDEO_VAE_ENCODER_TILE_BATCH'] = '1'
            env['SGCUP_VIDEO_VAE_ENCODER_DEVICES'] = '1'
            env['SGCUP_VIDEO_VAE_ENCODER_FUSED_PADDING'] = '0'
            env['SGCUP_VIDEO_VAE_ENCODER_CONV_TILING'] = '0'
            env['SGCUP_TRIM_BEFORE_VIDEO_DECODE'] = '0'
            env['SGCUP_AUDIO_VAE_FUSED_SNAKE'] = '0'
            env['SGCUP_AUDIO_VAE_VECTOR_PHASES'] = '0'
            env['SGCUP_AUDIO_VAE_CONV_TILING'] = '0'
            env['SGCUP_H3_COMBINED_OUTPUT_COPIES'] = '0'
            env['SGCUP_H3_CONTIGUOUS_ATTENTION'] = '0'
            env['SGCUP_H3_WIDE_ATTENTION'] = '0'
            env['SGCUP_RELEASE_CONDITION_ENCODER'] = '0'
            env['SGCUP_DEFER_H3_LOAD'] = '0'
            env['SGCUP_FL2VA_WEIGHT_LOAD'] = '0'
        env['SGCUP_RUN_EVIDENCE'] = str(target_dir)
        command = [sys.executable, str(ROOT / 'scripts/run.py'), 'fl2va', *fixed,
                   '--gpus', GPU_LIST, '--output', str(video)]
        record[target] = run_stage(command, log, env, sample=True)
        generation_record(log, video, record[target])
        record[target].update(verify_pair(target_dir, case, model, reference, video))
        record[target]['speedup_vs_reference_generation_and_media'] = (
            record['reference']['generation_and_media_seconds'] / record[target]['generation_and_media_seconds'])
    if compare_preliminary:
        record['speedup_vs_preliminary_generation_and_media'] = (
            record['preliminary']['generation_and_media_seconds'] / record['finals']['generation_and_media_seconds'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--cases', type=Path, default=ROOT / 'reproduce/finals-cases.json')
    parser.add_argument('--compare-preliminary', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    cases = read_cases(args.cases.resolve())
    model = model_record(args.model_path)
    if hashlib.sha256((ENTRY_DIR / 'minimax_h3_compare.py').read_bytes()).hexdigest() != COMPARE_SHA:
        raise RuntimeError('The pinned organizer comparison script was changed')
    output.mkdir(parents=True, exist_ok=False)
    summary = {'model': model, 'cases': []}
    for case in cases:
        directory = output / case['id']
        directory.mkdir()
        record = {'input': case, 'first_frame': first_frame_record(case['first_frame']), 'pass': False}
        summary['cases'].append(record)
        print('FL2VA_CASE_STARTED', case['id'], flush=True)
        try:
            run_case(case, model['path'], directory, record, args.compare_preliminary)
            record['pass'] = True
        except (OSError, RuntimeError, ValueError) as error:
            record['error'] = str(error)
        finally:
            write_json(output / 'results.json', summary)
        print('FL2VA_CASE_RESULT', case['id'], record['pass'], record.get('error', ''), flush=True)
    return int(not all(record['pass'] for record in summary['cases']))


if __name__ == '__main__':
    raise SystemExit(main())
