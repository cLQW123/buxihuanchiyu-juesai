"""Capture one complete H3 call while running the official FL2VA workload."""
import argparse
import ctypes
import functools
import json
from pathlib import Path
import runpy
import sys
import time

from torch.cuda import profiler
from infinilm.multimodal.minimax_h3 import MiniMaxH3TransformerRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile-step', type=int, default=3)
    parser.add_argument('generation_arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    generation_arguments = args.generation_arguments
    if args.profile_step < 1 or generation_arguments[:1] != ['fl2va']:
        parser.error('Supply a positive profile step and the official fl2va arguments')
    annotations = ctypes.CDLL('libroctx64.so')

    original = MiniMaxH3TransformerRunner.__call__
    calls = 0

    @functools.wraps(original)
    def traced(self, inputs, **kwargs):
        nonlocal calls
        calls += 1
        if calls != args.profile_step:
            return original(self, inputs, **kwargs)
        profiler.start()
        annotations.roctxRangePushA(b'FL2VA H3 hot forward')
        started = time.perf_counter()
        start_ns = time.time_ns()
        try:
            return original(self, inputs, **kwargs)
        finally:
            end_ns = time.time_ns()
            annotations.roctxRangePop()
            profiler.stop()
            print('H3_PROFILE_STEP', json.dumps({'step': calls, 'sequence_length': inputs.position_ids.shape[0],
                                                 'seconds': time.perf_counter() - started,
                                                 'start_wall_ns': start_ns, 'end_wall_ns': end_ns}), flush=True)

    MiniMaxH3TransformerRunner.__call__ = traced
    entry = Path(__file__).with_name('run.py').resolve()
    sys.argv = [str(entry), *generation_arguments]
    try:
        runpy.run_path(str(entry), run_name='__main__')
        if calls < args.profile_step:
            raise RuntimeError(f'Profile step {args.profile_step} was outside the actual {calls} H3 calls')
    finally:
        MiniMaxH3TransformerRunner.__call__ = original


if __name__ == '__main__':
    main()
