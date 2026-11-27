"""Check decoded FL2VA media against the unchanged reference output."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import av


def presentation_times(frames):
    digest = hashlib.sha256()
    start = previous = end = None
    decoded_duration = Fraction()
    count = 0
    for frame, duration in frames:
        if frame.pts is None or frame.time_base is None:
            raise ValueError('Decoded frames must have presentation timestamps')
        timestamp = frame.pts * frame.time_base
        if previous is not None and timestamp <= previous:
            raise ValueError('Decoded presentation timestamps must strictly increase')
        if start is None:
            start = timestamp
        previous, end = timestamp, timestamp + duration
        decoded_duration += duration
        digest.update(f'{timestamp}\n'.encode('ascii'))
        count += 1
    if not count:
        raise ValueError('No decoded frames in stream')
    return {'count': count, 'start_seconds': str(start), 'end_seconds': str(end),
            'decoded_duration_seconds': str(decoded_duration), 'pts_sha256': digest.hexdigest()}


def inspect(path, num_frames):
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        metadata = {'width': video.width, 'height': video.height,
                    'fps': str(video.average_rate),
                    'codec': video.codec_context.name,
                    'pixel_format': video.codec_context.format.name,
                    'audio': [{'codec': stream.codec_context.name,
                               'sample_rate': stream.codec_context.sample_rate,
                               'channels': stream.codec_context.channels}
                              for stream in container.streams.audio]}
        metadata['video_timestamps'] = presentation_times(
            (frame, 1 / video.average_rate) for frame in container.decode(video))
        metadata['frames'] = metadata['video_timestamps']['count']
    assert metadata['frames'] == num_frames, metadata
    assert metadata['audio'], 'The output must contain audio'
    with av.open(str(path)) as container:
        audio = container.streams.audio[0]
        sample_rate = audio.codec_context.sample_rate
        timing = presentation_times((frame, Fraction(frame.samples, sample_rate))
                                    for frame in container.decode(audio))
        metadata['audio_timestamps'] = timing
        metadata['decoded_audio_samples'] = int(Fraction(timing['decoded_duration_seconds']) * sample_rate)
    assert metadata['decoded_audio_samples'] > 0, metadata
    return metadata


parser = argparse.ArgumentParser()
parser.add_argument('--reference', type=Path, required=True)
parser.add_argument('--video', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--num-frames', type=int, default=124)
args = parser.parse_args()
reference = inspect(args.reference, args.num_frames)
actual = inspect(args.video, args.num_frames)
assert actual == reference, {'reference': reference, 'actual': actual}
receipt = {'reference': reference, 'actual': actual, 'pass': True,
           'video_bytes': args.video.stat().st_size,
           'video_sha256': hashlib.sha256(args.video.read_bytes()).hexdigest()}
args.output.write_text(json.dumps(receipt, indent=2))
print('DECODED_MEDIA_SPECIFICATION_PASSED', json.dumps(actual), flush=True)
