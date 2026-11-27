"""Prepare additional local FL2VA cases from bundled scikit-image fixtures."""
import argparse
import hashlib
from importlib.resources import files
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cases = [
        {'id': 'astronaut-square', 'first_frame': 'astronaut.png',
         'text': 'The astronaut smiles and slowly turns her head. A quiet room hum is audible.',
         'seed': 51, 'height': 1024, 'width': 1024, 'num_frames': 124, 'steps': 50},
        {'id': 'coffee-landscape', 'first_frame': 'coffee.png',
         'text': 'Steam rises from the cup as the camera slowly moves closer. A café murmurs in the background.',
         'seed': 52, 'height': 448, 'width': 672, 'num_frames': 141, 'steps': 50},
    ]
    receipts = []
    for case in cases:
        name = case['first_frame']
        fixture = files('skimage.data').joinpath(name).read_bytes()
        (args.output_dir / name).write_bytes(fixture)
        receipts.append({'file': name, 'source': f'scikit-image data/{name}',
                         'sha256': hashlib.sha256(fixture).hexdigest()})
    for name, content in (('cases.json', cases), ('first-frame-provenance.json', receipts)):
        (args.output_dir / name).write_text(json.dumps(content, indent=2) + '\n')


if __name__ == '__main__':
    main()
