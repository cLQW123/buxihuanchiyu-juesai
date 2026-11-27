"""Package the pinned finals source, offline dependencies and selected evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

from prepare_published import export_archive, git


ROOT = Path(__file__).resolve().parent.parent
DEPENDENCIES = ('wheelhouse', 'vendor-triton', 'vendor-xmake', 'dependency-receipt.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True, help='Directory containing the selected validation evidence')
    args = parser.parse_args()
    output = args.output.resolve()
    evidence = args.evidence.resolve(strict=True)
    if output.exists() or output.is_relative_to(evidence):
        raise RuntimeError('Choose an unused output path outside the evidence directory')
    if not evidence.is_dir():
        raise ValueError('The evidence input must be a directory')
    if git(ROOT, 'status', '--porcelain'):
        raise RuntimeError('Commit the exact finals source before packaging')
    for name in DEPENDENCIES:
        (ROOT / 'inputs' / name).resolve(strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = 'buxihuanchiyu'
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staging = Path(directory)
        source = staging / 'sources.tar.gz'
        export_archive(ROOT, source, git(ROOT, 'rev-parse', 'HEAD'), 'local-finals-commit',
                       include_competition_frame=False)
        temporary = staging / 'submission.tar'
        with tarfile.open(temporary, 'w') as archive, tarfile.open(source, 'r:gz') as tracked:
            for member in tracked:
                content = tracked.extractfile(member) if member.isfile() else None
                member.name = f'{prefix}/{member.name}'
                # An inherited PAX path would override the new name on extraction.
                member.pax_headers.pop('path', None)
                if member.islnk():
                    member.linkname = f'{prefix}/{member.linkname}'
                    member.pax_headers.pop('linkpath', None)
                archive.addfile(member, content)
            for name in DEPENDENCIES:
                archive.add(ROOT / 'inputs' / name, arcname=f'{prefix}/inputs/{name}')
            compatibility = ROOT / 'inputs/xmake-compat'
            if compatibility.is_dir():
                manifest = json.loads((ROOT / 'dependencies/xmake-compat.json').read_text())
                for name, expected in manifest['files'].items():
                    path = compatibility / name
                    with path.open('rb') as stream:
                        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                            raise RuntimeError('Altered xmake compatibility file: ' + name)
                    archive.add(path, arcname=f'{prefix}/inputs/xmake-compat/{name}')
            archive.add(evidence, arcname=f'{prefix}/evidence/finals')
        with tarfile.open(temporary) as archive:
            members = set(archive.getnames())
            assert all(name.startswith(prefix + '/') for name in members)
            assert f'{prefix}/SOURCE_PROVENANCE.json' in members
            assert f'{prefix}/assets/competition-first-frame.png' not in members
            assert not any(path.endswith('.safetensors') for path in members)
        temporary.replace(output)
    with output.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    output.with_suffix(output.suffix + '.sha256').write_text(f'{digest}  {output.name}\n')
    print('FINALS_PACKAGE_READY', output, output.stat().st_size, digest, flush=True)


if __name__ == '__main__':
    main()
