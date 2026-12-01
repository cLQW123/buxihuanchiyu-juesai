"""Prepare pinned offline dependency archives on a network-enabled machine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import shutil
import tarfile
import time
from urllib.error import HTTPError
import urllib.request


ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def transfer_asset(url, headers, temporary, item, redirects):
    expected = item['bytes']
    offset = temporary.stat().st_size if temporary.is_file() else 0
    if offset >= expected:
        offset = 0
    if offset:
        headers['Range'] = f'bytes={offset}-'
    download_url = redirects.get(url, url)
    request = urllib.request.Request(download_url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except HTTPError as error:
        if download_url != url and error.code in (401, 403, 404, 410):
            # Expired signed CDN URLs need a fresh public GitHub redirect.
            redirects.pop(url, None)
        raise
    with response:
        if response.headers.get_content_type() == 'application/json':
            raise RuntimeError('GitHub returned metadata instead of an archive')
        if response.status == 206:
            expected_range = f'bytes {offset}-{expected - 1}/{expected}'
            if response.headers.get('Content-Range') != expected_range:
                raise RuntimeError('Download returned an unexpected Content-Range')
        elif response.status == 200:
            offset = 0
        else:
            raise RuntimeError(f'Unexpected HTTP response: {response.status}')
        final_url = response.geturl()
        if final_url and final_url != url:
            redirects[url] = final_url
        with temporary.open('ab' if offset else 'wb') as stream:
            while block := response.read1(1 << 16):
                if stream.tell() + len(block) > expected:
                    temporary.unlink(missing_ok=True)
                    raise RuntimeError('Downloaded asset exceeded its pinned size')
                stream.write(block)
    if temporary.stat().st_size != expected:
        raise RuntimeError('Incomplete transfer; verified length will be checked after resuming')
    if digest(temporary) != item['sha256']:
        temporary.unlink()
        raise RuntimeError('Downloaded asset failed SHA256 verification')


def download_asset(item, manifest, temporary, transport, redirects=None):
    if redirects is None:
        redirects = {}
    routes = ('direct', 'api') if transport == 'auto' else (transport,)
    failures = []
    for route in routes:
        try:
            headers = {'User-Agent': 'sgcup-offline-dependency-preparation',
                       'Accept': 'application/octet-stream'}
            if route == 'direct':
                url = ('https://github.com/' + manifest['repository'] + '/releases/download/'
                       + manifest['release_tag'] + '/' + item['file'])
            elif 'asset_id' in item:
                url = f"https://api.github.com/repos/{manifest['repository']}/releases/assets/{item['asset_id']}"
                headers['X-GitHub-Api-Version'] = '2022-11-28'
            else:
                endpoint = ('https://api.github.com/repos/' + manifest['repository']
                            + '/releases/tags/' + manifest['release_tag'])
                request = urllib.request.Request(endpoint, headers={
                    'User-Agent': headers['User-Agent'], 'Accept': 'application/vnd.github+json'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    release = json.load(response)
                if release.get('draft'):
                    raise RuntimeError('Dependency release is not public')
                asset = next((entry for entry in release['assets'] if entry['name'] == item['file']), None)
                if asset is None or asset['size'] != item['bytes']:
                    raise RuntimeError('Public release asset is missing or has an unexpected size')
                url = asset['url']
                headers['X-GitHub-Api-Version'] = '2022-11-28'
            offset = temporary.stat().st_size if temporary.is_file() else 0
            print('DOWNLOADING_OFFLINE_DEPENDENCY', item['file'], route, f'offset={offset}', flush=True)
            transfer_asset(url, headers, temporary, item, redirects)
            return
        except (OSError, HTTPException, RuntimeError, ValueError, StopIteration) as error:
            failures.append(route + ': ' + str(error))
            print('DEPENDENCY_DOWNLOAD_ROUTE_FAILED', item['file'], route, str(error), flush=True)
    raise RuntimeError('All public dependency download routes failed: ' + '; '.join(failures))


def verify_asset(path, item):
    if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
        raise RuntimeError('Dependency asset differs from the pinned manifest: ' + str(path))


def fetch_asset(item, manifest, directory, transport):
    path = directory / item['file']
    if path.is_file():
        verify_asset(path, item)
        return path
    temporary = path.with_name(path.name + '.partial')
    redirects = {}
    stalled_attempts = 0
    for attempt in range(24):
        offset = temporary.stat().st_size if temporary.is_file() else 0
        try:
            download_asset(item, manifest, temporary, transport, redirects)
            temporary.replace(path)
            return path
        except RuntimeError:
            if temporary.is_file() and temporary.stat().st_size > offset:
                stalled_attempts = 0
            else:
                stalled_attempts += 1
            if attempt == 23 or stalled_attempts == 6:
                raise
            time.sleep(max(1, stalled_attempts))


def prepare_archive(item, manifest, archives, offline, transport):
    path = archives / item['file']
    if path.is_file():
        verify_asset(path, item)
        return path
    if offline:
        raise RuntimeError('Missing offline asset: ' + str(path))
    parts = item.get('parts')
    if not parts:
        return fetch_asset(item, manifest, archives, transport)

    # Retain independently verified parts across an interrupted download.
    directory = path.with_name(path.name + '.parts')
    directory.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        files = list(pool.map(lambda part: fetch_asset(part, manifest, directory, transport), parts))
    temporary = path.with_name(path.name + '.partial')
    try:
        with temporary.open('wb') as archive:
            for part in files:
                with part.open('rb') as stream:
                    shutil.copyfileobj(stream, archive, length=4 * 1024 * 1024)
        verify_asset(temporary, item)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    for part in files:
        part.unlink()
    directory.rmdir()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'inputs')
    parser.add_argument('--archive-dir', type=Path, help='Use already downloaded release assets')
    parser.add_argument('--offline', action='store_true', help='Fail instead of downloading missing archives')
    parser.add_argument('--transport', choices=('auto', 'direct', 'api'), default='auto',
                        help='auto优先公开Release直链，失败后尝试API；两条路线均校验固定SHA256')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    archives = (args.archive_dir or output / 'archives').resolve()
    output.mkdir(parents=True, exist_ok=True)
    archives.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / 'dependencies/artifacts.json').read_text())
    receipt = []
    for item in manifest['artifacts']:
        path = prepare_archive(item, manifest, archives, args.offline, args.transport)
        with tarfile.open(path) as package:
            for member in package:
                name = Path(member.name)
                if name.is_absolute() or '..' in name.parts or member.issym() or member.islnk():
                    raise RuntimeError('Unsafe dependency archive entry: ' + member.name)
            package.extractall(output, filter='data')
        receipt.append(item)
    lock = json.loads((ROOT / 'dependencies/offline-lock.json').read_text())
    for item in lock['wheels']:
        assert digest(output / 'wheelhouse' / item['file']) == item['sha256'], item['file']
    vendor = json.loads((output / 'vendor-triton/VENDOR_PROVENANCE.json').read_text())
    for name, item in vendor['files'].items():
        assert digest(output / 'vendor-triton' / name) == item['sha256'], name
    tool = json.loads((output / 'vendor-xmake/VENDOR_PROVENANCE.json').read_text())
    for name, item in tool['files'].items():
        assert digest(output / 'vendor-xmake' / name) == item['sha256'], name
    compatibility = json.loads((ROOT / 'dependencies/xmake-compat.json').read_text())
    for name, expected in compatibility['files'].items():
        if digest(output / 'xmake-compat' / name) != expected:
            raise RuntimeError('Altered offline xmake dependency: ' + name)
    (output / 'dependency-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('OFFLINE_DEPENDENCIES_PREPARED', len(lock['wheels']), len(vendor['files']), flush=True)


if __name__ == '__main__':
    main()
