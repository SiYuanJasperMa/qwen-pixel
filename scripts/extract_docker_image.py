"""Materialize a Docker Hub image's root filesystem on cloud storage without Docker.

The registry is read anonymously through the pod's HTTP proxy. Layers are
extracted in order and whiteout markers are applied, so the image's own
interpreter and libraries can be run directly on the host.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

REGISTRY = 'https://registry-1.docker.io/v2/'
REPOSITORY = 'vllm/vllm-openai'
ACCEPT = ('application/vnd.oci.image.index.v1+json, '
          'application/vnd.docker.distribution.manifest.list.v2+json, '
          'application/vnd.docker.distribution.manifest.v2+json')


def request(url, token, output, accept=None):
    command = ['curl', '-sS', '-L', '--retry', '5', '--retry-delay', '5',
               '--connect-timeout', '30', '--max-time', '3600',
               '-o', str(output), '-w', '%{http_code}']
    if token:
        command += ['-H', 'Authorization: Bearer ' + token]
    if accept:
        command += ['-H', 'Accept: ' + accept]
    code = subprocess.run(command + [url], stdout=subprocess.PIPE, text=True, check=True).stdout
    if code != '200':
        raise RuntimeError('Registry returned ' + code + ' for ' + url)


def apply_whiteouts(root):
    found = subprocess.run(['find', str(root), '-name', '.wh.*'], stdout=subprocess.PIPE, text=True, check=True)
    for name in found.stdout.splitlines():
        marker = Path(name)
        if marker.name == '.wh..wh..opq':
            for entry in marker.parent.iterdir():
                if entry != marker:
                    subprocess.run(['rm', '-rf', '--', str(entry)], check=True)
        else:
            target = marker.with_name(marker.name[len('.wh.'):])
            subprocess.run(['rm', '-rf', '--', str(target)], check=False)
        marker.chmod(0o644)
        marker.unlink()


def write_file(target, content, executable):
    # Whiteout markers are stored unreadable; a resumed layer may meet its own copy.
    if target.exists() and not os.access(target, os.W_OK):
        target.chmod(0o644)
    target.write_bytes(content)
    if executable:
        target.chmod(0o755)


def extract_layer(archive, root, workers):
    """Create a layer's files with many threads; network storage is slow per file."""
    with tarfile.open(archive, 'r:gz') as tar:
        members = [m for m in tar if not m.name.lstrip('./').startswith('dev/')]
    names = {m.name for m in members}
    folders = {root / m.name for m in members if m.isdir()}
    folders.update((root / m.name).parent for m in members if m.isfile())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Parents exist before any file is written, so directory creation also runs in parallel.
        wanted = {p for folder in folders for p in [folder] + list(folder.parents)}
        wanted = {p for p in wanted if p == root or root in p.parents}
        deepest = max((len(p.relative_to(root).parts) for p in wanted), default=0)
        for depth in range(1, deepest + 1):
            level = [p for p in wanted if len(p.relative_to(root).parts) == depth]
            list(pool.map(lambda p: p.mkdir(exist_ok=True), level))
    with tarfile.open(archive, 'r:gz') as tar, ThreadPoolExecutor(max_workers=workers) as pool:
        pending, links = [], []

        def drain(limit):
            while len(pending) >= limit:
                pending.pop(0).result()

        for member in tar:
            if member.name not in names:
                continue
            target = root / member.name
            if member.issym() or member.islnk():
                links.append(member)
            elif member.isfile():
                source = tar.extractfile(member)
                if source is None:
                    continue
                executable = bool(member.mode & 0o111)
                if member.size >= 64 * 1024 ** 2:
                    write_file(target, source.read(), executable)
                else:
                    pending.append(pool.submit(write_file, target, source.read(), executable))
                    drain(256)
        for future in pending:
            future.result()
        for member in links:
            target = root / member.name
            if member.issym():
                if not (target.is_symlink() and os.readlink(target) == member.linkname):
                    if target.is_symlink() or target.exists():
                        target.unlink()
                    target.symlink_to(member.linkname)
            elif not target.exists():
                os.link(root / member.linkname, target)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--extract-workers', type=int, default=48)
    p.add_argument('--start-layer', type=int, default=0)
    args = p.parse_args()
    if not str(args.workspace.resolve()).startswith('/mnt/bn/'):
        raise ValueError('The image must be materialized on cloud storage')
    blobs, root = args.workspace / 'blobs', args.workspace / 'rootfs'
    blobs.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    state = {'image': REPOSITORY + ':' + args.tag, 'stage': 'resolving', 'started_at': time.time()}

    def save(**values):
        state.update(values, updated_at=time.time())
        (args.workspace / 'state.json').write_text(json.dumps(state, indent=2) + '\n')

    token = json.loads(subprocess.run(
        ['curl', '-sS', '--retry', '5', 'https://auth.docker.io/token?service=registry.docker.io&scope='
         + 'repository:' + REPOSITORY + ':pull'], stdout=subprocess.PIPE, text=True, check=True).stdout)['token']
    manifest_path = args.workspace / 'manifest.json'
    request(REGISTRY + REPOSITORY + '/manifests/' + args.tag, token, manifest_path, ACCEPT)
    manifest = json.loads(manifest_path.read_text())
    if 'manifests' in manifest:
        selected = next(m for m in manifest['manifests'] if m['platform']['architecture'] == 'amd64')
        request(REGISTRY + REPOSITORY + '/manifests/' + selected['digest'], token, manifest_path,
                'application/vnd.docker.distribution.manifest.v2+json')
        manifest = json.loads(manifest_path.read_text())
    request(REGISTRY + REPOSITORY + '/blobs/' + manifest['config']['digest'], token,
            args.workspace / 'image_config.json')
    config = json.loads((args.workspace / 'image_config.json').read_text())
    layers = manifest['layers']
    save(stage='downloading', layers=len(layers), compressed_bytes=sum(x['size'] for x in layers),
         image_env=config['config'].get('Env', []), image_digest=manifest['config']['digest'])

    def fetch(layer):
        name = layer['digest'].split(':')[1]
        target = blobs / (name + '.tar.gz')
        if target.exists() and target.stat().st_size == layer['size']:
            return name, 'reused'
        partial = target.with_suffix('.partial')
        request(REGISTRY + REPOSITORY + '/blobs/' + layer['digest'], token, partial)
        if partial.stat().st_size != layer['size']:
            raise RuntimeError('Truncated layer ' + name)
        partial.replace(target)
        return name, 'downloaded'

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(fetch, layers))
    save(stage='extracting', download_seconds=round(time.time() - started, 1),
         layers_downloaded=sum(1 for _, how in results if how == 'downloaded'))
    for index, layer in enumerate(layers):
        if index < args.start_layer:
            continue
        archive = blobs / (layer['digest'].split(':')[1] + '.tar.gz')
        # Device nodes belong to the host; everything else keeps the image's layout.
        extract_layer(archive, root, args.extract_workers)
        apply_whiteouts(root)
        save(extracted_layers=index + 1)
    save(stage='complete', completed_at=time.time())
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
