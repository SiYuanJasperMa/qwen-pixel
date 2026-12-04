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
        marker.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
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
        archive = blobs / (layer['digest'].split(':')[1] + '.tar.gz')
        # Device nodes belong to the host; everything else keeps the image's layout.
        subprocess.run(['tar', '-xzf', str(archive), '-C', str(root), '--no-same-owner',
                        '--delay-directory-restore', '--exclude=dev/*', '--exclude=./dev/*'], check=True)
        apply_whiteouts(root)
        save(extracted_layers=index + 1)
    save(stage='complete', completed_at=time.time())
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
