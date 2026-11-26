"""Download a pinned public BGE model, verify LFS SHA256, and save provenance.

This script only downloads public model files. It never sends local documents.
The canonical publisher is BAAI on Hugging Face; hf-mirror is a transport mirror.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import time

import requests

PRESETS = {
    'zh': ('BAAI/bge-small-zh-v1.5', '7999e1d3359715c523056ef9478215996d62a620'),
    'en': ('BAAI/bge-small-en-v1.5', '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'),
}
FILES = ['config.json', 'tokenizer_config.json', 'special_tokens_map.json',
         'vocab.txt', 'tokenizer.json', 'model.safetensors', 'README.md',
         '1_Pooling/config.json', 'sentence_bert_config.json']


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language', choices=sorted(PRESETS), default='zh')
    parser.add_argument('--target', type=Path)
    args = parser.parse_args()
    repo, revision = PRESETS[args.language]
    if args.target is None:
        args.target = Path(__file__).resolve().parents[1] / 'models' / repo.split('/')[-1]
    target = args.target.resolve(); target.mkdir(parents=True, exist_ok=True)
    manifest = dict(repo_id=repo, revision=revision, canonical_source=f'https://huggingface.co/{repo}',
                    transport='https://hf-mirror.com', retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                    license='MIT (publisher model card)', files=[], failed_attempts=[])
    session = requests.Session()
    api_url = f'https://hf-mirror.com/api/models/{repo}/revision/{revision}?blobs=true'
    response = session.get(api_url, timeout=(7, 35)); response.raise_for_status()
    info = response.json()
    if info.get('sha') != revision:
        raise RuntimeError('Unexpected model revision')
    metadata = {x['rfilename']: x for x in info['siblings']}
    (target / 'publisher_metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    for name in FILES:
        path = target / name; path.parent.mkdir(parents=True, exist_ok=True)
        meta = metadata[name]; expected = meta.get('lfs', {}).get('sha256')
        expected_size = meta.get('size')
        if path.exists() and (expected_size is None or path.stat().st_size == expected_size) and (not expected or sha256(path) == expected):
            status = 'already_present'
        else:
            # Large HF LFS redirects may be unreachable from this network. The
            # publisher's ModelScope replica is accepted only when its bytes
            # match the pinned Hugging Face LFS SHA256 above.
            url = (f'https://modelscope.cn/models/{repo}/resolve/master/{name}'
                   if expected else f'https://hf-mirror.com/{repo}/resolve/{revision}/{name}')
            tmp = path.with_name(path.name + '.part')
            tick = time.perf_counter()
            try:
                with session.get(url, stream=True, timeout=(10, 30)) as r:
                    r.raise_for_status()
                    with tmp.open('wb') as f:
                        for block in r.iter_content(1024 * 1024):
                            if block: f.write(block)
                        f.flush(); os.fsync(f.fileno())
                if expected_size is not None and tmp.stat().st_size != expected_size:
                    raise RuntimeError(f'Unexpected size for {name}')
                if expected and sha256(tmp) != expected:
                    raise RuntimeError(f'SHA256 mismatch for {name}')
                os.replace(tmp, path); status = 'downloaded'
                print(name, path.stat().st_size, round(time.perf_counter()-tick, 2), 'seconds', flush=True)
            except Exception as exc:
                manifest['failed_attempts'].append(dict(file=name,error=repr(exc)))
                (target / 'download_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
                raise
        manifest['files'].append(dict(path=name,bytes=path.stat().st_size,sha256=sha256(path),
                                      publisher_lfs_sha256=expected,status=status,
                                      transport_source=(f'https://modelscope.cn/models/{repo}/resolve/master/{name}'
                                                        if expected else f'https://hf-mirror.com/{repo}/resolve/{revision}/{name}')))
        (target / 'download_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest['status'] = 'complete'
    (target / 'download_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='complete',target=str(target),revision=revision),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
