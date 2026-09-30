#!/usr/bin/env python
"""
Upload reasoning traces and linguistic profiles to HuggingFace Datasets.

Files are uploaded individually rather than as archives, so no intermediate disk
space is needed; large files are handled by LFS automatically.

Authenticate first with:  huggingface-cli login

    python scripts/upload_to_hf.py --repo <user>/style-of-thinking --dry-run
    python scripts/upload_to_hf.py --repo <user>/style-of-thinking
"""
Carica tracce e profili su HuggingFace Datasets.

Carica i file direttamente (niente archivi intermedi): utile perche' la macchina
di lavoro ha poco spazio libero. I file grandi passano automaticamente per LFS.

Richiede l'autenticazione:   huggingface-cli login
Uso:
    python scripts/upload_to_hf.py --repo <utente>/lingdrift --dry-run
    python scripts/upload_to_hf.py --repo <utente>/lingdrift
"""
import argparse, os, sys

SRC = os.environ.get('STYLE_OF_THINKING_DATA', '/home/alessio/LingDrift/data')
MODELS = ['qwen3-1.7b', 'qwen3-4b', 'qwen3-8b', 'qwen3-14b', 'qwen3-32b',
          'olmo-3-7b-think', 'glm-z1-9b-0414',
          'deepseek-r1-distill-llama-70b', 'deepseek-r1-distill-qwen-32b']
DATASETS = ['gpqa_main', 'musr_murder_mysteries', 'strategyqa_train', 'bbh_selected']

def plan():
    """(percorso locale, percorso nel repo HF, byte) per ogni file da caricare."""
    out = []
    for m in MODELS:
        for ds in DATASETS:
            t = f'{SRC}/traces/{m}/{ds}.jsonl'
            if os.path.exists(t):
                out.append((t, f'traces/{m}/{ds}.jsonl', os.path.getsize(t)))
            p = f'{SRC}/profiled/{m}/{ds}_full.csv'
            if os.path.exists(p):
                out.append((p, f'profiled/{m}/{ds}_full.csv', os.path.getsize(p)))
    for ds in DATASETS:
        p = f'{SRC}/profiled/prompts/{ds}_prompts.csv'
        if os.path.exists(p):
            out.append((p, f'profiled/prompts/{ds}_prompts.csv', os.path.getsize(p)))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True, help='e.g. alemiaschi/style-of-thinking')
    ap.add_argument('--private', action='store_true', default=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    files = plan()
    tot = sum(s for _, _, s in files)
    print(f'{len(files)} files, {tot/1024**3:.2f} GB total')
    missing = [(m, ds) for m in MODELS for ds in DATASETS
               if not os.path.exists(f'{SRC}/profiled/{m}/{ds}_full.csv')]
    if missing:
        print(f'WARNING: {len(missing)} missing profiles: {missing[:5]}')
    if a.dry_run:
        for _, dst, s in files[:10]:
            print(f'  {s/1024**2:8.1f} MB  {dst}')
        print('  ...')
        return

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type='dataset', private=a.private, exist_ok=True)
    for src, dst, s in files:
        print(f'  -> {dst} ({s/1024**2:.1f} MB)', flush=True)
        api.upload_file(path_or_fileobj=src, path_in_repo=dst,
                        repo_id=a.repo, repo_type='dataset')
    api.upload_file(path_or_fileobj='data/DATASET_CARD.md', path_in_repo='README.md',
                    repo_id=a.repo, repo_type='dataset')
    print(f'done: https://huggingface.co/datasets/{a.repo}')

if __name__ == '__main__':
    main()
