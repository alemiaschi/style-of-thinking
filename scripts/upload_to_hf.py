#!/usr/bin/env python3
"""Upload the reasoning traces and linguistic profiles to the Hugging Face Hub.

The dataset is created PRIVATE and GATED (automatic approval). Gating is a
repository-level setting on the Hub, and this repository contains the GPQA
traces, whose authors ask that the questions not be posted online in plain
text; automatic approval honours that request without anyone having to vet
individual users.

Sentence-level profiles are stripped of `thinking_token_entropies` before
upload. That column holds a per-token entropy list repeated on every sentence
row, it is not used by any analysis in the paper, and it accounts for 99.9%
of the 74 GB those files take on disk (which become ~32 MB without it).

Usage:
    python scripts/upload_to_hf.py --repo alemiaschi/style-of-thinking --dry-run
    python scripts/upload_to_hf.py --repo alemiaschi/style-of-thinking

Requires `huggingface-cli login` first.
"""
import argparse
import os
import shutil
import tempfile

SRC = os.environ.get('STYLE_OF_THINKING_DATA', 'data')

# The seven models of the paper.
MODELS = ['qwen3-1.7b', 'qwen3-4b', 'qwen3-8b', 'qwen3-14b', 'qwen3-32b',
          'olmo-3-7b-think', 'glm-z1-9b-0414']
DATASETS = ['gpqa_main', 'musr_murder_mysteries', 'strategyqa_train', 'bbh_selected']

DROP_COLUMNS = ['thinking_token_entropies']


def strip_parquet(src, dst):
    """Copy a sentence-level profile without the per-token entropy column."""
    import pyarrow.parquet as pq
    keep = [c for c in pq.ParquetFile(src).schema_arrow.names if c not in DROP_COLUMNS]
    pq.write_table(pq.read_table(src, columns=keep), dst, compression='zstd')
    return os.path.getsize(dst)


def plan(stage):
    """(local path, path in the HF repo, bytes) for every file to upload."""
    out = []
    for m in MODELS:
        for ds in DATASETS:
            t = f'{SRC}/traces/{m}/{ds}.jsonl'
            if os.path.exists(t):
                out.append((t, f'traces/{m}/{ds}.jsonl', os.path.getsize(t)))
            p = f'{SRC}/profiled/{m}/{ds}_full.csv'
            if os.path.exists(p):
                out.append((p, f'profiled/{m}/{ds}_full.csv', os.path.getsize(p)))
            s = f'{SRC}/profiled/{m}/{ds}_sentences.parquet'
            if os.path.exists(s):
                d = os.path.join(stage, m, f'{ds}_sentences.parquet')
                os.makedirs(os.path.dirname(d), exist_ok=True)
                out.append((d, f'profiled/{m}/{ds}_sentences.parquet', ('strip', s)))
    for ds in DATASETS:
        p = f'{SRC}/profiled/prompts/{ds}_prompts.csv'
        if os.path.exists(p):
            out.append((p, f'profiled/prompts/{ds}_prompts.csv', os.path.getsize(p)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True, help='e.g. alemiaschi/style-of-thinking')
    ap.add_argument('--public', action='store_true',
                    help='create the dataset public (default: private)')
    ap.add_argument('--no-gate', action='store_true',
                    help='do not set automatic-approval gating')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    stage = tempfile.mkdtemp(prefix='sot-upload-')
    try:
        files = plan(stage)
        missing = [(m, ds) for m in MODELS for ds in DATASETS
                   if not os.path.exists(f'{SRC}/profiled/{m}/{ds}_full.csv')]
        if missing:
            print(f'WARNING: {len(missing)} missing trace-level profiles: {missing[:4]}')

        todo = [f for f in files if isinstance(f[2], tuple)]
        if todo:
            print(f'Stripping {len(todo)} sentence-level profiles '
                  f'(dropping {", ".join(DROP_COLUMNS)})...')
        for i, (dst, repo_path, spec) in enumerate(files):
            if isinstance(spec, tuple):
                size = 0 if a.dry_run else strip_parquet(spec[1], dst)
                files[i] = (dst, repo_path, size)

        tot = sum(s for _, _, s in files)
        print(f'{len(files)} files, {tot / 1024 ** 3:.2f} GB total')
        for _, p, s in sorted(files, key=lambda f: -f[2])[:5]:
            print(f'  {s / 1024 ** 2:9.1f} MB  {p}')

        if a.dry_run:
            print('\n--dry-run: nothing uploaded.')
            return

        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.repo, repo_type='dataset', private=not a.public,
                        exist_ok=True)
        print(f'Repository {a.repo} ready '
              f'({"public" if a.public else "private"}).')

        card = 'data/DATASET_CARD.md'
        if os.path.exists(card):
            api.upload_file(path_or_fileobj=card, path_in_repo='README.md',
                            repo_id=a.repo, repo_type='dataset')

        for local, repo_path, _ in files:
            api.upload_file(path_or_fileobj=local, path_in_repo=repo_path,
                            repo_id=a.repo, repo_type='dataset')
            print(f'  uploaded {repo_path}')

        if not a.no_gate:
            api.update_repo_settings(a.repo, repo_type='dataset', gated='auto')
            print('Gating set to automatic approval.')

        print(f'\nDone: https://huggingface.co/datasets/{a.repo}')
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == '__main__':
    main()
