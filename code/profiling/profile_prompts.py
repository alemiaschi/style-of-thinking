"""
src/profiling/profile_prompts.py

Run ProfilingUD on input prompts (question + choices) from a trace JSONL file.
This is the Part B control: we profile the *inputs* to check whether linguistic
features of the prompts alone can predict model correctness (i.e., whether the
ProfilingUD signal from reasoning traces is confounded by question difficulty
or domain rather than reflecting reasoning quality).

Reads:  data/traces/<name>.jsonl
Writes: data/profiled/prompts/<name>_prompts.csv

Each row corresponds to one question. The text profiled is:
    [{narrative}]          ← included only when present (MuSR)

    {question}

    A) {choice_A}
    B) {choice_B}
    ...

Usage
-----
  # GPQA
  python src/profiling/profile_prompts.py \
      --input data/traces/gpqa_diamond_qwen3-8b.jsonl

  # MuSR
  python src/profiling/profile_prompts.py \
      --input data/traces/musr_murder_mysteries_qwen3-8b.jsonl
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run_profiling import profile_text, get_pipeline

METADATA_FIELDS = ['id', 'is_correct', 'correct_answer', 'predicted_answer']


def build_prompt_text(record: dict) -> str:
    """Concatenate narrative (if present), question, and choices into a single text for profiling."""
    narrative    = record.get('narrative', '').strip()
    question     = record.get('question', '').strip()
    choices      = record.get('choices', {})
    choice_lines = '\n'.join(f'{k}) {v.strip()}' for k, v in sorted(choices.items()))
    parts = []
    if narrative:
        parts.append(narrative)
    parts.append(f'{question}\n\n{choice_lines}')
    return '\n\n'.join(parts)


def build_output_path(input_path: str) -> str:
    prompts_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'profiled', 'prompts')
    )
    os.makedirs(prompts_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.join(prompts_dir, f'{basename}_prompts.csv')


def main(args):
    print(f'Loading traces from {args.input}')
    with open(args.input, 'r', encoding='utf-8') as f:
        records = [json.loads(line) for line in f]
    print(f'  {len(records)} records loaded.')

    print('Loading Stanza pipeline...')
    get_pipeline()
    print('  Ready.')

    output_path = args.output if args.output else build_output_path(args.input)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    print(f'Profiling prompts → {output_path}\n')

    rows = []
    all_feature_keys = set()

    for i, rec in enumerate(records):
        meta = {f: rec[f] for f in METADATA_FIELDS}
        text = build_prompt_text(rec)

        if not text.strip():
            print(f'  [WARN] record {rec["id"]}: empty prompt — skipping')
            continue

        print(f'  [{i+1}/{len(records)}] id={rec["id"]}')

        features = profile_text(text, level='full')
        if features is None:
            print(f'  [WARN] record {rec["id"]}: profiling crashed — skipping')
            continue

        all_feature_keys.update(features.keys())
        rows.append({**meta, **features})

    # Align all rows to the same feature set
    for row in rows:
        for key in all_feature_keys:
            if key not in row:
                row[key] = 0.0

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f'\nSaved {len(df)} rows × {len(df.columns)} columns to {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run ProfilingUD on input prompts (question + choices).'
    )
    parser.add_argument('--input', required=True,
                        help='path to a .jsonl trace file')
    parser.add_argument('--output', default=None,
                        help='output CSV path (default: auto-derived from input)')
    main(parser.parse_args())
