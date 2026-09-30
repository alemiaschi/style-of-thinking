"""
src/profiling/profile_traces.py

Run ProfilingUD on reasoning traces produced by generate_traces.py.

Reads:  data/traces/{model_slug}/<name>.jsonl
Writes: data/profiled/{model_slug}/<name>_<level>.csv

Granularity levels
------------------
  full      - one row per trace
  sentences - one row per sentence
  steps     - one row per paragraph-level reasoning step

Crash recovery
--------------
  Each run maintains two sidecar files alongside the output CSV:
    <output>.partial.jsonl  — rows written so far (append-only checkpoint)
    <output>.lock           — ID of the record currently being processed

  If the process crashes (including native core dumps from Stanza/ProfilingUD):
    - The .lock file identifies the record that caused the crash → it is skipped
      on the next run (added to done_ids before loading the checkpoint).
    - The .partial.jsonl checkpoint is loaded and already-completed records are
      skipped, so processing resumes from the next unfinished record.

  Completion: after all records are processed the checkpoint is converted to the
  final CSV and both sidecar files are removed.

  The checkpoint tracks per-trace completion via a sentinel line
  {"_completed": "<id>"} written after all rows for that trace. Rows written
  before a crash without the sentinel are discarded and the trace is retried.

Usage
-----
  # Full trace level (default)
  python profile_traces.py --input data/traces/qwen3-8b/gpqa_main_budget512.jsonl

  # Sentence level
  python profile_traces.py --input data/traces/qwen3-8b/gpqa_main_budget512.jsonl --level sentences

  # Multiple files (Stanza loaded once)
  python profile_traces.py --level full \\
      --inputs data/traces/qwen3-8b/gpqa_main_budget512.jsonl \\
               data/traces/qwen3-8b/gpqa_main_budget1024.jsonl
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run_profiling import profile_text, get_pipeline

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DROP_FIELDS = {
    'thinking_trace', 'final_answer_raw',
    'question', 'choices', 'narrative', 'subtask', 'dataset',
    'reference_texts', 'generated_output',
}


def _get_meta(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in _DROP_FIELDS}


def build_output_path(input_path: str, level: str) -> str:
    """
    Derive output path from input JSONL path and level.
    Sentences level uses .parquet (8-12x smaller than CSV).
    Mirrors data/traces/{model_slug}/ → data/profiled/{model_slug}/.
    """
    profiled_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'profiled')
    )
    abs_input   = os.path.abspath(input_path)
    traces_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'traces')
    )
    if abs_input.startswith(traces_root + os.sep):
        rel       = os.path.relpath(abs_input, traces_root)
        parts     = rel.split(os.sep)          # e.g. ['qwen3-8b', 'intervention', 'gpqa_main.jsonl']
        subpath   = parts[:-1]                 # everything except the filename
        profiled_dir = os.path.join(profiled_root, *subpath)
    else:
        profiled_dir = profiled_root

    os.makedirs(profiled_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(input_path))[0]
    ext = '.parquet' if level == 'sentences' else '.csv'
    return os.path.join(profiled_dir, f'{basename}_{level}{ext}')


def load_traces(input_path: str) -> list:
    records = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line))
    return records


def fill_missing(row: dict, all_feature_keys: set) -> dict:
    for key in all_feature_keys:
        if key not in row:
            row[key] = 0.0
    return row


# ---------------------------------------------------------------------------
# Per-record profiling (level-aware)
# ---------------------------------------------------------------------------

def _profile_one_record(rec: dict, level: str) -> list:
    """
    Profile a single record at the given granularity.

    Returns a list of row dicts:
      'full'      → exactly one dict
      'sentences' → one dict per sentence
      'steps'     → one dict per paragraph step

    Returns [] if the trace is empty or profiling yields nothing.
    May raise exceptions — the caller handles them.
    """
    trace = rec.get('thinking_trace', '').strip()
    if not trace:
        return []
    meta = _get_meta(rec)

    if level == 'full':
        features = profile_text(trace, level='full')
        if features is None:
            return []
        return [{**meta, **features}]

    elif level == 'sentences':
        sent_features = profile_text(trace, level='sentences')
        if sent_features is None:
            return []
        rows = []
        for sent_idx, sent in enumerate(sent_features):
            sent.pop('_sent_id', None)
            rows.append({**meta, 'sent_index': sent_idx, **sent})
        return rows

    elif level == 'steps':
        step_features = profile_text(trace, level='steps')
        if step_features is None:
            return []
        n_steps = len(step_features)
        rows = []
        for step in step_features:
            step_index = int(step.pop('_step_index', 0))
            rows.append({**meta, 'step_index': step_index, 'n_steps': n_steps, **step})
        return rows

    return []


# ---------------------------------------------------------------------------
# Main per-file function with checkpoint / crash-recovery
# ---------------------------------------------------------------------------

def profile_one(input_path: str, level: str, output_path: str,
                start: int = 0, limit: int = 0) -> None:
    """
    Profile a single JSONL file with full crash recovery.

    Sidecar files (auto-cleaned on success):
      <output_path>.partial.jsonl  — incremental row checkpoint
      <output_path>.lock           — currently-processing record ID
    """
    # ----------------------------------------------------------------
    # Skip if already fully profiled
    # (check both .parquet and .csv for backward compat)
    # ----------------------------------------------------------------
    alt_path = (output_path[:-8] + '.csv' if output_path.endswith('.parquet')
                else output_path[:-4] + '.parquet')
    for check in (output_path, alt_path):
        if os.path.isfile(check) and os.path.getsize(check) > 0:
            print(f'  [SKIP] Already profiled: {check}')
            return

    print(f'\nLoading traces from {input_path}')
    records = load_traces(input_path)
    print(f'  {len(records)} records loaded.')

    if start:
        records = records[start:]
    if limit:
        records = records[:limit]
    if start or limit:
        print(f'  Using {len(records)} records (start={start}, limit={limit})')

    non_empty = [r for r in records if r.get('thinking_trace', '').strip()]
    if not non_empty:
        print(f'  [SKIP] All {len(records)} records have empty thinking_trace '
              f'(budget=0 baseline). No profiled CSV produced.')
        return
    if len(non_empty) < len(records):
        print(f'  [INFO] {len(records) - len(non_empty)} records with empty '
              f'thinking_trace skipped (budget=0 rows in a mixed file?).')
        records = non_empty

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    checkpoint_path = output_path + '.partial.jsonl'
    lock_path       = output_path + '.lock'

    # ----------------------------------------------------------------
    # Crash recovery: if a .lock file exists the previous run crashed
    # while processing that record — skip it this time.
    # ----------------------------------------------------------------
    skip_ids = set()
    if os.path.exists(lock_path):
        with open(lock_path) as lf:
            crashed_id = lf.read().strip()
        if crashed_id:
            skip_ids.add(crashed_id)
            print(f'  [CRASH RECOVERY] Skipping record {crashed_id!r} '
                  f'(caused crash in previous run)')
        os.unlink(lock_path)

    # ----------------------------------------------------------------
    # Load checkpoint: only count traces marked _completed
    # (partial rows without a completion sentinel are discarded)
    # ----------------------------------------------------------------
    done_ids        = set(skip_ids)
    checkpoint_rows = []   # rows from previously completed traces

    if os.path.exists(checkpoint_path):
        pending_rows: dict = {}   # id -> [rows] not yet confirmed complete
        with open(checkpoint_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if '_completed' in obj:
                    trace_id = str(obj['_completed'])
                    done_ids.add(trace_id)
                    checkpoint_rows.extend(pending_rows.pop(trace_id, []))
                elif 'id' in obj:
                    tid = str(obj['id'])
                    pending_rows.setdefault(tid, []).append(obj)
        n_done = len(done_ids) - len(skip_ids)
        if n_done:
            print(f'  [RESUME] {n_done} records already complete in checkpoint, '
                  f'{len(pending_rows)} partial (will retry).')

    pending = [r for r in records if str(r['id']) not in done_ids]
    if not pending:
        print('  All records already complete. Converting checkpoint to CSV.')
    else:
        print(f'  Profiling {len(pending)} records at level="{level}" → {output_path}')

    # ----------------------------------------------------------------
    # Process pending records with crash-safe checkpointing
    # ----------------------------------------------------------------
    all_feature_keys: set = set()
    for row in checkpoint_rows:
        all_feature_keys.update(k for k in row.keys() if not k.startswith('_'))

    new_rows = []
    n_errors = 0

    with open(checkpoint_path, 'a', encoding='utf-8') as ckpt_f:
        for i, rec in enumerate(pending):
            print(f'  [{i+1}/{len(pending)}] id={rec["id"]}')

            # Write lock file BEFORE processing so a crash is detectable
            with open(lock_path, 'w') as lf:
                lf.write(str(rec['id']))

            try:
                rows = _profile_one_record(rec, level)
            except Exception as e:
                print(f'  [ERROR] record {rec["id"]}: {type(e).__name__}: {e} — skipping')
                n_errors += 1
                # Leave lock file in place → record will be in skip_ids next run
                continue

            # Success: remove lock file
            if os.path.exists(lock_path):
                os.unlink(lock_path)

            if not rows:
                # Empty trace or profiling returned nothing — write sentinel only
                ckpt_f.write(json.dumps({'_completed': str(rec['id'])}) + '\n')
                ckpt_f.flush()
                continue

            # Write all rows then the completion sentinel atomically
            for row in rows:
                all_feature_keys.update(k for k in row.keys() if not k.startswith('_'))
                ckpt_f.write(json.dumps(row, ensure_ascii=False) + '\n')
            ckpt_f.write(json.dumps({'_completed': str(rec['id'])}) + '\n')
            ckpt_f.flush()
            new_rows.extend(rows)

    # ----------------------------------------------------------------
    # Convert checkpoint to final CSV
    # ----------------------------------------------------------------
    all_rows = checkpoint_rows + new_rows
    if not all_rows:
        print('  [WARN] No rows produced — CSV not written.')
        return

    all_rows = [fill_missing(row, all_feature_keys) for row in all_rows]
    df = pd.DataFrame(all_rows)
    if output_path.endswith('.parquet'):
        df.to_parquet(output_path, index=False, compression='snappy')
    else:
        df.to_csv(output_path, index=False)
    print(f'  Saved {len(df)} rows × {len(df.columns)} columns → {output_path}')

    if n_errors:
        print(f'  [WARN] {n_errors} record(s) skipped due to errors.')

    # Clean up checkpoint sidecar
    if os.path.exists(checkpoint_path):
        os.unlink(checkpoint_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    if args.inputs:
        input_files = args.inputs
    else:
        input_files = [args.input]

    # Determine which files actually need profiling (skip if CSV already exists)
    to_profile = []
    for input_path in input_files:
        if args.output and len(input_files) == 1:
            out = args.output
        else:
            out = build_output_path(input_path, args.level)

        alt_out = (out[:-8] + '.csv' if out.endswith('.parquet')
                   else out[:-4] + '.parquet')
        already_done = any(
            os.path.isfile(p) and os.path.getsize(p) > 0
            for p in (out, alt_out)
        )
        if already_done:
            print(f'[SKIP] {os.path.basename(input_path)} → {os.path.basename(out)} already exists')
        else:
            to_profile.append((input_path, out))

    if not to_profile:
        print(f'\nAll {len(input_files)} file(s) already profiled — nothing to do.')
        return

    # Load Stanza once, only if there is work to do
    print(f'\nLoading Stanza pipeline ({len(to_profile)} file(s) to profile)...')
    get_pipeline()
    print('  Ready.\n')

    for i, (input_path, output_path) in enumerate(to_profile):
        if len(to_profile) > 1:
            print(f'[{i+1}/{len(to_profile)}] {input_path}')

        profile_one(
            input_path=input_path,
            level=args.level,
            output_path=output_path,
            start=args.start,
            limit=args.limit,
        )

    print(f'\nDone. {len(to_profile)} file(s) processed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run ProfilingUD on reasoning traces.'
    )
    parser.add_argument('--input',  default=None,
                        help='path to a single .jsonl trace file')
    parser.add_argument('--inputs', nargs='+', default=None,
                        help='list of .jsonl trace files (Stanza loaded once)')
    parser.add_argument('--level', choices=['full', 'steps', 'sentences'], default='full',
                        help='profiling granularity (default: full)')
    parser.add_argument('--output', default=None,
                        help='output CSV path — only used with single --input')
    parser.add_argument('--start', type=int, default=0,  help='skip first N records')
    parser.add_argument('--limit', type=int, default=0,  help='process at most N records')

    parsed = parser.parse_args()
    if not parsed.input and not parsed.inputs:
        parser.error('provide --input (single file) or --inputs (multiple files)')
    main(parsed)
