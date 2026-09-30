"""
src/inference/generate_traces.py

Generate reasoning traces for any supported model and dataset.

Key features
------------
- Multi-model support via --model (model-specific sampling params auto-applied)
- Thinking budget control via --thinking-budget:
    0      → disable thinking entirely (enable_thinking=False)
    N > 0  → prompt-based soft constraint ("use ~N words of reasoning")
    (none) → unconstrained, full thinking (default)
- Task performance summary saved alongside traces
- Answer entropy stored per trace (MC tasks): measures model confidence
  over the answer options at generation time via token logprobs

Supported dataset types and configs
-------------------------------------
  --dataset-type gpqa  --config diamond     (198 problems)
  --dataset-type gpqa  --config main        (448 problems)
  --dataset-type gpqa  --config extended    (546 problems)
  --dataset-type musr  --config murder_mysteries   (250 problems)
  --dataset-type musr  --config object_placements  (256 problems)
  --dataset-type musr  --config team_allocation    (250 problems)
  --dataset-type strategyqa  --config train        (~2061 problems)
  --dataset-type strategyqa  --config validation   (~490 problems)
  --dataset-type bbh         --config selected     (~984 problems)

Output
------
  data/traces/{model_slug}/{dataset_type}_{config}[_budget{N}].jsonl
  data/traces/{model_slug}/{dataset_type}_{config}[_budget{N}].summary.json

Usage
-----
  # Default: Qwen3-8B, full thinking, GPQA-diamond
  python generate_traces.py --dataset-type gpqa --config diamond

  # Different model
  python generate_traces.py --model Qwen/Qwen3.5-9B --dataset-type gpqa --config diamond

  # With thinking budget (prompt-based soft constraint)
  python generate_traces.py --dataset-type gpqa --config diamond --thinking-budget 1000

  # No thinking (baseline)
  python generate_traces.py --dataset-type gpqa --config diamond --thinking-budget 0

  # Quick test
  python generate_traces.py --dataset-type gpqa --config diamond --limit 5
"""

import argparse
import importlib
import json
import math
import os
import re

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT       = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
TRACES_DIR = os.path.join(ROOT, 'data', 'traces')

# ---------------------------------------------------------------------------
# Per-model sampling parameters
# Keys match the model slug (last part of HF model ID, lowercased).
# These are the recommended params from each model's HF model card.
# 'logprobs' is always added at runtime for answer entropy extraction.
# ---------------------------------------------------------------------------

MODEL_CONFIGS = {
    'qwen3-8b': {
        'temperature': 0.6,
        'top_p':       0.95,
        'top_k':       20,
        'min_p':       0.0,
    },
    'qwen3-4b': {
        'temperature': 0.6,
        'top_p':       0.95,
        'top_k':       20,
        'min_p':       0.0,
    },
    'qwen3-1.7b': {
        'temperature': 0.6,
        'top_p':       0.95,
        'top_k':       20,
        'min_p':       0.0,
    },
    'qwen3.5-9b': {
        'temperature': 1.0,
        'top_p':       0.95,
        'top_k':       20,
        'presence_penalty': 1.5,
    },
}

DEFAULT_MODEL = 'Qwen/Qwen3-8B'
MAX_TOKENS    = 12288   # max generation tokens (thinking + answer)
N_LOGPROBS    = 20      # top-N logprobs to collect for entropy computation

# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def parse_model_output(text: str) -> tuple:
    """Split Qwen-style output into (thinking_trace, final_answer)."""
    if '</think>' in text:
        explicit = re.findall(r'<think>(.*?)</think>', text, re.DOTALL)
        if explicit:
            thinking = '\n\n'.join(p.strip() for p in explicit)
        else:
            thinking = text.rsplit('</think>', 1)[0].strip()
        final = text.rsplit('</think>', 1)[1].strip()
    else:
        thinking = re.sub(r'^<think>\s*', '', text, flags=re.DOTALL).strip()
        final = ''
    return thinking, final


def extract_predicted_answer(final_answer: str):
    """Extract predicted letter (A–F) from model's final answer text."""
    if not final_answer:
        return None
    explicit_patterns = [
        r'\\boxed\{([A-F])\}',
        r'(?:the\s+)?(?:correct\s+)?answer\s+is\s*[:\s]\s*\(?([A-F])\)?',
        r'(?:answer|option|choice)\s*[:\s]\s*\*?\*?([A-F])\*?\*?',
        r'\*\*([A-F])\*\*',
        r'\(([A-F])\)',
    ]
    for pattern in explicit_patterns:
        matches = re.findall(pattern, final_answer, re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    last_lines = '\n'.join(final_answer.strip().split('\n')[-3:])
    match = re.search(r'\b([A-F])\b', last_lines, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


# ---------------------------------------------------------------------------
# Answer entropy from logprobs
# ---------------------------------------------------------------------------

def compute_answer_entropy(output) -> dict:
    """
    Compute entropy over answer-letter tokens (A/B/C/D/E/F) from the
    logprobs of the last generated token that corresponds to an answer letter.

    vLLM returns logprobs as a list of dicts, one per generated token.
    We scan from the end to find the last token whose top-1 decoded text
    is a single letter A-F, then compute entropy from the letter-token
    probabilities in the top-N logprobs at that position.

    Returns dict with keys:
      answer_entropy    : Shannon entropy (nats) over A-F probs at that token
      answer_logprob    : log-prob of the chosen answer letter
      answer_entropy_ok : bool — False if no suitable token found
    """
    logprobs_list = output.outputs[0].logprobs   # list of {token_id: Logprob}
    if not logprobs_list:
        return {'answer_entropy': None, 'answer_logprob': None, 'answer_entropy_ok': False}

    letter_pattern = re.compile(r'^[A-F]$', re.IGNORECASE)

    # Scan from the end to find the last answer-letter token
    for token_logprobs in reversed(logprobs_list):
        top_token = max(token_logprobs.values(), key=lambda lp: lp.logprob)
        if not letter_pattern.match(top_token.decoded_token.strip()):
            continue

        # Collect log-probs for all letter tokens in the top-N
        letter_logprobs = {}
        for lp in token_logprobs.values():
            tok = lp.decoded_token.strip().upper()
            if letter_pattern.match(tok):
                if tok not in letter_logprobs or lp.logprob > letter_logprobs[tok]:
                    letter_logprobs[tok] = lp.logprob

        if not letter_logprobs:
            continue

        # Convert log-probs to probabilities (renormalize over letters only)
        log_probs = list(letter_logprobs.values())
        max_lp    = max(log_probs)
        probs     = [math.exp(lp - max_lp) for lp in log_probs]
        total     = sum(probs)
        probs     = [p / total for p in probs]

        entropy = -sum(p * math.log(p + 1e-12) for p in probs)

        chosen_letter  = top_token.decoded_token.strip().upper()
        chosen_logprob = letter_logprobs.get(chosen_letter)

        return {
            'answer_entropy':    entropy,
            'answer_logprob':    chosen_logprob,
            'answer_entropy_ok': True,
        }

    return {'answer_entropy': None, 'answer_logprob': None, 'answer_entropy_ok': False}


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

BUDGET_INSTRUCTION = (
    "Use around {n_words} words of reasoning inside your <think> tags. "
    "Be concise but complete."
)


def build_prompt(problem: dict, adapter, tokenizer,
                 thinking_budget) -> str:
    """
    Build the full prompt string for one problem.

    thinking_budget=None  → full unconstrained thinking
    thinking_budget=0     → no thinking (enable_thinking=False)
    thinking_budget=N>0   → soft word-count constraint in system prompt
    """
    system_prompt = adapter.SYSTEM_PROMPT

    if thinking_budget is not None and thinking_budget > 0:
        system_prompt = system_prompt + '\n' + BUDGET_INSTRUCTION.format(
            n_words=thinking_budget
        )

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user',   'content': adapter.format_prompt(problem)},
    ]

    enable_thinking = (thinking_budget is None) or (thinking_budget > 0)

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    model_name = args.model
    model_slug = model_name.split('/')[-1].lower()

    # Resolve sampling params: model defaults overridden by any CLI args
    cfg = MODEL_CONFIGS.get(model_slug, {})
    if args.temperature is not None:
        cfg['temperature'] = args.temperature

    temperature      = cfg.get('temperature', 0.0)
    top_p            = cfg.get('top_p',       1.0)
    top_k            = cfg.get('top_k',       -1)
    presence_penalty = cfg.get('presence_penalty', 0.0)

    thinking_budget = args.thinking_budget   # None | 0 | int

    # Output path: data/traces/{model_slug}/{dataset}_{config}[_budget{N}].jsonl
    budget_tag  = '' if thinking_budget is None else f'_budget{thinking_budget}'
    out_subdir  = os.path.join(TRACES_DIR, model_slug)
    os.makedirs(out_subdir, exist_ok=True)
    output_file = os.path.join(
        out_subdir,
        f'{args.dataset_type}_{args.config}{budget_tag}.jsonl'
    )
    summary_file = output_file.replace('.jsonl', '.summary.json')

    # Load adapter
    adapter  = importlib.import_module(f'adapters.{args.dataset_type}')
    problems = adapter.load_problems(args.config)
    if args.limit:
        problems = problems[:args.limit]
    print(f'Loaded {len(problems)} problems  ({args.dataset_type}/{args.config})')

    # Resume: skip already-done IDs
    done_ids = set()
    if os.path.exists(output_file):
        with open(output_file, encoding='utf-8') as f:
            for line in f:
                done_ids.add(json.loads(line)['id'])
        print(f'Resuming — {len(done_ids)} traces already done')

    pending = [p for p in problems if p['id'] not in done_ids]
    if not pending:
        print('All traces already generated.')
    else:
        print(f'Loading tokenizer: {model_name}')
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        print(f'Loading vLLM model: {model_name} (bfloat16)')
        llm = LLM(
            model=model_name,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.90,
            dtype='bfloat16',
            max_model_len=32000,
        )

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k if top_k > 0 else -1,
            presence_penalty=presence_penalty,
            max_tokens=MAX_TOKENS,
            logprobs=N_LOGPROBS,
        )

        print(f'Sampling params: {sampling_params}')
        print(f'Thinking budget: {thinking_budget}')
        print('Formatting prompts...')
        prompts = [
            build_prompt(p, adapter, tokenizer, thinking_budget)
            for p in pending
        ]

        print(f'Running inference on {len(prompts)} problems...')
        outputs = llm.generate(prompts, sampling_params)

        RECORD_FIELDS = ['id', 'question', 'choices', 'correct_answer']

        with open(output_file, 'a', encoding='utf-8') as out_f:
            for problem, output in zip(pending, outputs):
                generated                    = output.outputs[0].text
                thinking_trace, final_answer = parse_model_output(generated)
                predicted                    = extract_predicted_answer(final_answer)
                is_correct                   = adapter.evaluate(predicted, problem) if predicted else False
                entropy_info                 = compute_answer_entropy(output)

                record = {f: problem[f] for f in RECORD_FIELDS if f in problem}
                extras = {k: v for k, v in problem.items()
                          if k not in RECORD_FIELDS and k != 'id'}
                record.update({
                    'thinking_trace':   thinking_trace,
                    'final_answer_raw': final_answer,
                    'predicted_answer': predicted,
                    'is_correct':       is_correct,
                    'thinking_budget':  thinking_budget,
                    'model':            model_name,
                    **entropy_info,
                    **extras,
                })
                out_f.write(json.dumps(record, ensure_ascii=False) + '\n')

    # Compute summary over full output file
    records      = [json.loads(l) for l in open(output_file, encoding='utf-8')]
    n_total      = len(records)
    n_correct    = sum(r['is_correct'] for r in records)
    n_parsed     = sum(r['predicted_answer'] is not None for r in records)
    accuracy     = n_correct / n_total if n_total else 0.0

    entropies    = [r['answer_entropy'] for r in records
                    if r.get('answer_entropy') is not None]
    mean_entropy = sum(entropies) / len(entropies) if entropies else None

    think_lens   = [len(r.get('thinking_trace', '').split())
                    for r in records if r.get('thinking_trace')]
    mean_think_words = sum(think_lens) / len(think_lens) if think_lens else None

    summary = {
        'model':            model_name,
        'dataset_type':     args.dataset_type,
        'config':           args.config,
        'thinking_budget':  thinking_budget,
        'sampling': {
            'temperature':      temperature,
            'top_p':            top_p,
            'top_k':            top_k,
            'presence_penalty': presence_penalty,
        },
        'n_total':             n_total,
        'n_parsed':            n_parsed,
        'n_correct':           n_correct,
        'accuracy':            round(accuracy, 4),
        'mean_answer_entropy': round(mean_entropy, 4) if mean_entropy else None,
        'mean_think_words':    round(mean_think_words, 1) if mean_think_words else None,
    }

    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print()
    print(f'Done. {n_total} traces → {output_file}')
    print(f'  Model:           {model_name}')
    print(f'  Thinking budget: {thinking_budget}')
    print(f'  Answer parsed:   {n_parsed}/{n_total}')
    print(f'  Correct:         {n_correct}/{n_total} ({100*accuracy:.1f}%)')
    if mean_entropy is not None:
        print(f'  Mean answer entropy: {mean_entropy:.3f} nats')
    if mean_think_words is not None:
        print(f'  Mean think words:    {mean_think_words:.0f}')
    print(f'  Summary → {summary_file}')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    parser = argparse.ArgumentParser(
        description='Generate reasoning traces for any supported model and dataset.'
    )
    parser.add_argument(
        '--model', default=DEFAULT_MODEL,
        help=f'HuggingFace model ID (default: {DEFAULT_MODEL})'
    )
    parser.add_argument(
        '--dataset-type', required=True,
        choices=['gpqa', 'musr', 'strategyqa', 'bbh', 'eli5', 'asqa', 'dolly'],
        help='Dataset family'
    )
    parser.add_argument(
        '--config', required=True,
        help='Dataset config/split (e.g. diamond, main, murder_mysteries, selected, ...)'
    )
    parser.add_argument(
        '--thinking-budget', type=int, default=None,
        dest='thinking_budget',
        help=(
            'Thinking budget in words (soft constraint via prompt). '
            '0 = no thinking. Omit = unconstrained (default).'
        )
    )
    parser.add_argument(
        '--temperature', type=float, default=None,
        help='Override sampling temperature (default: model-specific from MODEL_CONFIGS)'
    )
    parser.add_argument(
        '--limit', type=int, default=None,
        help='Limit to first N problems (for testing)'
    )
    main(parser.parse_args())
