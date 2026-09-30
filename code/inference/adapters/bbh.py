"""
src/inference/adapters/bbh.py

Dataset adapter for BIG-Bench Hard (BBH) — pooled across 4 selected subtasks.

Subtasks included in config='selected':
  causal_judgement             (~187 problems)  binary Yes/No
  date_understanding           (~369 problems)  6 choices A–F
  snarks                       (~178 problems)  binary A/B
  logical_deduction_three_objects (~250 problems) 3 choices A/B/C

HuggingFace dataset: lukaemon/bbh
  Each subtask is a separate config. All splits are named 'test'.
  Fields:
    input   — full formatted question text with choices as (A) ... (B) ...
    target  — correct answer, either "(A)" style or "(Yes)"/"(No)" for causal_judgment

Problems are globally identified as "{subtask}_{index}" to avoid ID collisions.
Each problem dict carries a 'subtask' field for downstream analysis.

Interface (same across all adapters)
--------------------------------------
  load_problems(config)        -> list[dict]
  format_prompt(problem)       -> str
  evaluate(predicted, problem) -> bool
"""

import re
from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. "
    "Think through the question step by step inside your <think> block. "
    "After thinking, you must output ONLY a single line in this exact format:\n"
    "Answer: X\n"
    "where X is the letter of the correct choice (A, B, C, ...). "
    "Do not write anything else after your thinking."
)

SELECTED_SUBTASKS = [
    'causal_judgement',
    'date_understanding',
    'snarks',
    'logical_deduction_three_objects',
]


def _parse_input(text: str) -> tuple:
    """
    Parse a BBH input field into (question_text, choices_dict).

    BBH choices are formatted as (A) text, (B) text, ... possibly preceded
    by an "Options:" header. Question text is everything before the first choice.
    """
    choice_matches = list(re.finditer(r'\(([A-F])\)\s*(.+)', text))
    if not choice_matches:
        return text.strip(), {}

    first_start = choice_matches[0].start()
    question = text[:first_start].strip()
    # Remove trailing "Options:" line
    question = re.sub(r'\s*Options:\s*$', '', question).strip()
    # Remove leading "Q: " prefix if present
    question = re.sub(r'^Q:\s*', '', question).strip()

    choices = {}
    for i, m in enumerate(choice_matches):
        letter = m.group(1)
        end = choice_matches[i + 1].start() if i + 1 < len(choice_matches) else len(text)
        choices[letter] = text[m.start(2):end].strip()

    return question, choices


def _parse_target(target: str, choices: dict) -> str | None:
    """
    Convert a BBH target string to an uppercase letter.

    Handles two formats:
      - Letter format: "(A)", "(B)", ...  → return the letter directly
      - Text format:   "(Yes)", "(No)"    → match against choice texts
    """
    t = target.strip()
    # Direct letter
    m = re.match(r'^\(([A-F])\)$', t)
    if m:
        return m.group(1)
    # Text in parens (e.g. causal_judgment uses "(Yes)" / "(No)")
    target_text = re.sub(r'^\(|\)$', '', t).strip()
    for letter, text in choices.items():
        if text.strip().lower() == target_text.lower():
            return letter
    return None


def _load_causal_judgement(dataset) -> list:
    """
    Special-case loader for causal_judgement.

    The dataset does not consistently include (A)/(B) labels in the input text,
    and targets are plain "Yes" / "No" strings (no parentheses). We hardcode the
    binary choices and map target text directly to letters.
    """
    CHOICES = {'A': 'Yes', 'B': 'No'}
    problems = []
    for idx, item in enumerate(dataset):
        question, _ = _parse_input(item['input'])
        target_text  = item['target'].strip()
        correct      = 'A' if target_text.lower() == 'yes' else \
                       'B' if target_text.lower() == 'no'  else None
        if correct is None:
            print(f'[WARN] Unexpected causal_judgement target "{item["target"]}[{idx}]" — skipping')
            continue
        problems.append({
            'id':             f'causal_judgement_{idx}',
            'question':       question,
            'choices':        CHOICES.copy(),
            'correct_answer': correct,
            'subtask':        'causal_judgement',
        })
    return problems


def load_problems(config: str) -> list:
    """
    Load BBH problems and normalise to standard problem dict.

    config must be 'selected' (loads the 4 curated subtasks).

    Returns list of dicts with keys:
      id, question, choices (dict A/B/C...), correct_answer (letter), subtask
    """
    if config != 'selected':
        raise ValueError(
            f"BBH adapter only supports config='selected' (got '{config}'). "
            "Loads the 4 curated subtasks: " + ', '.join(SELECTED_SUBTASKS)
        )

    problems = []
    for subtask in SELECTED_SUBTASKS:
        dataset = load_dataset('lukaemon/bbh', subtask, split='test')

        if subtask == 'causal_judgement':
            problems.extend(_load_causal_judgement(dataset))
            continue

        for idx, item in enumerate(dataset):
            question, choices = _parse_input(item['input'])
            correct = _parse_target(item['target'], choices)
            if correct is None:
                print(f'[WARN] Could not parse target "{item["target"]}" '
                      f'for {subtask}[{idx}] — skipping')
                continue
            problems.append({
                'id':             f'{subtask}_{idx}',
                'question':       question,
                'choices':        choices,
                'correct_answer': correct,
                'subtask':        subtask,
            })

    print(f'BBH (selected): loaded {len(problems)} problems across {len(SELECTED_SUBTASKS)} subtasks')
    for st in SELECTED_SUBTASKS:
        n = sum(1 for p in problems if p['subtask'] == st)
        print(f'  {st}: {n}')
    return problems


def format_prompt(problem: dict) -> str:
    n_choices   = list(problem['choices'].keys())
    letters_str = ', '.join(n_choices)
    choices_str = '\n'.join(f"{k}) {v}" for k, v in problem['choices'].items())
    return (
        f"Question: {problem['question']}\n\n"
        f"{choices_str}\n\n"
        f"After your thinking, reply with ONLY: Answer: X  "
        f"(where X is one of {letters_str})."
    )


def evaluate(predicted: str, problem: dict) -> bool:
    return predicted == problem['correct_answer']
