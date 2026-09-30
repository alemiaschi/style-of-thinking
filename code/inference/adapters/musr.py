"""
src/inference/datasets/musr.py

Dataset adapter for MuSR (TAUR-Lab/MuSR).

Supported configs (HuggingFace split names):
  murder_mysteries   — 250 items, 2 choices (binary: who did it?)
  object_placements  — 256 items, 3 choices (where is the object?)
  team_allocation    — 250 items, 3 choices (which team assignment is correct?)

Dataset fields:
  narrative      — long story text (can be 1000+ words)
  question       — the question to answer
  choices        — string representation of a Python list (use ast.literal_eval)
  answer_index   — 0-based index of the correct choice
  answer_choice  — text of the correct choice

Interface (same across all adapters)
--------------------------------------
  load_problems(config)        -> list[dict]
  format_prompt(problem)       -> str
  evaluate(predicted, problem) -> bool
"""

import ast
from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. "
    "Read the narrative closely and think through the problem step by step inside your <think> block. "
    "After thinking, you must output ONLY a single line in this exact format:\n"
    "Answer: X\n"
    "where X is the letter of the correct choice (A, B, C, ...). "
    "Do not write anything else after your thinking."
)

LETTERS = ['A', 'B', 'C', 'D', 'E', 'F']


def load_problems(config: str) -> list:
    """
    Load a MuSR split and normalise to standard problem dict.

    Returns list of dicts with keys:
      id, narrative, question, choices (dict A/B/C...), correct_answer (letter)
    """
    dataset = load_dataset('TAUR-Lab/MuSR', split=config)
    problems = []
    for idx, item in enumerate(dataset):
        # choices is stored as a string representation of a Python list
        raw_choices = ast.literal_eval(item['choices'])
        choices = {LETTERS[i]: text for i, text in enumerate(raw_choices)}
        correct = LETTERS[item['answer_index']]
        problems.append({
            'id':             idx,
            'narrative':      item['narrative'],
            'question':       item['question'],
            'choices':        choices,
            'correct_answer': correct,
            'musr_split':     config,
        })
    return problems


def format_prompt(problem: dict) -> str:
    choices_str = '\n'.join(f"{k}) {v}" for k, v in problem['choices'].items())
    n_choices   = ', '.join(LETTERS[:len(problem['choices'])])
    return (
        f"{problem['narrative']}\n\n"
        f"Question: {problem['question']}\n\n"
        f"{choices_str}\n\n"
        f"After your thinking, reply with ONLY: Answer: X  (where X is one of {n_choices})."
    )


def evaluate(predicted: str, problem: dict) -> bool:
    return predicted == problem['correct_answer']
