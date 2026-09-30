"""
src/inference/datasets/gpqa.py

Dataset adapter for GPQA (Idavidrein/gpqa).

Supported configs: diamond (198), main (448), extended (546)

Interface (same across all adapters)
--------------------------------------
  load_problems(config)        -> list[dict]
  format_prompt(problem)       -> str
  evaluate(predicted, problem) -> bool
"""

import random
from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a precise scientific reasoning assistant. "
    "You will think through problems carefully inside your <think> block. "
    "After thinking, you must output ONLY a single line in this exact format:\n"
    "Answer: X\n"
    "where X is one of A, B, C, or D. Do not write anything else after your thinking."
)


def load_problems(config: str) -> list:
    """
    Load GPQA subset and normalise to standard problem dict.

    Returns list of dicts with keys:
      id, question, choices (dict A-D), correct_answer (letter)
    """
    dataset = load_dataset('Idavidrein/gpqa', f'gpqa_{config}', split='train')
    problems = []
    for idx, item in enumerate(dataset):
        rng = random.Random(idx)
        choices_text = [
            item['Correct Answer'],
            item['Incorrect Answer 1'],
            item['Incorrect Answer 2'],
            item['Incorrect Answer 3'],
        ]
        rng.shuffle(choices_text)
        letters  = ['A', 'B', 'C', 'D']
        choices  = {letter: text for letter, text in zip(letters, choices_text)}
        correct  = letters[choices_text.index(item['Correct Answer'])]
        problems.append({
            'id':             idx,
            'question':       item['Question'],
            'choices':        choices,
            'correct_answer': correct,
        })
    return problems


def format_prompt(problem: dict) -> str:
    choices_str = '\n'.join(f"{k}) {v}" for k, v in problem['choices'].items())
    return (
        f"Question: {problem['question']}\n\n"
        f"{choices_str}\n\n"
        "After your thinking, reply with ONLY: Answer: X  (where X is A, B, C, or D)."
    )


def evaluate(predicted: str, problem: dict) -> bool:
    return predicted == problem['correct_answer']
