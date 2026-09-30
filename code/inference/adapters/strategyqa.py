"""
src/inference/adapters/strategyqa.py

Dataset adapter for StrategyQA (wics/strategy-qa).

StrategyQA is a binary yes/no commonsense multi-hop QA benchmark.
Questions require implicit multi-step reasoning (e.g. "Did Aristotle use
a laptop?"). The answer is always Yes or No; no answer choices are provided
in the original dataset, so we add them as A) Yes / B) No.

HuggingFace dataset: ChilleD/StrategyQA
Available splits: train (~2061 problems with answers), test (no answers)

Dataset fields:
  qid          — question id (string)
  question     — the question text
  answer       — boolean: True = Yes, False = No
  facts        — list of supporting facts (not used)
  decomposition— list of sub-questions (not used)

Interface (same across all adapters)
--------------------------------------
  load_problems(config)        -> list[dict]
  format_prompt(problem)       -> str
  evaluate(predicted, problem) -> bool
"""

from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. "
    "Think through the question step by step inside your <think> block, "
    "breaking it down into sub-questions if needed. "
    "After thinking, you must output ONLY a single line in this exact format:\n"
    "Answer: X\n"
    "where X is A (for Yes) or B (for No). Do not write anything else after your thinking."
)

CHOICES = {'A': 'Yes', 'B': 'No'}


def load_problems(config: str) -> list:
    """
    Load a StrategyQA split and normalise to standard problem dict.

    Config should be a HuggingFace split name: 'train' (default) or 'validation'.
    The test split has no answers and is not supported.

    Returns list of dicts with keys:
      id, question, choices (dict A/B), correct_answer (letter)
    """
    dataset = load_dataset('ChilleD/StrategyQA', split=config)
    problems = []
    for idx, item in enumerate(dataset):
        correct = 'A' if item['answer'] else 'B'
        problems.append({
            'id':             idx,
            'question':       item['question'],
            'choices':        CHOICES.copy(),
            'correct_answer': correct,
        })
    return problems


def format_prompt(problem: dict) -> str:
    return (
        f"Question: {problem['question']}\n\n"
        "A) Yes\n"
        "B) No\n\n"
        "After your thinking, reply with ONLY: Answer: X  (where X is A or B)."
    )


def evaluate(predicted: str, problem: dict) -> bool:
    return predicted == problem['correct_answer']
