"""
src/inference/adapters/asqa.py

Dataset adapter for ASQA (din0s/asqa) — Ambiguous Short-form Question Answering.

ASQA questions are ambiguous factual questions that have different correct
answers depending on interpretation. The model must generate a long, structured
answer that addresses all relevant interpretations.

Interface (generative variant — no evaluate())
----------------------------------------------
  load_problems(config)  -> list[dict]
  format_prompt(problem) -> str

Problem dict keys
-----------------
  id                int     index in the dev split
  question          str     the ambiguous factual question
  reference_texts   list    2 long reference answers (one per annotation)
"""

from datasets import load_dataset

DATASET_NAME = 'din0s/asqa'

SYSTEM_PROMPT = (
    "You are a knowledgeable and precise assistant. "
    "Some questions are ambiguous and may have multiple correct answers depending "
    "on interpretation. Think carefully about all possible interpretations before "
    "writing your answer. "
    "Put your final answer between <output> and </output> tags."
)


def load_problems(config: str = 'dev') -> list:
    """
    Load all examples from the ASQA dev split (948 instances).

    Returns list of dicts with keys:
      id, question, reference_texts
    """
    dataset = load_dataset(DATASET_NAME, split=config)
    problems = []
    for idx, item in enumerate(dataset):
        refs = [a['long_answer'].strip()
                for a in item['annotations']
                if a.get('long_answer', '').strip()]
        if not refs:
            continue
        problems.append({
            'id':              idx,
            'question':        item['ambiguous_question'].strip(),
            'reference_texts': refs,
        })
    return problems


def format_prompt(problem: dict) -> str:
    return (
        f"Question: {problem['question']}\n\n"
        "This question may have multiple correct answers depending on interpretation. "
        "Think carefully and write a complete answer that addresses all relevant "
        "interpretations.\n\n"
        "Put your answer between <output> and </output> tags."
    )
