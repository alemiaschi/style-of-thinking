"""
src/inference/adapters/eli5.py

Dataset adapter for ELI5 (Pavithree/eli5) — Long-Form Question Answering.

Interface (same across all adapters, generative variant)
---------------------------------------------------------
  load_problems(config)  -> list[dict]
  format_prompt(problem) -> str

No evaluate() — evaluation is done separately in src/evaluation/eval_lfqa.py
using ROUGE-L (max over all reference answers).

Problem dict keys
-----------------
  id                int     index in the test split
  question          str     the r/explainlikeimfive question (title field)
  reference_texts   list    all community answer strings for ROUGE-L evaluation
"""

from datasets import load_dataset

DATASET_NAME = 'Pavithree/eli5'
N_INSTANCES  = 1000

SYSTEM_PROMPT = (
    "You are a clear and thoughtful explainer. "
    "Your goal is to answer questions in a way that anyone can understand. "
    "Think carefully about the question before writing your answer. "
    "Put your final answer between <output> and </output> tags."
)


def load_problems(config: str = 'test') -> list:
    """
    Load the first N_INSTANCES examples from the ELI5 test split.

    Returns list of dicts with keys:
      id, question, reference_texts
    """
    dataset = load_dataset(DATASET_NAME, split='test')
    problems = []
    for idx, item in enumerate(dataset):
        if idx >= N_INSTANCES:
            break
        # answers['text'] is a list of community answer strings
        refs = item['answers']['text']
        # Filter out empty strings
        refs = [r.strip() for r in refs if r.strip()]
        if not refs:
            continue
        problems.append({
            'id':              idx,
            'question':        item['title'].strip(),
            'reference_texts': refs,
        })
    return problems


def format_prompt(problem: dict) -> str:
    return (
        f"Question: {problem['question']}\n\n"
        "Think carefully about this question, then write a clear explanation "
        "that anyone could understand.\n\n"
        "Put your explanation between <output> and </output> tags."
    )
