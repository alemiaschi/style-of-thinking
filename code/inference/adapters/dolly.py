"""
src/inference/adapters/dolly.py

Dataset adapter for Databricks Dolly-15k — Instruction Following.

We use three categories that have NO context field (prompt = instruction only),
ensuring clean prompt-content separation:
  - open_qa:        factual questions answered from knowledge (~3742 examples)
  - general_qa:     longer explanatory answers (~2191 examples)
  - creative_writing: open-ended creative generation (~709 examples)

Sampling: 333 per category (stratified), total ~999 instances.

Interface (generative variant — no evaluate())
----------------------------------------------
  load_problems(config)  -> list[dict]
  format_prompt(problem) -> str

Problem dict keys
-----------------
  id                int     global index
  instruction       str     the instruction text (= prompt)
  category          str     open_qa | general_qa | creative_writing
  reference_texts   list    single-element list with the human-written response
"""

import random
from datasets import load_dataset

DATASET_NAME  = 'databricks/databricks-dolly-15k'
CATEGORIES    = ['open_qa', 'general_qa', 'creative_writing']
N_PER_CAT     = 333
RANDOM_SEED   = 42

SYSTEM_PROMPT = (
    "You are a helpful and knowledgeable assistant. "
    "Think carefully about the instruction before responding. "
    "Put your final response between <output> and </output> tags."
)

CATEGORY_PROMPTS = {
    'open_qa':        "Answer the following question thoughtfully and accurately.",
    'general_qa':     "Answer the following question with a clear and detailed explanation.",
    'creative_writing': "Complete the following creative writing task.",
}


def load_problems(config: str = 'train') -> list:
    """
    Load N_PER_CAT stratified samples per category from Dolly-15k.

    Returns list of dicts with keys:
      id, instruction, category, reference_texts
    """
    dataset = load_dataset(DATASET_NAME, split=config)

    rng = random.Random(RANDOM_SEED)
    problems = []
    global_id = 0

    for cat in CATEGORIES:
        # Filter to this category, no context (already guaranteed for these cats)
        subset = [r for r in dataset
                  if r['category'] == cat and not r['context'].strip()]
        # Shuffle and take N_PER_CAT
        rng.shuffle(subset)
        subset = subset[:N_PER_CAT]

        for item in subset:
            problems.append({
                'id':              global_id,
                'instruction':     item['instruction'].strip(),
                'category':        cat,
                'reference_texts': [item['response'].strip()],
            })
            global_id += 1

    return problems


def format_prompt(problem: dict) -> str:
    cat_intro = CATEGORY_PROMPTS.get(problem['category'], "Follow the instruction below.")
    return (
        f"{cat_intro}\n\n"
        f"Instruction: {problem['instruction']}\n\n"
        "Put your response between <output> and </output> tags."
    )
