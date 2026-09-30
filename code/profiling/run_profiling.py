"""
src/profiling/run_profiling.py

Given a raw text string (e.g., a reasoning trace), annotates it with Stanza
and extracts linguistic features using ProfilingUD (ling_monitoring.py).

Granularity levels
------------------
  full      - entire text as one document  → one feature dict
  steps     - split by paragraph (double newline) → list of feature dicts, one per step
  sentences - sentence-level ProfilingUD mode → list of feature dicts, one per sentence

Usage (from command line, for quick testing)
--------------------------------------------
  python run_profiling.py --text "Your text here." --level full
  python run_profiling.py --file path/to/trace.txt --level steps

Returns (when imported)
-----------------------
  profile_text(text, level='full') -> dict | list[dict]
"""

import os
import re
import sys
import tempfile

import stanza

# Make ProfilingUD importable from src/profiling/ (two levels up → LingDrift root)
_PROFILINGUD_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'ProfilingUD')
)
sys.path.insert(0, _PROFILINGUD_DIR)
from ling_monitoring import read_file, read_and_compute  # noqa: E402

# ---------------------------------------------------------------------------
# Stanza pipeline — loaded once, reused across calls
# ---------------------------------------------------------------------------

_nlp = None


def get_pipeline() -> stanza.Pipeline:
    """Load (and cache) the English Stanza pipeline."""
    global _nlp
    if _nlp is None:
        stanza.download('en', verbose=False)
        _nlp = stanza.Pipeline(
            'en',
            processors='tokenize,pos,lemma,depparse',
            verbose=False,
            use_gpu=False,
        )
    return _nlp


# ---------------------------------------------------------------------------
# Text → CoNLL-U
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """
    Sanitize text before passing to Stanza:
    1. Remove Unicode control characters (category 'C'), keeping normal whitespace.
    2. Replace non-ASCII characters (Greek letters, math symbols, superscripts, etc.)
       with a space — these are out-of-distribution for Stanza's English model and
       trigger crashes in the POS/lemma processors on scientific reasoning traces.
    """
    import unicodedata
    cleaned = ''.join(
        c for c in text
        if not unicodedata.category(c).startswith('C') or c in '\n\t '
    )
    return ''.join(c if ord(c) < 128 else ' ' for c in cleaned)


def _split_chunks(text: str, max_chars: int = 4000) -> list:
    """
    Split text into chunks of at most max_chars characters.
    Priority: paragraph boundaries (double newline) > single newlines > hard cuts.
    This is necessary because some reasoning traces have single paragraphs of
    20k+ characters, which cause OOM in Stanza's neural models.
    """
    def _split_lines(block: str) -> list:
        """Split a block that is still too large at single-newline boundaries."""
        lines = block.split('\n')
        result, current, current_len = [], [], 0
        for line in lines:
            if current_len + len(line) > max_chars and current:
                result.append('\n'.join(current))
                current, current_len = [], 0
            if len(line) > max_chars:
                # Single line longer than max_chars: hard-cut at char boundaries
                for i in range(0, len(line), max_chars):
                    result.append(line[i:i + max_chars])
            else:
                current.append(line)
                current_len += len(line)
        if current:
            result.append('\n'.join(current))
        return result

    paragraphs = re.split(r'\n{2,}', text.strip())
    chunks = []
    current = []
    current_len = 0
    for para in paragraphs:
        if current_len + len(para) > max_chars and current:
            chunks.append('\n\n'.join(current))
            current, current_len = [], 0
        if len(para) > max_chars:
            # Paragraph itself too large — flush current then split the para further
            if current:
                chunks.append('\n\n'.join(current))
                current, current_len = [], 0
            chunks.extend(_split_lines(para))
        else:
            current.append(para)
            current_len += len(para)
    if current:
        chunks.append('\n\n'.join(current))
    return [c for c in chunks if c.strip()]


def text_to_conllu(text: str, filepath: str) -> None:
    """
    Annotate text with Stanza and write the result to filepath in CoNLL-U format.

    To avoid segfaults / OOM on very long reasoning traces, the text is split
    into paragraph-based chunks (~4000 chars each) before passing to Stanza.
    All sentences are written to the same file with continuous sent_ids so
    ProfilingUD treats the whole trace as one document.

    Writes exactly the 10 columns expected by ProfilingUD:
      id  form  lemma  upos  xpos  feats  head  deprel  deps  misc
    """
    nlp = get_pipeline()
    chunks = _split_chunks(text)

    sent_id = 1
    with open(filepath, 'w', encoding='utf-8') as f:
        for chunk in chunks:
            cleaned = _clean_text(chunk)
            if not cleaned.strip():
                continue
            try:
                doc = nlp(cleaned)
            except TypeError:
                # Stanza's vocabulary can corrupt after many records (stateful bug
                # in pipeline's internal id2unit lookup). Reset the global pipeline
                # and retry once on a fresh instance.
                global _nlp
                _nlp = None
                nlp = get_pipeline()
                doc = nlp(cleaned)
            for sent in doc.sentences:
                # Skip degenerate sentences:
                # - fewer than 3 content words → ProfilingUD crashes
                # - more than 200 tokens → very deep dependency tree overflows
                #   the C stack in ProfilingUD's recursive max_depth()
                content_words = [w for w in sent.words if w.upos != 'PUNCT']
                if len(content_words) < 3 or len(sent.words) > 200:
                    continue
                # Build safe head dict: fix self-loops first, then detect any
                # remaining cycles (e.g. A→B→A). max_depth() in ProfilingUD
                # recurses through children and will segfault on any cycle.
                # Strategy: from each token, follow the head chain; if we take
                # more steps than there are tokens, we're in a cycle — break it
                # by redirecting that token's head to root (0).
                n = len(sent.words)
                raw_heads = {
                    w.id: (0 if (w.head is None or w.head == w.id) else w.head)
                    for w in sent.words
                }
                safe_heads = dict(raw_heads)
                for wid in raw_heads:
                    curr, steps = wid, 0
                    while curr != 0 and steps <= n:
                        curr = raw_heads.get(curr, 0)
                        steps += 1
                    if steps > n:
                        safe_heads[wid] = 0   # break cycle

                f.write(f'# sent_id = {sent_id}\n')
                f.write(f'# text = {sent.text.replace(chr(10), " ")}\n')
                for word in sent.words:
                    feats  = word.feats if word.feats else '_'
                    deprel = word.deprel if word.deprel else '_'
                    f.write(
                        f'{word.id}\t{word.text}\t{word.lemma}\t'
                        f'{word.upos}\t{word.xpos}\t{feats}\t'
                        f'{safe_heads[word.id]}\t{deprel}\t_\t_\n'
                    )
                f.write('\n')
                sent_id += 1


# ---------------------------------------------------------------------------
# Feature flattening
# ---------------------------------------------------------------------------

def flatten_features(features: dict) -> dict:
    """
    Convert ProfilingUD's nested output into a flat {str: float} dict.

    ProfilingUD returns two types of values:
      - Scalar (int or float)  → kept as-is
      - Distribution (list of (subkey, value) tuples) → expanded to feat_subkey: value
    """
    flat = {}
    for feat_name, value in features.items():
        if isinstance(value, (int, float)):
            flat[feat_name] = float(value)
        elif value is None:
            flat[feat_name] = 0.0
        elif isinstance(value, list):
            for subkey, subvalue in value:
                flat[f'{feat_name}_{subkey}'] = float(subvalue)
    return flat


# ---------------------------------------------------------------------------
# Level-specific profiling functions
# ---------------------------------------------------------------------------

def _profile_full(text: str) -> dict:
    """Profile entire text as one document. Returns one feature dict."""
    with tempfile.NamedTemporaryFile(suffix='.conllu', mode='w', delete=False, encoding='utf-8') as f:
        tmp_path = f.name
    try:
        text_to_conllu(text, tmp_path)
        # Guard: if all sentences were filtered out (e.g. text too short or all
        # non-ASCII), the CoNLL-U file is empty and ProfilingUD would crash with
        # ZeroDivisionError on n_sentences = 0.
        if os.path.getsize(tmp_path) == 0:
            return None
        docs = read_file(tmp_path)
        doc_item = list(docs.items())[0]          # (doc_id, {sent_id: Sentence})
        computed = read_and_compute(doc_item, type_chosen=1)
        doc_id = list(computed.keys())[0]
        return flatten_features(computed[doc_id])
    finally:
        os.unlink(tmp_path)


def _profile_steps(text: str) -> list:
    """
    Split text by paragraph (2+ newlines), profile each paragraph as a document.
    Paragraphs shorter than 20 characters are skipped.
    Returns a list of feature dicts; each dict has an extra '_step_index' key.
    """
    paragraphs = re.split(r'\n{2,}', text.strip())
    paragraphs = [p.strip() for p in paragraphs if len(p.strip()) >= 20]

    results = []
    for i, para in enumerate(paragraphs):
        with tempfile.NamedTemporaryFile(suffix='.conllu', mode='w', delete=False, encoding='utf-8') as f:
            tmp_path = f.name
        try:
            text_to_conllu(para, tmp_path)
            # Skip paragraphs whose sentences were all filtered out (< 3 content words
            # or > 200 tokens): the resulting CoNLL-U file is empty and ProfilingUD
            # would crash with ZeroDivisionError on n_sentences = 0.
            if os.path.getsize(tmp_path) == 0:
                continue
            docs = read_file(tmp_path)
            doc_item = list(docs.items())[0]
            computed = read_and_compute(doc_item, type_chosen=1)
            doc_id = list(computed.keys())[0]
            flat = flatten_features(computed[doc_id])
            flat['_step_index'] = float(i)
            results.append(flat)
        finally:
            os.unlink(tmp_path)
    return results


def _profile_sentences(text: str) -> list:
    """
    Profile each sentence individually using ProfilingUD's sentence mode (type=0).
    Returns a list of feature dicts; each dict has an extra '_sent_id' key.
    """
    with tempfile.NamedTemporaryFile(suffix='.conllu', mode='w', delete=False, encoding='utf-8') as f:
        tmp_path = f.name
    try:
        text_to_conllu(text, tmp_path)
        docs = read_file(tmp_path)
        doc_item = list(docs.items())[0]
        computed = read_and_compute(doc_item, type_chosen=0)   # sentence mode
        results = []
        for sent_id, feat_dict in computed.items():
            flat = flatten_features(feat_dict)
            flat['_sent_id'] = sent_id
            results.append(flat)
        return results
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def profile_text(text: str, level: str = 'full') -> 'dict | list':
    """
    Profile a reasoning trace.

    Args:
        text:  raw text string (a reasoning trace or any prose)
        level: 'full' | 'steps' | 'sentences'

    Returns:
        'full'      → dict {feature_name: float}
        'steps'     → list of dicts, one per paragraph (+ '_step_index')
        'sentences' → list of dicts, one per sentence (+ '_sent_id')
    """
    if level == 'full':
        return _profile_full(text)
    elif level == 'steps':
        return _profile_steps(text)
    elif level == 'sentences':
        return _profile_sentences(text)
    else:
        raise ValueError(f"level must be 'full', 'steps', or 'sentences'. Got: {level!r}")


# ---------------------------------------------------------------------------
# CLI entry point (for quick testing)
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(description='Run ProfilingUD on a text string or file.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--text', type=str, help='raw text string to profile')
    group.add_argument('--file', type=str, help='path to a .txt file to profile')
    parser.add_argument('--level', choices=['full', 'steps', 'sentences'], default='full')
    args = parser.parse_args()

    if args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        text = args.text

    result = profile_text(text, level=args.level)
    print(json.dumps(result, indent=2, ensure_ascii=False))
