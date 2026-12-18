"""Sequence-level metrics used by XAI behavior validation.

此 module 對應 spec 圖 1 Step 3：比較 generated_seq 與 ground-truth
aptamer 的 edit similarity、k-mer Jaccard、GC 差異。這些 metric 與模型
推論解耦，方便單元測試與替換。
"""

from __future__ import annotations

from scripts.modeling.data.generator_data import clean_dna_sequence


def _levenshtein_distance_fallback(s1: str, s2: str) -> int:
    """Pure-Python Levenshtein distance.

    python-Levenshtein 不是 requirements.txt 的正式依賴，因此保留 fallback，
    避免 XAI pipeline 因 optional dependency 缺失而中斷。
    """
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    prev = list(range(len(s2) + 1))
    for i, ch1 in enumerate(s1, start=1):
        curr = [i]
        for j, ch2 in enumerate(s2, start=1):
            insert = curr[j - 1] + 1
            delete = prev[j] + 1
            replace = prev[j - 1] + (0 if ch1 == ch2 else 1)
            curr.append(min(insert, delete, replace))
        prev = curr
    return prev[-1]


def levenshtein_distance(s1: str, s2: str) -> int:
    """Use python-Levenshtein if present, otherwise fallback."""
    try:
        from Levenshtein import distance as lev_distance  # type: ignore

        return int(lev_distance(s1, s2))
    except Exception:
        return _levenshtein_distance_fallback(s1, s2)


def normalized_edit_similarity(s1: str, s2: str) -> float:
    """1 - normalized Levenshtein distance; higher means more similar."""
    seq1 = clean_dna_sequence(s1)
    seq2 = clean_dna_sequence(s2)
    max_len = max(len(seq1), len(seq2), 1)
    return float(1.0 - levenshtein_distance(seq1, seq2) / max_len)


def kmer_jaccard(s1: str, s2: str, k: int = 4) -> float:
    """k-mer Jaccard similarity; higher means more local motif overlap."""
    seq1 = clean_dna_sequence(s1)
    seq2 = clean_dna_sequence(s2)
    k = max(1, int(k))
    set1 = {seq1[i : i + k] for i in range(max(0, len(seq1) - k + 1))}
    set2 = {seq2[i : i + k] for i in range(max(0, len(seq2) - k + 1))}
    if not set1 or not set2:
        return 0.0
    return float(len(set1 & set2) / len(set1 | set2))


def gc_fraction(seq: str) -> float:
    """GC fraction for a cleaned DNA sequence."""
    cleaned = clean_dna_sequence(seq)
    if not cleaned:
        return 0.0
    return float(cleaned.count("G") + cleaned.count("C")) / float(len(cleaned))


def gc_diff(s1: str, s2: str) -> float:
    """Absolute GC-content difference; lower means closer composition."""
    return abs(gc_fraction(s1) - gc_fraction(s2))
