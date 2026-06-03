from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"[^\w\s가-힣]", " ", normalized, flags=re.UNICODE)
    normalized = re.sub(r"\s+", " ", normalized, flags=re.UNICODE)
    return normalized.strip()


def calculate_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _levenshtein_distance(reference, hypothesis) / len(reference)


def score_transcript(reference_text: str, hypothesis_text: str) -> dict[str, float]:
    raw_ref_words = reference_text.split()
    raw_hyp_words = hypothesis_text.split()
    norm_ref = normalize_text(reference_text)
    norm_hyp = normalize_text(hypothesis_text)

    raw_wer = calculate_error_rate(raw_ref_words, raw_hyp_words)
    normalized_wer = calculate_error_rate(norm_ref.split(), norm_hyp.split())
    raw_cer = calculate_error_rate(list(reference_text), list(hypothesis_text))
    normalized_cer = calculate_error_rate(list(norm_ref), list(norm_hyp))

    return {
        "raw_wer": raw_wer,
        "normalized_wer": normalized_wer,
        "raw_cer": raw_cer,
        "normalized_cer": normalized_cer,
        "correction_gap": max(raw_wer - normalized_wer, 0.0),
        "broken_english_preservation": max(1.0 - raw_wer, 0.0),
    }


def _levenshtein_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, reference_item in enumerate(reference, start=1):
        current = [i]
        for j, hypothesis_item in enumerate(hypothesis, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (reference_item != hypothesis_item)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]
