"""Load and validate the Dalaj-GED-SuperLim JSONL dataset."""

import json
from pathlib import Path

LABEL_TO_SCORE = {"incorrect": 0.0, "correct": 1.0}
REQUIRED_FIELDS = ("sentence", "label")


def superlim_loader(path, min_examples=2):
    """Return normalized rows while retaining original metadata.

    Returned keys: text, label, score, meta, error_span_start,
    error_span_stop, confusion_incorrect_span, confusion_correction,
    error_label, education_level, l1, data_source.

    Annotation fields are retained for auxiliary training targets only.
    They must never be passed directly to the grammaticality regressor.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"SuperLim dataset not found: {path}")

    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                source = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number} in {path.name}.") from exc
            if not isinstance(source, dict):
                raise ValueError(f"Expected a JSON object at line {line_number}.")

            missing = [field for field in REQUIRED_FIELDS if field not in source]
            if missing:
                raise ValueError(f"Missing fields {missing} at line {line_number}.")

            sentence = source["sentence"]
            if not isinstance(sentence, str) or not sentence.strip():
                raise ValueError(f"Invalid sentence at line {line_number}.")
            sentence = sentence.strip()

            label = source["label"]
            if not isinstance(label, str):
                raise ValueError(f"Invalid label at line {line_number}.")
            label = label.strip().lower()
            if label not in LABEL_TO_SCORE:
                raise ValueError(f"Unknown label {label!r} at line {line_number}.")

            meta = source.get("meta") or {}
            if not isinstance(meta, dict):
                raise ValueError(f"Metadata must be an object or null at line {line_number}.")

            span = meta.get("error_span") or {}
            if not isinstance(span, dict):
                span = {}
            start, stop = span.get("start"), span.get("stop")
            for field_name, value in (("start", start), ("stop", stop)):
                if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                    raise ValueError(f"Invalid error_span.{field_name} at line {line_number}.")
            if (start is None) != (stop is None):
                raise ValueError(f"Incomplete error span at line {line_number}.")
            if start is not None and not (0 <= start <= stop <= len(sentence)):
                raise ValueError(f"Out-of-range error span at line {line_number}.")

            pair = meta.get("confusion_pair") or {}
            if not isinstance(pair, dict):
                pair = {}

            rows.append({
                "text": sentence,
                "label": label,
                "score": LABEL_TO_SCORE[label],
                "meta": meta,
                "error_span_start": start,
                "error_span_stop": stop,
                "confusion_incorrect_span": pair.get("incorrect_span"),
                "confusion_correction": pair.get("correction"),
                "error_label": meta.get("error_label"),
                "education_level": meta.get("education_level"),
                "l1": meta.get("l1"),
                "data_source": meta.get("data_source"),
            })

    if len(rows) < min_examples:
        raise ValueError(f"Only {len(rows)} valid examples were found; at least {min_examples} are required.")

    counts = {name: sum(row["label"] == name for row in rows) for name in LABEL_TO_SCORE}
    print(f"\nLoaded {len(rows)} examples from {path.name}")
    print(f"Correct: {counts['correct']} | Incorrect: {counts['incorrect']}")
    return rows
