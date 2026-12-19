"""Local Hugging Face BERT token-classification inference for EntityLens."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import demo


@dataclass(frozen=True)
class Entity:
    text: str
    label: str
    start: int
    end: int


MODEL_DIR = Path(os.getenv("ENTITYLENS_MODEL_DIR", Path(__file__).with_name("model"))).resolve()
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
_model: Any | None = None
_tokenizer: Any | None = None
_id_to_label: dict[int, str] = {}
_torch: Any | None = None
_load_lock = threading.Lock()
_inference_lock = threading.Lock()


def _model_file_state() -> tuple[bool, list[str]]:
    present = [filename for filename in MODEL_FILES if (MODEL_DIR / filename).is_file()]
    return bool(present), [filename for filename in MODEL_FILES if filename not in present]


def inference_metadata() -> dict[str, Any]:
    has_any, missing = _model_file_state()
    if not has_any:
        return {"status": "ok", "inference_mode": "demo", "labels": ["PERSON", "ORGANIZATION", "LOCATION"]}
    if missing:
        return {"status": "degraded", "inference_mode": "model", "labels": [], "detail": f"Incomplete model bundle; missing: {', '.join(missing)}"}

    try:
        config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        raw = config.get("id2label", {})
        labels = list(dict.fromkeys(
            label[2:] if label.startswith(("B-", "I-")) else label
            for label in raw.values()
            if label != "O"
        ))
    except (OSError, ValueError, TypeError):
        return {"status": "degraded", "inference_mode": "model", "labels": [], "detail": "Could not read model label metadata."}
    return {"status": "ok", "inference_mode": "model", "labels": labels}


def _load_model() -> tuple[Any, Any, dict[int, str], Any]:
    global _model, _tokenizer, _id_to_label, _torch
    if _model is not None and _tokenizer is not None and _torch is not None:
        return _model, _tokenizer, _id_to_label, _torch

    with _load_lock:
        if _model is not None and _tokenizer is not None and _torch is not None:
            return _model, _tokenizer, _id_to_label, _torch
        has_any, missing = _model_file_state()
        if not has_any:
            raise RuntimeError("No model bundle is installed.")
        if missing:
            raise RuntimeError(f"Incomplete model bundle; missing: {', '.join(missing)}")

        try:
            import torch
            from transformers import AutoConfig, AutoModelForTokenClassification, BertTokenizerFast

            torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "2"))))
            raw_config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
            labels = raw_config.get("id2label", {})
            # The supplied classifier has seven output rows; its config has
            # seven labels too, despite a stale private _num_labels field.
            config = AutoConfig.from_pretrained(str(MODEL_DIR), local_files_only=True)
            config.num_labels = len(labels)

            tokenizer = BertTokenizerFast.from_pretrained(str(MODEL_DIR), local_files_only=True)
            model = AutoModelForTokenClassification.from_pretrained(
                str(MODEL_DIR),
                local_files_only=True,
                use_safetensors=True,
                low_cpu_mem_usage=True,
                config=config,
            )
            model.to("cpu")
            model.eval()
        except Exception as exc:
            raise RuntimeError(f"Could not load the local NER model: {exc}") from exc

        _model, _tokenizer, _torch = model, tokenizer, torch
        _id_to_label = {int(index): label for index, label in labels.items()}
        return _model, _tokenizer, _id_to_label, _torch


def _decode_window(label_ids: list[int], offsets: list[list[int]], id_to_label: dict[int, str]) -> list[Entity]:
    found: list[Entity] = []
    active_label: str | None = None
    active_start = active_end = 0

    def flush() -> None:
        nonlocal active_label, active_start, active_end
        if active_label is not None and active_end > active_start:
            found.append(Entity("", active_label, active_start, active_end))
        active_label = None

    for label_id, (start, end) in zip(label_ids, offsets):
        raw_label = id_to_label.get(label_id, "O")
        if start == end or raw_label == "O":
            flush()
            continue

        prefix, separator, label = raw_label.partition("-")
        if not separator or prefix not in {"B", "I"}:
            prefix, label = "B", raw_label
        if prefix == "B" or active_label != label:
            flush()
            active_label, active_start, active_end = label, start, end
        else:
            active_end = end
    flush()
    return found


def _predict_with_model(text: str) -> list[Entity]:
    model, tokenizer, id_to_label, torch = _load_model()
    encoded = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        padding=True,
        truncation=True,
        max_length=512,
        stride=64,
    )
    offsets_by_window = encoded.pop("offset_mapping")
    encoded.pop("overflow_to_sample_mapping", None)
    inputs = {key: value for key, value in encoded.items() if key in tokenizer.model_input_names}

    found: list[Entity] = []
    with _inference_lock, torch.inference_mode():
        for window_index in range(inputs["input_ids"].shape[0]):
            window = {key: value[window_index:window_index + 1] for key, value in inputs.items()}
            logits = model(**window).logits[0]
            label_ids = logits.argmax(dim=-1).tolist()
            offsets = offsets_by_window[window_index].tolist()
            found.extend(_decode_window(label_ids, offsets, id_to_label))

    # Stride overlap can report the same span twice. Exact deduplication keeps
    # offsets from the original string and leaves distinct neighboring spans.
    unique: dict[tuple[int, int, str], Entity] = {}
    for entity in found:
        unique[(entity.start, entity.end, entity.label)] = Entity(
            text=text[entity.start:entity.end],
            label=entity.label,
            start=entity.start,
            end=entity.end,
        )
    return sorted(unique.values(), key=lambda item: (item.start, item.end))


def predict_entities(text: str) -> list[Entity]:
    metadata = inference_metadata()
    if metadata["status"] != "ok":
        raise RuntimeError(metadata.get("detail", "Model bundle is not ready."))
    if metadata["inference_mode"] == "demo":
        return demo.predict_entities(text)
    return _predict_with_model(text)
