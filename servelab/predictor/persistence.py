from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from servelab.predictor.online_linear import (
    FEATURE_NAMES,
    LinearTargetModel,
    OnlineModel,
)
from servelab.predictor.security import assert_safe_persistence
from servelab.predictor.types import FEATURE_SCHEMA_VERSION, MODEL_SCHEMA_VERSION


def model_to_payload(model: OnlineModel) -> dict[str, Any]:
    payload = asdict(model)
    payload["checksum"] = _payload_checksum(payload)
    assert_safe_persistence(payload)
    return payload


def model_from_payload(payload: dict[str, Any]) -> OnlineModel:
    supplied_checksum = payload.get("checksum")
    unsigned = {key: value for key, value in payload.items() if key != "checksum"}
    if not isinstance(supplied_checksum, str) or supplied_checksum != _payload_checksum(
        unsigned
    ):
        raise ValueError("predictor model checksum mismatch")
    if unsigned.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("predictor model schema mismatch")
    if unsigned.get("feature_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("predictor feature schema mismatch")
    feature_names = tuple(str(value) for value in unsigned["feature_names"])
    if feature_names != FEATURE_NAMES:
        raise ValueError("predictor feature ordering mismatch")
    mode = str(unsigned["mode"])
    if mode not in {"direct", "residual"}:
        raise ValueError("invalid predictor model mode")
    ttft = unsigned["ttft"]
    e2e = unsigned["e2e"]
    model = OnlineModel(
        schema_version=str(unsigned["schema_version"]),
        feature_version=str(unsigned["feature_version"]),
        model_version=str(unsigned["model_version"]),
        mode=mode,  # type: ignore[arg-type]
        feature_names=feature_names,
        means=_float_tuple(unsigned["means"]),
        scales=_float_tuple(unsigned["scales"]),
        ttft=LinearTargetModel(
            intercept=float(ttft["intercept"]),
            coefficients=_float_tuple(ttft["coefficients"]),
        ),
        e2e=LinearTargetModel(
            intercept=float(e2e["intercept"]),
            coefficients=_float_tuple(e2e["coefficients"]),
        ),
        sample_count=int(unsigned["sample_count"]),
        training_start_monotonic=float(unsigned["training_start_monotonic"]),
        training_end_monotonic=float(unsigned["training_end_monotonic"]),
        valid_feature_min=_float_tuple(unsigned["valid_feature_min"]),
        valid_feature_max=_float_tuple(unsigned["valid_feature_max"]),
        ttft_mae_ms=float(unsigned["ttft_mae_ms"]),
        e2e_mae_ms=float(unsigned["e2e_mae_ms"]),
        ttft_p90_error_ms=float(unsigned["ttft_p90_error_ms"]),
        e2e_p90_error_ms=float(unsigned["e2e_p90_error_ms"]),
    )
    width = len(FEATURE_NAMES)
    vectors = (
        model.means,
        model.scales,
        model.ttft.coefficients,
        model.e2e.coefficients,
        model.valid_feature_min,
        model.valid_feature_max,
    )
    if any(len(values) != width for values in vectors):
        raise ValueError("predictor model vector width mismatch")
    if any(scale <= 0 for scale in model.scales):
        raise ValueError("predictor model scaler must be positive")
    return model


class PredictorModelStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.last_load_error: str | None = None

    def save(self, model: OnlineModel) -> None:
        payload = model_to_payload(model)
        encoded = (
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
        )
        temporary_path = Path(temporary)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def load(self) -> OnlineModel | None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("predictor model payload must be an object")
            model = model_from_payload(payload)
        except FileNotFoundError:
            self.last_load_error = "model_not_found"
            return None
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            self.last_load_error = "invalid_model"
            return None
        self.last_load_error = None
        return model


def _payload_checksum(payload: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "checksum"}
    encoded = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _float_tuple(value: object) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise ValueError("predictor model vector must be a list")
    return tuple(float(item) for item in value)
