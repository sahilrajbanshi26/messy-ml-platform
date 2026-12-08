from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.tracking import MlflowClient

from configs.settings import get_settings
from src.models.evaluate_and_register import MODEL_VERSION_PATTERN

DEFAULT_MODEL_ROOT = Path("artifacts/models")
DEFAULT_APPROVAL_POLICY = Path("configs/model_approval.yml")
CHAMPION_ALIAS = "champion"


def _client(tracking_uri: str | None = None) -> MlflowClient:
    uri = tracking_uri or get_settings().mlflow_tracking_uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read model registry file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(value, temp_file, indent=2)
            temp_file.write("\n")
        os.replace(temp_path, path)
    except OSError:
        if temp_path and temp_path.exists():
            temp_path.unlink()
        raise


def _load_approval_policy(path: Path = DEFAULT_APPROVAL_POLICY) -> dict[str, float]:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not load approval policy {path}: {exc}") from exc
    if not isinstance(values, dict):
        raise ValueError(f"Approval policy {path} must contain a YAML object.")
    metrics = values.get("minimum_metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError(f"Approval policy {path} must define minimum_metrics.")
    result = {str(name): float(value) for name, value in metrics.items()}
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError(f"Approval policy {path} contains a non-finite metric threshold.")
    return result


def _candidate(root: Path, version: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if not MODEL_VERSION_PATTERN.fullmatch(version):
        raise ValueError("Invalid model version.")
    candidate_dir = root / version
    manifest = _read_json(candidate_dir / "manifest.json")
    metrics = _read_json(candidate_dir / "metrics.json")
    if manifest.get("model_version") != version:
        raise ValueError("Candidate manifest version does not match the requested version.")
    if manifest.get("candidate_status") != "pending_approval":
        raise ValueError("Candidate is not marked pending approval in its manifest.")
    if not (candidate_dir / "model.joblib").is_file():
        artifact = candidate_dir / "model.joblib"
        raise FileNotFoundError(f"Candidate model artifact is missing: {artifact}")
    return manifest, metrics


def _assert_metrics(metrics: dict[str, Any], policy: dict[str, float]) -> None:
    selected = metrics.get("baseline_logreg")
    if metrics.get("selected_model") == "random_forest_challenger":
        selected = metrics.get("challenger_rf")
    if not isinstance(selected, dict):
        raise ValueError("Candidate metrics do not contain the selected model metrics.")
    failures = [
        f"{name}={selected.get(name)!r} is below required {minimum}"
        for name, minimum in policy.items()
        if not isinstance(selected.get(name), (int, float)) or selected[name] < minimum
    ]
    if failures:
        raise ValueError("Candidate did not meet approval policy: " + "; ".join(failures))


def _record_history(root: Path, event: dict[str, Any]) -> None:
    path = root / "approval_history.json"
    if path.exists():
        history = json.loads(path.read_text(encoding="utf-8"))
        entries = history.get("events") if isinstance(history, dict) else None
        if not isinstance(entries, list):
            raise ValueError(f"Expected an events array in approval history {path}.")
    else:
        entries = []
    entries.append(event)
    _write_json_atomic(path, {"events": entries})


def approve_candidate(
    version: str,
    out_root: Path = DEFAULT_MODEL_ROOT,
    reason: str = "Manual review",
    tracking_uri: str | None = None,
    approval_policy_path: Path = DEFAULT_APPROVAL_POLICY,
) -> dict[str, Any]:
    manifest, metrics = _candidate(out_root, version)
    registry = manifest.get("mlflow", {})
    model_name = registry.get("registered_model_name")
    registry_version = registry.get("registered_model_version")
    if not model_name or not registry_version:
        raise ValueError("Candidate has no MLflow registered-model version.")
    policy = _load_approval_policy(approval_policy_path)
    _assert_metrics(metrics, policy)

    client = _client(tracking_uri)
    model_version = client.get_model_version(model_name, str(registry_version))
    approval_status = model_version.tags.get("approval_status")
    if approval_status not in {"pending", "approved"}:
        raise ValueError(
            f"Model registry candidate has unexpected approval status: {approval_status!r}"
        )

    pointer_path = out_root / "approved.json"
    previous_path = out_root / "previous_approved.json"
    previous = _read_json(pointer_path) if pointer_path.exists() else None
    if previous and previous.get("model_version") == version:
        return previous

    approved_at = datetime.now(UTC).isoformat()
    pointer = {
        "approval_status": "approved",
        "model_version": version,
        "artifact_path": str((out_root / version / "model.joblib").resolve()),
        "manifest_path": (out_root / version / "manifest.json").as_posix(),
        "metrics_path": (out_root / version / "metrics.json").as_posix(),
        "registered_model_name": model_name,
        "registered_model_version": str(registry_version),
        "approved_at_utc": approved_at,
        "approval_reason": reason,
    }

    client.set_model_version_tag(model_name, str(registry_version), "approval_status", "approved")
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, str(registry_version))
    if previous:
        _write_json_atomic(previous_path, previous)
    _write_json_atomic(pointer_path, pointer)
    _record_history(
        out_root,
        {
            "action": "approve",
            "model_version": version,
            "registered_model_version": str(registry_version),
            "approved_at_utc": approved_at,
            "reason": reason,
            "superseded_model_version": previous.get("model_version") if previous else None,
        },
    )
    return pointer


def rollback_approved_model(
    version: str | None = None,
    out_root: Path = DEFAULT_MODEL_ROOT,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    if version and not MODEL_VERSION_PATTERN.fullmatch(version):
        raise ValueError("Invalid rollback model version.")
    pointer_path = out_root / "approved.json"
    previous_path = out_root / "previous_approved.json"
    current = _read_json(pointer_path)
    if version:
        target = _read_json(out_root / version / "manifest.json")
    else:
        target = _read_json(previous_path)

    if version:
        if target.get("model_version") != version:
            raise ValueError("Rollback manifest version does not match the requested version.")
        registry = target.get("mlflow", {})
        target_version = {
            "approval_status": "approved",
            "model_version": target.get("model_version"),
            "artifact_path": str((out_root / version / "model.joblib").resolve()),
            "manifest_path": (out_root / version / "manifest.json").as_posix(),
            "metrics_path": (out_root / version / "metrics.json").as_posix(),
            "registered_model_name": registry.get("registered_model_name"),
            "registered_model_version": str(registry.get("registered_model_version", "")),
        }
    else:
        target_version = target

    model_version = target_version.get("model_version")
    model_name = target_version.get("registered_model_name")
    registry_version = target_version.get("registered_model_version")
    if not model_version or not model_name or not registry_version:
        raise ValueError("Rollback target is not a registered approved candidate.")
    if model_version == current.get("model_version"):
        raise ValueError("Rollback target is already the approved model.")
    artifact_path = Path(str(target_version.get("artifact_path", "")))
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Rollback model artifact is missing: {artifact_path}")

    client = _client(tracking_uri)
    registered = client.get_model_version(model_name, str(registry_version))
    if registered.tags.get("approval_status") != "approved":
        raise ValueError("Rollback target was never approved in MLflow.")
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, str(registry_version))

    rolled_back = {
        **target_version,
        "approved_at_utc": datetime.now(UTC).isoformat(),
        "approval_reason": "Rollback",
    }
    _write_json_atomic(previous_path, current)
    _write_json_atomic(pointer_path, rolled_back)
    _record_history(
        out_root,
        {
            "action": "rollback",
            "model_version": model_version,
            "registered_model_version": str(registry_version),
            "approved_at_utc": rolled_back["approved_at_utc"],
            "superseded_model_version": current.get("model_version"),
        },
    )
    return rolled_back


def main() -> None:
    parser = argparse.ArgumentParser(description="Explicitly approve or roll back churn models.")
    commands = parser.add_subparsers(dest="action", required=True)
    approve = commands.add_parser("approve")
    approve.add_argument("--version", required=True)
    approve.add_argument("--reason", default="Manual review")
    approve.add_argument("--out-root", type=Path, default=DEFAULT_MODEL_ROOT)
    approve.add_argument("--tracking-uri", default=None)
    rollback = commands.add_parser("rollback")
    rollback.add_argument("--version", default=None)
    rollback.add_argument("--out-root", type=Path, default=DEFAULT_MODEL_ROOT)
    rollback.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()
    if args.action == "approve":
        result = approve_candidate(
            version=args.version,
            out_root=args.out_root,
            reason=args.reason,
            tracking_uri=args.tracking_uri,
        )
    else:
        result = rollback_approved_model(
            version=args.version,
            out_root=args.out_root,
            tracking_uri=args.tracking_uri,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
