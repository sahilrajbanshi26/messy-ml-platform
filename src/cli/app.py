from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import typer
from rich.console import Console
from rich.table import Table

from src.models.evaluate_and_register import run as run_eval
from src.models.model_registry import approve_candidate, rollback_approved_model
from src.monitoring.run_drift_alert import run as run_drift

app = typer.Typer(help="messy-ml-platform operator CLI")
console = Console()


@app.command()
def evaluate(
    version: str = typer.Option("v1.0.0", help="Model version tag"),
    data_csv: str | None = typer.Option(None, help="Optional path to labeled CSV"),
    out_root: str = typer.Option("artifacts/models", help="Model artifacts directory"),
) -> None:
    """Evaluate baseline vs challenger model and register versioned artifacts."""
    outcome = run_eval(version=version, data_csv=data_csv, out_root=Path(out_root))
    metrics = outcome["metrics"]

    table = Table(title=f"Model Evaluation ({version}) - Selected: {metrics['selected_model']}")
    table.add_column("Candidate", style="cyan")
    table.add_column("ROC-AUC", justify="right", style="green")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right")

    for name, key in [
        ("Baseline (LogReg)", "baseline_logreg"),
        ("Challenger (RF)", "challenger_rf"),
    ]:
        m = metrics[key]
        table.add_row(
            name,
            f"{m['roc_auc']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
        )
    console.print(table)


@app.command()
def approve(
    version: str = typer.Option(..., help="Candidate version to approve"),
    reason: str = typer.Option("Manual review", help="Approval decision rationale"),
    out_root: str = typer.Option("artifacts/models", help="Model artifacts directory"),
) -> None:
    """Approve a candidate that satisfies the configured metric policy."""
    pointer = approve_candidate(version, Path(out_root), reason)
    console.print_json(json.dumps(pointer))


@app.command()
def rollback(
    version: str | None = typer.Option(
        None, help="Optional previously approved version; defaults to the previous model"
    ),
    out_root: str = typer.Option("artifacts/models", help="Model artifacts directory"),
) -> None:
    """Restore a previously approved model; no candidate is approved automatically."""
    pointer = rollback_approved_model(version, Path(out_root))
    console.print_json(json.dumps(pointer))


@app.command()
def drift(
    alpha: float = typer.Option(0.05, help="P-value drift threshold"),
    simulate_shift: float = typer.Option(1.0, help="Monthly spend multiplier for synthetic check"),
    out_json: str = typer.Option(
        "artifacts/monitoring/drift_report.json", help="Output report path"
    ),
    fail_on_drift: bool = typer.Option(False, help="Exit with code 1 when alert triggers"),
) -> None:
    """Run numeric and categorical drift checks and print a summary table."""
    report = run_drift(
        reference_csv=None,
        current_csv=None,
        alpha=alpha,
        out_json=Path(out_json),
        simulate_shift=simulate_shift,
    )

    table = Table(title=f"Drift Report (Alert Triggered: {report['alert_triggered']})")
    table.add_column("Feature", style="cyan")
    table.add_column("Test")
    table.add_column("Stat", justify="right")
    table.add_column("p-value", justify="right")
    table.add_column("Drifted", style="magenta")

    for feat, info in report["features"].items():
        table.add_row(
            feat,
            info["test"],
            f"{info['statistic']:.4f}",
            f"{info['p_value']:.6f}",
            "YES" if info["drifted"] else "no",
        )
    console.print(table)

    if fail_on_drift and report["alert_triggered"]:
        raise typer.Exit(code=1)


@app.command()
def predict(
    url: str = typer.Option("http://localhost:8000/predict", help="Predict endpoint URL"),
    api_key: str = typer.Option("dev-local-churn-key", help="X-API-Key header value"),
    age: int = typer.Option(28, help="Customer age"),
    tenure_months: int = typer.Option(2, help="Tenure in months"),
    monthly_spend: float = typer.Option(400.0, help="Monthly spend"),
    support_calls: int = typer.Option(3, help="Support calls count"),
    last_login_days: int = typer.Option(30, help="Days since last login"),
    contract_type: str = typer.Option("Month-to-Month", help="Contract type"),
    payment_method: str = typer.Option("UPI", help="Payment method"),
) -> None:
    """Send a sample churn scoring request to the FastAPI service."""
    payload = {
        "age": age,
        "tenure_months": tenure_months,
        "monthly_spend": monthly_spend,
        "support_calls": support_calls,
        "last_login_days": last_login_days,
        "contract_type": contract_type,
        "payment_method": payment_method,
    }
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Key": api_key},
        method="POST",
    )
    try:
        with urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except URLError as exc:
        console.print(f"[red]Request failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(body)


if __name__ == "__main__":
    app()
