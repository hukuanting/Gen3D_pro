from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Iterable


_LIVE_PLOT_NOTICE_SHOWN = False


def _flatten_dict(obj: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in obj.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(_flatten_dict(value, full_key))
        else:
            out[full_key] = value
    return out


def write_hparams_bundle(out_dir: Path | str, config_dict: dict) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    flat = _flatten_dict(config_dict)
    (out_path / "hyperparameters.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    with (out_path / "hyperparameters.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        for key in sorted(flat.keys()):
            writer.writerow([key, flat[key]])
    md_lines = ["| Key | Value |", "|---|---|"]
    for key in sorted(flat.keys()):
        md_lines.append(f"| `{key}` | `{flat[key]}` |")
    (out_path / "hyperparameters.md").write_text("\n".join(md_lines), encoding="utf-8")


def load_history(out_dir: Path | str) -> list[dict]:
    p = Path(out_dir) / "history.json"
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history(out_dir: Path | str, history_rows: list[dict]) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "history.json").write_text(json.dumps(history_rows, indent=2), encoding="utf-8")
    if not history_rows:
        return
    fieldnames: list[str] = sorted({str(k) for row in history_rows for k in row.keys()})
    with (out_path / "history.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history_rows:
            writer.writerow(row)


def upsert_history_row(out_dir: Path | str, row: dict) -> list[dict]:
    history = load_history(out_dir)
    epoch = row.get("epoch")
    replaced = False
    for idx, old in enumerate(history):
        if old.get("epoch") == epoch:
            history[idx] = row
            replaced = True
            break
    if not replaced:
        history.append(row)
        history.sort(key=lambda x: float(x.get("epoch", 0)))
    save_history(out_dir, history)
    return history


def _plot_series(ax, history: list[dict], keys: Iterable[str], title: str) -> bool:
    xs = [row.get("epoch") for row in history if "epoch" in row]
    plotted = False
    for key in keys:
        ys = [row.get(key) for row in history]
        valid = [(x, y) for x, y in zip(xs, ys) if isinstance(y, (int, float))]
        if not valid:
            continue
        ax.plot([x for x, _ in valid], [y for _, y in valid], marker="o", label=key)
        plotted = True
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(True, alpha=0.3)
    if plotted:
        ax.legend()
    return plotted


def save_training_plots(out_dir: Path | str, history: list[dict], plot_groups: list[tuple[str, str, list[str]]]) -> None:
    global _LIVE_PLOT_NOTICE_SHOWN
    if os.environ.get("APTA3D_ENABLE_LIVE_PLOTS", "").strip().lower() not in {"1", "true", "yes"}:
        if not _LIVE_PLOT_NOTICE_SHOWN:
            print("[INFO] Live training plots disabled. History is still being saved to history.json/history.csv.")
            _LIVE_PLOT_NOTICE_SHOWN = True
        return
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] Failed to import matplotlib for training plots: {e}")
        return

    try:
        for filename, title, keys in plot_groups:
            fig, ax = plt.subplots(figsize=(7, 4))
            plotted = _plot_series(ax, history, keys, title)
            if plotted:
                fig.tight_layout()
                fig.savefig(out_path / filename, dpi=160)
            plt.close(fig)
    except Exception as e:
        print(f"[WARN] Failed to save training plots in {out_path}: {e}")
