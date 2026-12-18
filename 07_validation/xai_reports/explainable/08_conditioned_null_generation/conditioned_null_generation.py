from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[4]
XAI_ROOT = PROJECT_ROOT / "07_validation/xai_reports"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.modeling.data.generator_data import clean_dna_sequence, decode_generator_tokens, seq_len_to_bin
from scripts.modeling.inference.generator_inference import AptamerGenerator
from scripts.modeling.inference.predictor import AptamerPredictor


BASES = ["A", "C", "G", "T"]
BASE_TO_INDEX = {base: i for i, base in enumerate(BASES)}


@dataclass
class ConditionedNullSummary:
    n_conditioned_sequences: int
    n_null_sequences: int
    target_length: int
    mean_conditioned_length: float
    mean_null_length: float
    mean_conditioned_gc: float
    mean_null_gc: float
    mean_position_kl_conditioned_vs_null: float
    max_position_kl: float
    max_kl_position_1based: int
    mean_conditioned_compatibility: float | None
    mean_null_compatibility: float | None
    interpretation: str


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def resolve_default_graph(target_query: str = "Thrombin") -> Path:
    candidates = [
        XAI_ROOT / "explainable" / "04_kd_validation" / "kd_results.csv",
        PROJECT_ROOT / "03_training_data/finetune" / "metadata.parquet",
    ]
    for path in candidates:
        if not path.exists():
            continue
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, usecols=lambda c: c in {"target_name", "graph_path_resolved", "graph_path"})
        else:
            df = pd.read_parquet(path)
        if target_query:
            sub = df[df.get("target_name", pd.Series(dtype=str)).astype(str).str.contains(target_query, case=False, na=False)]
            if not sub.empty:
                df = sub
        for _, row in df.iterrows():
            for key in ("graph_path_resolved", "graph_path"):
                value = str(row.get(key, "")).strip()
                if value and Path(value).exists():
                    return Path(value)
    raise FileNotFoundError("Could not resolve a default graph path. Pass --graph_path explicitly.")


def load_graph(path: str | Path | None, target_query: str) -> tuple[Path, dict]:
    graph_path = Path(path) if path else resolve_default_graph(target_query)
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph path not found: {graph_path}")
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    return graph_path, graph


def site_embedding(
    predictor: AptamerPredictor,
    generator: AptamerGenerator,
    graph: dict,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    p_batch = predictor._prepare_protein(graph)
    use_multi = getattr(generator.cfg.generator, "use_multi_token_site", True)
    protein_tower = getattr(predictor.model, "protein_tower", None)
    if use_multi and protein_tower is not None and hasattr(protein_tower, "encode_dense"):
        max_nodes = int(getattr(generator.cfg.generator, "site_max_nodes", 128))
        return protein_tower.encode_dense(
            x_lock=p_batch["x_lock"],
            x_esm=p_batch["x_esm"],
            pos=p_batch["pos"],
            edge_index=p_batch["edge_index"],
            edge_attr=p_batch["edge_attr"],
            batch=p_batch["batch"],
            max_nodes=max_nodes,
        )
    return predictor.model.encode_protein(p_batch), None


def gc_fraction(seq: str) -> float:
    seq = clean_dna_sequence(seq)
    if not seq:
        return float("nan")
    return float(seq.count("G") + seq.count("C")) / float(len(seq))


def distinct_n(sequences: Iterable[str], n: int) -> float:
    total = 0
    unique: set[str] = set()
    for seq in sequences:
        seq = clean_dna_sequence(seq)
        grams = [seq[i : i + n] for i in range(0, max(0, len(seq) - n + 1))]
        total += len(grams)
        unique.update(grams)
    return float(len(unique)) / float(total) if total else float("nan")


@torch.no_grad()
def generate_group(
    generator: AptamerGenerator,
    site_emb: torch.Tensor | None,
    site_mask: torch.Tensor | None,
    group: str,
    n_sequences: int,
    max_new_tokens: int,
    target_length: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
) -> list[dict]:
    rows: list[dict] = []
    length_bin = None
    if target_length > 0:
        length_bin = torch.tensor(seq_len_to_bin(target_length), dtype=torch.long, device=generator.device)
    for i in range(n_sequences):
        torch.manual_seed(seed + i)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + i)
        tokens = generator.model.generate(
            site_emb=site_emb,
            site_mask=site_mask,
            length_bin=length_bin,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            num_return_sequences=1,
        )
        seq = clean_dna_sequence(decode_generator_tokens(tokens[0]))
        rows.append(
            {
                "group": group,
                "replicate": i + 1,
                "sequence": seq,
                "length": len(seq),
                "gc_fraction": gc_fraction(seq),
            }
        )
    return rows


def attach_scorer_predictions(predictor: AptamerPredictor, graph: dict, rows: list[dict], batch_size: int) -> None:
    valid = [row for row in rows if row["sequence"]]
    if not valid:
        return
    preds = predictor.predict(graph, [row["sequence"] for row in valid], batch_size=batch_size)
    for row, pred in zip(valid, preds):
        row["compatibility_score"] = float(pred.get("compatibility_score", float("nan")))
        row["kd_proxy"] = float(pred.get("kd_proxy", float("nan")))


def base_frequency_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, sub in df.groupby("group"):
        joined = "".join(sub["sequence"].astype(str).tolist())
        total = max(1, sum(joined.count(base) for base in BASES))
        for base in BASES:
            count = joined.count(base)
            rows.append({"group": group, "base": base, "count": int(count), "frequency": float(count) / float(total)})
    freq = pd.DataFrame(rows)
    pivot = freq.pivot(index="base", columns="group", values="frequency").reset_index()
    for col in ("conditioned", "null"):
        if col not in pivot.columns:
            pivot[col] = np.nan
    pivot["conditioned_minus_null"] = pivot["conditioned"] - pivot["null"]
    return pivot[["base", "conditioned", "null", "conditioned_minus_null"]]


def per_position_probs(sequences: list[str], max_len: int) -> np.ndarray:
    counts = np.ones((max_len, len(BASES)), dtype=np.float64) * 1e-6
    for seq in sequences:
        for pos, base in enumerate(clean_dna_sequence(seq)[:max_len]):
            if base in BASE_TO_INDEX:
                counts[pos, BASE_TO_INDEX[base]] += 1.0
    return counts / counts.sum(axis=1, keepdims=True)


def position_tables(df: pd.DataFrame, max_len: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    conditioned = df[df["group"] == "conditioned"]["sequence"].astype(str).tolist()
    null = df[df["group"] == "null"]["sequence"].astype(str).tolist()
    p = per_position_probs(conditioned, max_len)
    q = per_position_probs(null, max_len)
    kl = np.sum(np.where(p > 0, p * np.log(p / np.clip(q, 1e-12, None)), 0.0), axis=1)
    token_rows = []
    for pos in range(max_len):
        for i, base in enumerate(BASES):
            token_rows.append(
                {
                    "position_1based": pos + 1,
                    "base": base,
                    "conditioned_probability": float(p[pos, i]),
                    "null_probability": float(q[pos, i]),
                    "conditioned_minus_null": float(p[pos, i] - q[pos, i]),
                    "abs_shift": float(abs(p[pos, i] - q[pos, i])),
                }
            )
    kl_df = pd.DataFrame(
        {
            "position_1based": np.arange(1, max_len + 1, dtype=int),
            "kl_conditioned_vs_null": kl,
            "max_abs_token_shift": np.max(np.abs(p - q), axis=1),
        }
    )
    return pd.DataFrame(token_rows), kl_df


def plot_base_frequency(freq: pd.DataFrame, out_path: Path) -> None:
    x = np.arange(len(BASES))
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.bar(x - 0.18, freq["conditioned"], width=0.36, label="Conditioned", color="#2E86AB")
    ax.bar(x + 0.18, freq["null"], width=0.36, label="Null embedding", color="#F18F01")
    ax.set_xticks(x)
    ax.set_xticklabels(BASES)
    ax.set_ylabel("Base frequency")
    ax.set_title("Conditioned vs Null-Site Base Frequencies", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_kl(kl_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(kl_df["position_1based"], kl_df["kl_conditioned_vs_null"], linewidth=2.0, color="#4C78A8")
    ax.fill_between(
        kl_df["position_1based"],
        kl_df["kl_conditioned_vs_null"],
        0.0,
        color="#4C78A8",
        alpha=0.15,
    )
    ax.set_xlabel("DNA position")
    ax.set_ylabel("KL(conditioned || null)")
    ax.set_title("Per-Position Protein-Conditioning Divergence", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_token_shift(token_df: pd.DataFrame, out_path: Path) -> None:
    pivot = token_df.pivot(index="base", columns="position_1based", values="conditioned_minus_null").loc[BASES]
    fig, ax = plt.subplots(figsize=(max(8.0, pivot.shape[1] * 0.22), 3.8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_yticks(np.arange(len(BASES)))
    ax.set_yticklabels(BASES)
    step = max(1, int(math.ceil(pivot.shape[1] / 20)))
    ticks = np.arange(0, pivot.shape[1], step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(int(pivot.columns[i])) for i in ticks], rotation=0)
    ax.set_xlabel("DNA position")
    ax.set_title("Token Probability Shift: Conditioned - Null", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("Probability shift")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_report(out_dir: Path, summary: ConditionedNullSummary) -> None:
    lines = [
        "# Conditioned vs Null-Site Generation Report",
        "",
        "## Question",
        "Does the protein site embedding change the generator's DNA distribution relative to a zero/null site embedding?",
        "",
        "## Method",
        "- Generate paired samples from the same generator checkpoint.",
        "- Use the real encoded protein-site embedding for the conditioned arm.",
        "- Replace the site embedding with an all-zero tensor for the null arm while preserving the site mask shape.",
        "- Compare global base frequencies, per-position token probabilities, sequence diversity, GC fraction, and scorer outputs.",
        "",
        "## Summary",
        "| Metric | Value |",
        "|---|---:|",
        f"| Conditioned sequences | {summary.n_conditioned_sequences} |",
        f"| Null sequences | {summary.n_null_sequences} |",
        f"| Target length | {summary.target_length} |",
        f"| Mean conditioned length | {summary.mean_conditioned_length:.3f} |",
        f"| Mean null length | {summary.mean_null_length:.3f} |",
        f"| Mean conditioned GC | {summary.mean_conditioned_gc:.3f} |",
        f"| Mean null GC | {summary.mean_null_gc:.3f} |",
        f"| Mean position KL | {summary.mean_position_kl_conditioned_vs_null:.4f} |",
        f"| Max position KL | {summary.max_position_kl:.4f} |",
        f"| Max-KL position | {summary.max_kl_position_1based} |",
    ]
    if summary.mean_conditioned_compatibility is not None and summary.mean_null_compatibility is not None:
        lines.extend(
            [
                f"| Mean conditioned compatibility | {summary.mean_conditioned_compatibility:.4f} |",
                f"| Mean null compatibility | {summary.mean_null_compatibility:.4f} |",
            ]
        )
    lines.extend(
        [
            "",
            "## Figures",
            "![Base frequency comparison](figures/base_frequency_comparison.png)",
            "",
            "![Per-position KL](figures/per_position_kl.png)",
            "",
            "![Token probability shift](figures/token_probability_shift.png)",
            "",
            "## Interpretation",
            summary.interpretation,
            "",
            "## Outputs",
            "- `tables/generated_sequences.csv`",
            "- `tables/base_frequency_comparison.csv`",
            "- `tables/per_position_token_probability.csv`",
            "- `tables/per_position_kl.csv`",
            "- `summary.json`",
        ]
    )
    (out_dir / "Task_Report.md").write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Causal XAI: conditioned vs null-site generator comparison.")
    parser.add_argument("--generator_ckpt", default=str(PROJECT_ROOT / "05_model_output/checkpoints" / "generator_conditional_official_v3" / "best.pt"))
    parser.add_argument("--scorer_ckpt", default=str(PROJECT_ROOT / "05_model_output/checkpoints" / "finetune_all_official_v6" / "best.pt"))
    parser.add_argument("--graph_path", default="")
    parser.add_argument("--target_query", default="Thrombin")
    parser.add_argument("--output_dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--n_sequences", type=int, default=64)
    parser.add_argument("--target_length", type=int, default=30)
    parser.add_argument("--max_new_tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    return parser


def main(args: argparse.Namespace | None = None) -> Path:
    ns = build_parser().parse_args() if args is None else args
    set_style()
    out_dir = Path(ns.output_dir)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    device = ns.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    graph_path, graph = load_graph(ns.graph_path or None, ns.target_query)
    predictor = AptamerPredictor(ns.scorer_ckpt, device=device)
    generator = AptamerGenerator(ns.generator_ckpt, scorer_checkpoint_path=None, device=device)

    cond_emb, cond_mask = site_embedding(predictor, generator, graph)
    null_emb = torch.zeros_like(cond_emb) if cond_emb is not None else None
    null_mask = cond_mask.clone() if cond_mask is not None else None

    rows = []
    rows.extend(
        generate_group(
            generator,
            cond_emb,
            cond_mask,
            "conditioned",
            ns.n_sequences,
            ns.max_new_tokens,
            ns.target_length,
            ns.temperature,
            ns.top_k,
            ns.top_p,
            ns.seed,
        )
    )
    rows.extend(
        generate_group(
            generator,
            null_emb,
            null_mask,
            "null",
            ns.n_sequences,
            ns.max_new_tokens,
            ns.target_length,
            ns.temperature,
            ns.top_k,
            ns.top_p,
            ns.seed,
        )
    )
    attach_scorer_predictions(predictor, graph, rows, batch_size=ns.batch_size)
    seq_df = pd.DataFrame(rows)
    seq_df.to_csv(table_dir / "generated_sequences.csv", index=False)

    freq_df = base_frequency_table(seq_df)
    freq_df.to_csv(table_dir / "base_frequency_comparison.csv", index=False)

    max_len = int(max(ns.target_length, seq_df["length"].max() if not seq_df.empty else ns.target_length, 1))
    token_df, kl_df = position_tables(seq_df, max_len=max_len)
    token_df.to_csv(table_dir / "per_position_token_probability.csv", index=False)
    kl_df.to_csv(table_dir / "per_position_kl.csv", index=False)

    plot_base_frequency(freq_df, fig_dir / "base_frequency_comparison.png")
    plot_kl(kl_df, fig_dir / "per_position_kl.png")
    plot_token_shift(token_df, fig_dir / "token_probability_shift.png")

    max_row = kl_df.sort_values("kl_conditioned_vs_null", ascending=False).iloc[0]
    cond = seq_df[seq_df["group"] == "conditioned"]
    null = seq_df[seq_df["group"] == "null"]
    comp_cols = seq_df.columns
    cond_compat = float(cond["compatibility_score"].mean()) if "compatibility_score" in comp_cols else None
    null_compat = float(null["compatibility_score"].mean()) if "compatibility_score" in comp_cols else None
    mean_kl = float(kl_df["kl_conditioned_vs_null"].mean())
    interpretation = (
        "A larger KL/token-shift signal means the protein-site embedding changes token probabilities beyond the DNA prior. "
        "Near-zero KL and similar base frequencies indicate the generator is behaving mostly like a site-independent DNA language model."
    )
    summary = ConditionedNullSummary(
        n_conditioned_sequences=int(len(cond)),
        n_null_sequences=int(len(null)),
        target_length=int(ns.target_length),
        mean_conditioned_length=float(cond["length"].mean()),
        mean_null_length=float(null["length"].mean()),
        mean_conditioned_gc=float(cond["gc_fraction"].mean()),
        mean_null_gc=float(null["gc_fraction"].mean()),
        mean_position_kl_conditioned_vs_null=mean_kl,
        max_position_kl=float(max_row["kl_conditioned_vs_null"]),
        max_kl_position_1based=int(max_row["position_1based"]),
        mean_conditioned_compatibility=cond_compat,
        mean_null_compatibility=null_compat,
        interpretation=interpretation,
    )
    payload = asdict(summary)
    payload["graph_path"] = str(graph_path)
    payload["conditioned_distinct_1"] = distinct_n(cond["sequence"].tolist(), 1)
    payload["conditioned_distinct_2"] = distinct_n(cond["sequence"].tolist(), 2)
    payload["null_distinct_1"] = distinct_n(null["sequence"].tolist(), 1)
    payload["null_distinct_2"] = distinct_n(null["sequence"].tolist(), 2)
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(out_dir, summary)
    print(f"Conditioned/null generation XAI written to {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
