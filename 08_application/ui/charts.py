"""Scientifically labelled Plotly charts for candidate and simulation outputs."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


BASE_COLOURS = {"A": "#2A9D8F", "C": "#457B9D", "G": "#E9C46A", "T": "#E76F51", "N": "#B8C2CC"}


def _sequence_entropy(sequence: str) -> float:
    sequence = sequence.upper()
    if not sequence:
        return 0.0
    frequencies = [sequence.count(base) / len(sequence) for base in "ACGT"]
    return float(-sum(p * math.log2(p) for p in frequencies if p > 0))


def _max_homopolymer(sequence: str) -> int:
    if not sequence:
        return 0
    longest = current = 1
    for left, right in zip(sequence, sequence[1:]):
        current = current + 1 if left == right else 1
        longest = max(longest, current)
    return longest


def enrich_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic sequence descriptors while preserving model outputs."""

    if "sequence" not in df.columns:
        raise ValueError("候選表缺少 sequence 欄位。")
    out = df.copy().reset_index(drop=True)
    out["sequence"] = out["sequence"].astype(str).str.upper().str.replace(r"[^ACGTN]", "", regex=True)
    if "candidate_id" not in out.columns:
        out["candidate_id"] = [f"APT-{index + 1:02d}" for index in range(len(out))]
    else:
        out["candidate_id"] = out["candidate_id"].astype(str)
    out["length_nt"] = out["sequence"].str.len()
    out["gc_percent"] = out["sequence"].map(
        lambda seq: 100.0 * (seq.count("G") + seq.count("C")) / max(len(seq), 1)
    )
    out["base_entropy"] = out["sequence"].map(_sequence_entropy)
    out["max_run"] = out["sequence"].map(_max_homopolymer)

    if "generator_all_site_confidence" in out.columns:
        values = pd.to_numeric(out["generator_all_site_confidence"], errors="coerce")
        out["generation_proxy_percent"] = np.clip(np.exp(values) * 100.0, 0.0, 100.0)
    elif "generator_mean_log_prob" in out.columns:
        values = pd.to_numeric(out["generator_mean_log_prob"], errors="coerce")
        out["generation_proxy_percent"] = np.clip(np.exp(values) * 100.0, 0.0, 100.0)
    else:
        out["generation_proxy_percent"] = np.nan
    return out


def candidate_landscape(df: pd.DataFrame) -> go.Figure:
    data = enrich_candidates(df)
    has_proxy = data["generation_proxy_percent"].notna().any()
    y_column = "generation_proxy_percent" if has_proxy else "base_entropy"
    y_label = "生成機率代理值 (%)" if has_proxy else "序列 Shannon entropy (bit)"
    colour = "max_run"
    fig = px.scatter(
        data,
        x="gc_percent",
        y=y_column,
        size="length_nt",
        color=colour,
        custom_data=["candidate_id", "sequence", "length_nt", "max_run"],
        color_continuous_scale=["#2A9D8F", "#F6BD60", "#C44536"],
        labels={
            "gc_percent": "GC 含量 (%)",
            y_column: y_label,
            "max_run": "最長同聚物",
            "length_nt": "長度 (nt)",
        },
    )
    fig.update_traces(
        marker={"line": {"width": 1.2, "color": "white"}, "opacity": 0.88},
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>長度 %{customdata[2]} nt"
            "<br>GC %{x:.1f}%<br>最長同聚物 %{customdata[3]}<extra></extra>"
        ),
    )
    return _polish(fig, height=360)


def base_composition_figure(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    data = enrich_candidates(df).head(top_n)
    fig = go.Figure()
    for base in "ACGT":
        values = [100.0 * seq.count(base) / max(len(seq), 1) for seq in data["sequence"]]
        fig.add_bar(
            x=data["candidate_id"],
            y=values,
            name=base,
            marker_color=BASE_COLOURS[base],
            hovertemplate=f"{base}: %{{y:.1f}}%<extra></extra>",
        )
    fig.update_layout(barmode="stack", yaxis_title="鹼基比例 (%)", xaxis_title=None)
    return _polish(fig, height=340)


def sequence_matrix_figure(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    data = enrich_candidates(df).head(top_n)
    sequences = data["sequence"].tolist()
    max_length = max((len(seq) for seq in sequences), default=1)
    codes = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
    z = []
    text = []
    for seq in sequences:
        padded = list(seq) + [""] * (max_length - len(seq))
        z.append([codes.get(base, 4) if base else np.nan for base in padded])
        text.append(padded)
    colourscale = []
    ordered = [BASE_COLOURS[base] for base in ("A", "C", "G", "T", "N")]
    for index, colour in enumerate(ordered):
        lo = index / 5
        hi = (index + 1) / 5
        colourscale.extend([(lo, colour), (hi - 1e-6, colour)])
    fig = go.Figure(
        go.Heatmap(
            z=z,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 10, "color": "white"},
            zmin=0,
            zmax=5,
            colorscale=colourscale,
            showscale=False,
            hovertemplate="%{y} · position %{x}<br>base %{text}<extra></extra>",
            x=list(range(1, max_length + 1)),
            y=data["candidate_id"],
            xgap=1,
            ygap=2,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(xaxis_title="序列位置", yaxis_title=None)
    return _polish(fig, height=max(300, 34 * len(data) + 100))


def structure_vs_spr_figure(df: pd.DataFrame) -> go.Figure:
    """Contrast a static interface descriptor with low-concentration SPR data."""

    required = {"candidate_id", "protein_dna_buried_sasa_A2", "apparent_kd_nm", "iptm"}
    if not required.issubset(df.columns):
        raise ValueError(f"SPR comparison table is missing: {sorted(required - set(df.columns))}")
    data = df.copy()
    data["condition"] = data["candidate_id"].astype(str).str.extract(r"^(E\d)")[0].fillna("Other")
    fig = px.scatter(
        data,
        x="protein_dna_buried_sasa_A2",
        y="apparent_kd_nm",
        size="iptm",
        color="condition",
        text="candidate_id",
        custom_data=["candidate_id", "sequence", "iptm", "mean_atom_plddt", "five_concentration_kd_nm"],
        color_discrete_map={"E1": "#457B9D", "E2": "#D1495B", "Other": "#718096"},
        labels={
            "protein_dna_buried_sasa_A2": "Predicted buried SASA (Å²)",
            "apparent_kd_nm": "SPR apparent Kᴅ (nM; 1/5/10 nM)",
            "condition": "Design condition",
            "iptm": "ipTM",
        },
        log_y=True,
    )
    fig.update_traces(
        textposition="top center",
        marker={"line": {"color": "white", "width": 1.3}, "opacity": 0.9},
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>ipTM %{customdata[2]:.2f}"
            "<br>mean pLDDT %{customdata[3]:.1f}<br>Primary apparent Kᴅ %{y:.2f} nM"
            "<br>Five-concentration diagnostic Kᴅ %{customdata[4]:.2f} nM<extra></extra>"
        ),
    )
    return _polish(fig, height=380)


def auc_heatmap(df: pd.DataFrame, title: str, z_range: tuple[float, float] | None = None) -> go.Figure:
    required = {"seq_id", "organ", "auc_value"}
    if not required.issubset(df.columns):
        raise ValueError(f"AUC 表缺少欄位：{sorted(required - set(df.columns))}")
    pivot = df.pivot_table(index="seq_id", columns="organ", values="auc_value", aggfunc="mean")
    values = pivot.to_numpy(dtype=float)
    log_values = np.log10(np.clip(values, 1e-12, None))
    zmin, zmax = z_range if z_range else (float(np.nanmin(log_values)), float(np.nanmax(log_values)))
    fig = go.Figure(
        go.Heatmap(
            z=log_values,
            x=pivot.columns,
            y=pivot.index,
            customdata=values,
            zmin=zmin,
            zmax=zmax,
            colorscale=[[0, "#F4F7F5"], [0.45, "#87C7BE"], [1, "#123B5D"]],
            colorbar={"title": "log10<br>AUC", "thickness": 11},
            hovertemplate="%{y} · %{x}<br>raw AUC %{customdata:.4g}<extra></extra>",
        )
    )
    fig.update_layout(title={"text": title, "font": {"size": 15}}, xaxis_title=None, yaxis_title=None)
    return _polish(fig, height=390)


def shared_auc_log_range(*frames: pd.DataFrame) -> tuple[float, float]:
    values = np.concatenate(
        [pd.to_numeric(frame["auc_value"], errors="coerce").dropna().to_numpy(dtype=float) for frame in frames]
    )
    logs = np.log10(np.clip(values, 1e-12, None))
    return float(np.nanmin(logs)), float(np.nanmax(logs))


def auc_fold_change_heatmap(baseline: pd.DataFrame, modified: pd.DataFrame) -> go.Figure:
    keys = ["seq_id", "organ"]
    left = baseline[keys + ["auc_value"]].rename(columns={"auc_value": "baseline"})
    right = modified[keys + ["auc_value"]].rename(columns={"auc_value": "modified"})
    paired = left.merge(right, on=keys, how="inner")
    paired["log2_fold_change"] = np.log2(
        np.clip(paired["modified"].astype(float), 1e-12, None)
        / np.clip(paired["baseline"].astype(float), 1e-12, None)
    )
    pivot = paired.pivot_table(index="seq_id", columns="organ", values="log2_fold_change", aggfunc="mean")
    limit = max(1.0, float(np.nanmax(np.abs(pivot.to_numpy(dtype=float)))))
    fig = go.Figure(
        go.Heatmap(
            z=pivot.to_numpy(dtype=float),
            x=pivot.columns,
            y=pivot.index,
            zmin=-limit,
            zmax=limit,
            zmid=0,
            colorscale=[[0, "#B24A45"], [0.5, "#F7F7F2"], [1, "#216869"]],
            colorbar={"title": "log2<br>fold-change", "thickness": 11},
            hovertemplate="%{y} · %{x}<br>log2 change %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title=None, yaxis_title=None)
    return _polish(fig, height=400)


def organ_fold_change_bar(baseline: pd.DataFrame, modified: pd.DataFrame) -> go.Figure:
    base_mean = baseline.groupby("organ", as_index=False)["auc_value"].mean().rename(columns={"auc_value": "baseline"})
    mod_mean = modified.groupby("organ", as_index=False)["auc_value"].mean().rename(columns={"auc_value": "modified"})
    paired = base_mean.merge(mod_mean, on="organ")
    paired["fold_change"] = paired["modified"] / np.clip(paired["baseline"], 1e-12, None)
    paired = paired.sort_values("fold_change")
    colours = ["#C44536" if value < 1 else "#2A9D8F" for value in paired["fold_change"]]
    fig = go.Figure(
        go.Bar(
            x=paired["fold_change"],
            y=paired["organ"],
            orientation="h",
            marker_color=colours,
            text=[f"{value:.2f}×" for value in paired["fold_change"]],
            textposition="outside",
            hovertemplate="%{y}<br>modified / baseline = %{x:.3f}×<extra></extra>",
        )
    )
    fig.add_vline(x=1, line_dash="dash", line_color="#78909C")
    fig.update_layout(xaxis_title="平均 AUC fold-change", yaxis_title=None)
    return _polish(fig, height=440)


def contact_bar(rows: Iterable[dict], top_n: int = 12) -> go.Figure:
    data = pd.DataFrame(list(rows)).head(top_n)
    if data.empty:
        return _polish(go.Figure(), height=300)
    residue_col = "protein_residue" if "protein_residue" in data.columns else "殘基"
    count_col = "contact_count" if "contact_count" in data.columns else "幾何接觸計數"
    data = data.sort_values(count_col)
    fig = go.Figure(
        go.Bar(
            x=data[count_col],
            y=data[residue_col],
            orientation="h",
            marker={"color": data[count_col], "colorscale": [[0, "#F6BD60"], [1, "#C44536"]]},
            hovertemplate="%{y}<br>接觸計數 %{x}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="4.5 Å 內原子接觸計數", yaxis_title=None)
    return _polish(fig, height=max(320, 28 * len(data) + 80))


def _polish(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 44, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,249,.72)",
        font={"family": "Inter, Noto Sans TC, sans-serif", "color": "#20313C", "size": 12},
        hoverlabel={"bgcolor": "#102A43", "font": {"color": "white"}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(31,61,71,.08)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(31,61,71,.08)", zeroline=False)
    return fig
