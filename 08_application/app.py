"""AptaGen-3D exhibition interface.

The UI presents three scientific stages without changing the underlying model,
PBPK, or docking implementations.  Uploaded structures and every derived result
remain local to the project workspace.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui.charts import (
    auc_fold_change_heatmap,
    auc_heatmap,
    base_composition_figure,
    candidate_landscape,
    contact_bar,
    enrich_candidates,
    organ_fold_change_bar,
    sequence_matrix_figure,
    shared_auc_log_range,
    structure_vs_spr_figure,
)
from ui.structure_viz import (
    best_protein_chain_match,
    build_structure_figure,
    extract_last_pdb_model,
    find_interface_residues,
    interface_table,
    load_structure,
    parse_residue_keys,
    resolve_residue_selection,
    structure_metrics,
)
from ui.science import attach_final_spr_evidence, filter_developable_candidates, resolve_design_inputs
from ui.theme import hero, inject_theme, mini_card, section_heading


st.set_page_config(
    page_title="AptaGen-3D｜智慧適體設計平台",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_theme()


logging.basicConfig(level=logging.INFO, format="%(asctime)s · %(levelname)s · %(message)s")
LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_DIR = PROJECT_ROOT / "08_application/temp_ui_uploads"
RESULTS_ROOT = PROJECT_ROOT / "06_inference/outputs"
TEMP_DIR.mkdir(exist_ok=True)
RESULTS_ROOT.mkdir(exist_ok=True)

DUAL_TOWER_CKPT = PROJECT_ROOT / "05_model_output/checkpoints" / "finetune_all_official_v6" / "best.pt"
GENERATOR_CKPT = PROJECT_ROOT / "05_model_output/checkpoints" / "generator_dpo_official_v4" / "best.pt"

DEMO_PROTEIN = PROJECT_ROOT / "06_inference/inference_data" / "thrombin.cif"
DEMO_COMPLEX = PROJECT_ROOT / "06_inference/inference_data" / "hd22_ans.cif"
DEMO_STRUCTURE_METRICS = PROJECT_ROOT / "09_publication/paper" / "analysis" / "structure_prediction_metrics_top_models.csv"
DEMO_ADMET_ROOT = PROJECT_ROOT / "06_inference/outputs" / "ui_admet"

DESIGN_TOP_K = 10
DESIGN_PER_LENGTH = 10
DESIGN_MIN_GC = 0.20
DESIGN_MAX_GC = 0.85
DESIGN_MAX_HOMOPOLYMER = 5
DESIGN_INTERFACE_CUTOFF_ANGSTROM = 5.0
DESIGN_MIN_CHAIN_IDENTITY = 0.70
DESIGN_MIN_CHAIN_COVERAGE = 0.50
DESIGN_STEPS = (
    ("target", "目標與位點"),
    ("length", "設計空間"),
    ("review", "確認執行"),
)

ADMET_FIXED_DOSE_MG = 10.0
ADMET_FIXED_T_MAX_H = 1.0
ADMET_MODIFICATIONS = {
    "PEG": "peg",
    "2′-F": "fluoro_2",
    "LNA": "lna",
    "PS": "ps",
    "2′-OMe": "ome",
    "GalNAc": "galnac",
    "Cholesterol": "cholesterol",
}

PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def init_state() -> None:
    defaults = {
        "design_results": None,
        "auto_protein_path": None,
        "auto_protein_fingerprint": "",
        "auto_complex_path": None,
        "auto_complex_fingerprint": "",
        "manual_protein_path": None,
        "manual_protein_fingerprint": "",
        "manual_selected_residue_labels": [],
        "manual_residue_text_value": "",
        "manual_residue_keys": "",
        "design_upload_generation": 0,
        "auto_view_source_value": "complex",
        "design_strategy": "complex",
        "design_wizard_step": 0,
        "design_min_len": 14,
        "design_max_len": 40,
        "demo_loaded": False,
        "admet_results_ready": False,
        "admet_result_source": "",
        "admet_selected_labels": ["PEG", "PS", "2′-OMe", "GalNAc"],
        "latest_analysis_runs": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def _format_command(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def _patched_subprocess_environment() -> dict[str, str]:
    env = os.environ.copy()
    prefix = Path(sys.executable).resolve().parent
    conda_paths = [
        prefix,
        prefix / "Scripts",
        prefix / "Library" / "bin",
        prefix / "Library" / "usr" / "bin",
        prefix / "Library" / "mingw-w64" / "bin",
        prefix / "bin",
    ]
    env["PATH"] = os.pathsep.join([str(path) for path in conda_paths] + [env.get("PATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_command_live(command: list[str], title: str, cwd: Path | None = None) -> tuple[int, list[str]]:
    """Run a local scientific pipeline and keep raw logs available for audit."""

    status = st.status(title, expanded=True)
    progress = st.progress(0.02)
    status_line = st.empty()
    log_view = st.empty()
    lines: list[str] = []
    try:
        process = subprocess.Popen(
            [str(part) for part in command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(cwd or PROJECT_ROOT),
            env=_patched_subprocess_environment(),
            shell=False,
        )
    except Exception as exc:  # pragma: no cover - depends on host process state
        status.update(label="無法啟動分析程序", state="error", expanded=True)
        st.exception(exc)
        return 1, [str(exc)]

    assert process.stdout is not None
    for raw_line in iter(process.stdout.readline, ""):
        if not raw_line and process.poll() is not None:
            break
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith("__STEP__"):
            status_line.markdown(f"**目前階段**　{line.removeprefix('__STEP__').strip()}")
            continue
        if line.startswith("__PROGRESS__"):
            try:
                current, total = line.removeprefix("__PROGRESS__").strip().split("/", 1)
                progress.progress(min(max(float(current) / max(float(total), 1.0), 0.02), 1.0))
            except (TypeError, ValueError):
                pass
            continue
        lines.append(line)
        log_view.code("\n".join(lines[-18:]), language="text")

    return_code = int(process.wait())
    if return_code == 0:
        progress.progress(1.0)
        status.update(label=f"{title}完成", state="complete", expanded=False)
    else:
        status.update(label=f"{title}失敗（exit {return_code}）", state="error", expanded=True)
    return return_code, lines


def _ensure_results_child(path: Path) -> Path:
    root = RESULTS_ROOT.resolve()
    target = path.resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"拒絕操作非 results 子目錄：{target}")
    return target


def reset_output_directory(path: Path) -> Path:
    """Clear one exact result directory after validating its resolved scope."""

    target = _ensure_results_child(path)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_uploaded_file(uploaded_file, prefix: str) -> str | None:
    if uploaded_file is None:
        return None
    safe_name = Path(uploaded_file.name).name
    destination = TEMP_DIR / f"{prefix}_{safe_name}"
    destination.write_bytes(uploaded_file.getbuffer())
    return str(destination)


def invalidate_design_artifacts() -> None:
    """Drop outputs derived from an input contract that has just changed."""

    st.session_state["design_results"] = None
    st.session_state["admet_results_ready"] = False
    st.session_state["admet_result_source"] = ""
    st.session_state["latest_analysis_runs"] = []
    st.session_state["demo_loaded"] = False


def register_design_upload(uploaded_file, *, prefix: str, path_key: str, fingerprint_key: str) -> bool:
    """Save one upload and report whether its actual file content changed."""

    if uploaded_file is None:
        return False
    fingerprint = hashlib.sha256(uploaded_file.getbuffer()).hexdigest()
    changed = fingerprint != st.session_state.get(fingerprint_key, "")
    st.session_state[path_key] = save_uploaded_file(uploaded_file, prefix)
    st.session_state[fingerprint_key] = fingerprint
    if changed:
        invalidate_design_artifacts()
    return changed


@st.cache_data(show_spinner=False)
def _cached_structure(path: str, mtime_ns: int):
    del mtime_ns
    return load_structure(path)


@st.cache_data(show_spinner=False)
def _cached_interface(path: str, mtime_ns: int, cutoff: float):
    del mtime_ns
    return find_interface_residues(path, cutoff_angstrom=cutoff)


@st.cache_data(show_spinner=False)
def _cached_csv(path: str, mtime_ns: int) -> pd.DataFrame:
    del mtime_ns
    return pd.read_csv(path)


def read_structure(path: str | Path):
    source = Path(path)
    return _cached_structure(str(source), source.stat().st_mtime_ns)


def read_interface(path: str | Path, cutoff: float = 4.5) -> dict[str, int]:
    source = Path(path)
    return _cached_interface(str(source), source.stat().st_mtime_ns, cutoff)


def read_csv(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    return _cached_csv(str(source), source.stat().st_mtime_ns).copy()


def active_design_inputs():
    """Return the complete input set owned by the currently selected mode."""

    return resolve_design_inputs(
        st.session_state.get("design_strategy", "complex"),
        auto_protein_path=st.session_state.get("auto_protein_path"),
        auto_complex_path=st.session_state.get("auto_complex_path"),
        manual_protein_path=st.session_state.get("manual_protein_path"),
        manual_residue_keys=st.session_state.get("manual_residue_keys"),
    )


def active_design_files_exist() -> bool:
    inputs = active_design_inputs()
    if not inputs.ready or not inputs.protein_path or not Path(inputs.protein_path).is_file():
        return False
    if inputs.strategy == "complex":
        return bool(inputs.complex_path and Path(inputs.complex_path).is_file())
    return True


def _structure_file_summary(
    path: str | None,
    *,
    require_nucleic: bool = False,
    reject_nucleic: bool = False,
) -> tuple[bool, str]:
    if not path or not Path(path).exists():
        return False, "尚未提供"
    try:
        data = read_structure(path)
    except Exception as exc:
        return False, f"無法解析：{exc}"
    if not data.protein_residues:
        return False, "結構中找不到蛋白質殘基"
    if require_nucleic and not data.nucleic_residues:
        return False, "參考複合體中找不到核酸鏈"
    if reject_nucleic and data.nucleic_residues:
        return False, f"偵測到 {len(data.nucleic_residues)} 個核酸殘基；此欄位需要純蛋白結構"
    return True, f"{len(data.protein_residues)} 個蛋白殘基 · {len(data.nucleic_residues)} 個核酸殘基"


def load_spr_demo_candidates() -> pd.DataFrame:
    """Load the six final-thesis candidates with their matched model-0 structures."""

    raw = read_csv(DEMO_STRUCTURE_METRICS)
    raw = raw[raw["model_index"] == 0].copy()
    raw = attach_final_spr_evidence(raw)
    raw["sequence"] = raw["aptamer_sequence"].astype(str)
    raw["candidate_length"] = raw["aptamer_length"].astype(int)
    raw["structure_path"] = raw["cif_file"].map(
        lambda value: str(PROJECT_ROOT / Path(str(value).replace("\\", "/")))
    )
    return raw


def load_demo_case() -> None:
    if not all(path.exists() for path in (DEMO_PROTEIN, DEMO_COMPLEX, DEMO_STRUCTURE_METRICS)):
        st.error("展示案例檔案不完整。")
        return
    st.session_state["auto_protein_path"] = str(DEMO_PROTEIN)
    st.session_state["auto_complex_path"] = str(DEMO_COMPLEX)
    st.session_state["auto_protein_fingerprint"] = ""
    st.session_state["auto_complex_fingerprint"] = ""
    st.session_state["auto_view_source_value"] = "complex"
    st.session_state["_auto_view_source_widget"] = "complex"
    # Rotate uploader keys so a previously selected browser file cannot
    # overwrite the curated demo paths on the next rerun.
    st.session_state["design_upload_generation"] = int(st.session_state.get("design_upload_generation", 0)) + 1
    st.session_state["design_strategy"] = "complex"
    st.session_state["_design_strategy_widget"] = "complex"
    st.session_state["design_min_len"] = 14
    st.session_state["design_max_len"] = 40
    st.session_state["design_wizard_step"] = 0
    st.session_state["design_results"] = load_spr_demo_candidates()
    st.session_state["demo_loaded"] = True
    st.session_state["admet_results_ready"] = (
        DEMO_ADMET_ROOT / "baseline" / "organ_auc_confusion_matrix.csv"
    ).exists() and (DEMO_ADMET_ROOT / "modified" / "organ_auc_confusion_matrix.csv").exists()
    st.session_state["admet_result_source"] = "獨立 PBPK Top-10 展示 cohort（非 SPR 六候選）"


def clear_demo_case() -> None:
    st.session_state["auto_protein_path"] = None
    st.session_state["auto_complex_path"] = None
    st.session_state["auto_protein_fingerprint"] = ""
    st.session_state["auto_complex_fingerprint"] = ""
    st.session_state["design_upload_generation"] = int(st.session_state.get("design_upload_generation", 0)) + 1
    st.session_state["design_results"] = None
    st.session_state["demo_loaded"] = False
    st.session_state["admet_results_ready"] = False
    st.session_state["admet_result_source"] = ""
    st.session_state["design_wizard_step"] = 0


def render_status_strip() -> None:
    checkpoint_ready = DUAL_TOWER_CKPT.exists() and GENERATOR_CKPT.exists()
    if not checkpoint_ready:
        st.error("模型權重不完整。")
    _, action_col = st.columns([3, 1])
    with action_col:
        if st.session_state["demo_loaded"]:
            if st.button("清除展示案例", width="stretch", key="clear_demo"):
                clear_demo_case()
                st.rerun()
        else:
            if st.button("載入 Thrombin / HD22 展示案例", type="primary", width="stretch", key="load_demo"):
                load_demo_case()
                st.rerun()


def render_stepper(current: int) -> None:
    cards = []
    for index, (_, label) in enumerate(DESIGN_STEPS):
        state_class = "active" if index == current else "done" if index < current else ""
        status = "目前" if index == current else "完成" if index < current else "待設定"
        cards.append(
            f'<div class="step-card {state_class}"><div class="step-num">{index + 1:02d} · {status}</div>'
            f'<div class="step-label">{html.escape(label)}</div></div>'
        )
    st.markdown(f'<div class="step-row">{"".join(cards)}</div>', unsafe_allow_html=True)


def prepare_design_results(df: pd.DataFrame, min_len: int, max_len: int) -> pd.DataFrame:
    """Apply explicit developability gates after structure-aware ranking."""

    return filter_developable_candidates(
        df,
        min_len=min_len,
        max_len=max_len,
        gc_min=DESIGN_MIN_GC,
        gc_max=DESIGN_MAX_GC,
        max_homopolymer=DESIGN_MAX_HOMOPOLYMER,
        top_k=DESIGN_TOP_K,
    )


def compact_design_results(df: pd.DataFrame) -> pd.DataFrame:
    data = enrich_candidates(df)
    candidate_ids = data["candidate_id"] if "candidate_id" in data.columns else [f"APT-{i + 1:02d}" for i in range(len(data))]
    table = pd.DataFrame(
        {
            "排名": np.arange(1, len(data) + 1),
            "候選": candidate_ids,
            "序列": data["sequence"],
            "長度": data["length_nt"],
            "GC (%)": data["gc_percent"].round(1),
            "最長同聚物": data["max_run"],
        }
    )
    if "all_site_score" in data.columns:
        table["All-site 相容性 logit"] = pd.to_numeric(data["all_site_score"], errors="coerce").round(3)
    elif "iptm" in data.columns:
        table["ipTM"] = pd.to_numeric(data["iptm"], errors="coerce").round(2)
        table["pLDDT"] = pd.to_numeric(data["mean_atom_plddt"], errors="coerce").round(1)
        table["介面殘基對"] = pd.to_numeric(
            data["protein_dna_residue_contact_pairs_5A"], errors="coerce"
        ).astype("Int64")
        if "apparent_kd_nm" in data.columns:
            table["SPR apparent Kd (nM)"] = pd.to_numeric(data["apparent_kd_nm"], errors="coerce").round(2)
    elif "pred_kd_nm" in data.columns:
        table["預測 Kd (nM)"] = pd.to_numeric(data["pred_kd_nm"], errors="coerce").round(2)
    elif data["generation_proxy_percent"].notna().any():
        table["生成機率代理值 (%)"] = data["generation_proxy_percent"].round(1)
    if "composite_score" in data.columns:
        table["多指標優先分數"] = pd.to_numeric(data["composite_score"], errors="coerce").round(3)
    return table


def render_structure_viewer(
    path: str | None,
    *,
    mode: str,
    manual_keys: str = "",
    key_prefix: str,
    height_caption: bool = True,
    interface_cutoff: float = 4.5,
) -> None:
    section_heading("Structure", "3D 結構")
    if not path or not Path(path).exists():
        st.info("尚未載入結構。")
        return
    try:
        data = read_structure(path)
        contacts = read_interface(path, cutoff=interface_cutoff) if mode == "complex" else {}
        highlighted = set(contacts) if contacts else parse_residue_keys(manual_keys)
        control_cols = st.columns([1.2, 1, 1])
        with control_cols[0]:
            representation_id = st.segmented_control(
                "呈現方式",
                options=["backbone", "residue_cloud"],
                default="backbone",
                format_func=lambda value: "骨架" if value == "backbone" else "殘基點雲",
                key=f"{key_prefix}_representation_v2",
                label_visibility="collapsed",
            ) or "backbone"
            representation = "骨架" if representation_id == "backbone" else "殘基點雲"
        with control_cols[1]:
            mini_card("FILE", Path(path).name)
        with control_cols[2]:
            mini_card("VIEW", "Protein + nucleic" if data.nucleic_residues else "Protein")

        metrics = structure_metrics(data, highlighted)
        metric_cols = st.columns(5)
        metric_cols[0].metric("鏈", metrics["chains"])
        metric_cols[1].metric("蛋白殘基", f"{metrics['protein_residues']:,}")
        metric_cols[2].metric("核酸殘基", f"{metrics['nucleic_residues']:,}")
        metric_cols[3].metric("原子", f"{metrics['atoms']:,}")
        metric_cols[4].metric("位點殘基", metrics["highlighted"])

        figure = build_structure_figure(
            data,
            highlighted_keys=highlighted,
            contact_counts=contacts,
            representation=representation,
            show_nucleic=True,
        )
        st.plotly_chart(figure, width="stretch", config=PLOTLY_CONFIG, key=f"{key_prefix}_3d")
        if height_caption:
            site_caption = {
                "complex": f"{interface_cutoff:g} Å 介面殘基",
                "manual": "手動指定殘基",
            }.get(mode, "未標註作用位點")
            st.markdown(
                f'<div class="viewer-note"><span>蛋白 · 核酸 · {site_caption}</span></div>',
                unsafe_allow_html=True,
            )
        if contacts:
            rows = interface_table(data, contacts)
            with st.expander(f"檢視 {len(rows)} 個幾何介面殘基", expanded=False):
                chart_col, table_col = st.columns([1.25, 0.75])
                with chart_col:
                    st.plotly_chart(contact_bar(rows), width="stretch", config=PLOTLY_CONFIG, key=f"{key_prefix}_contacts")
                with table_col:
                    st.dataframe(pd.DataFrame(rows).head(15), hide_index=True, width="stretch")
    except Exception as exc:
        st.error(f"無法解析結構：{exc}")


def render_design_input(current_step: int) -> tuple[bool, bool]:
    active_id = DESIGN_STEPS[current_step][0]
    next_enabled = False
    run_clicked = False

    with st.container(border=True):
        if active_id == "target":
            section_heading(
                "Step 01",
                "定義目標蛋白與作用位點",
            )
            strategy_widget_key = "_design_strategy_widget"
            if strategy_widget_key not in st.session_state:
                st.session_state[strategy_widget_key] = st.session_state.get("design_strategy", "complex")
            strategy = st.radio(
                "位點來源",
                options=["complex", "manual"],
                format_func=lambda value: "參考複合體自動辨識" if value == "complex" else "手動指定殘基",
                horizontal=True,
                key=strategy_widget_key,
            )
            if strategy != st.session_state.get("design_strategy"):
                invalidate_design_artifacts()
                st.session_state["design_strategy"] = strategy
            generation = int(st.session_state.get("design_upload_generation", 0))
            if strategy == "complex":
                st.markdown("**01 · 純蛋白結構**")
                pure_upload = st.file_uploader(
                    "純蛋白（設計受體）",
                    type=["pdb", "cif", "mmcif"],
                    key=f"auto_protein_upload_{generation}",
                    help="此檔案提供實際設計與後續 docking 使用的蛋白座標，不應包含核酸鏈。",
                )
                register_design_upload(
                    pure_upload,
                    prefix="auto_protein",
                    path_key="auto_protein_path",
                    fingerprint_key="auto_protein_fingerprint",
                )
                pure_path = st.session_state.get("auto_protein_path")
                pure_ok, pure_summary = _structure_file_summary(pure_path, reject_nucleic=True)
                if pure_path:
                    (st.success if pure_ok else st.error)(f"{Path(pure_path).name} · {pure_summary}")

                st.markdown("**02 · 蛋白－核酸參考複合體**")
                complex_upload = st.file_uploader(
                    "參考複合體（自動辨識介面）",
                    type=["pdb", "cif", "mmcif"],
                    key=f"auto_complex_upload_{generation}",
                    help=f"系統以 {DESIGN_INTERFACE_CUTOFF_ANGSTROM:g} Å 幾何接觸辨識複合體中的蛋白介面殘基。",
                )
                register_design_upload(
                    complex_upload,
                    prefix="auto_complex",
                    path_key="auto_complex_path",
                    fingerprint_key="auto_complex_fingerprint",
                )
                complex_path = st.session_state.get("auto_complex_path")
                complex_ok, complex_summary = _structure_file_summary(complex_path, require_nucleic=True)
                contact_count = 0
                mapping_ok = False
                if complex_path:
                    try:
                        contacts = read_interface(complex_path, cutoff=DESIGN_INTERFACE_CUTOFF_ANGSTROM)
                        contact_count = len(contacts)
                        if complex_ok and contact_count:
                            st.success(
                                f"{Path(complex_path).name} · 已辨識 {contact_count} 個 "
                                f"{DESIGN_INTERFACE_CUTOFF_ANGSTROM:g} Å 蛋白介面殘基"
                            )
                        elif complex_ok:
                            st.error(
                                f"{Path(complex_path).name} · 找不到 "
                                f"{DESIGN_INTERFACE_CUTOFF_ANGSTROM:g} Å 蛋白－核酸介面"
                            )
                        else:
                            st.error(f"{Path(complex_path).name} · {complex_summary}")

                        if pure_ok and complex_ok and contact_count and pure_path:
                            interface_chains = {key.split(":", 1)[0] for key in contacts}
                            match = best_protein_chain_match(
                                read_structure(complex_path),
                                read_structure(pure_path),
                                source_chains=interface_chains,
                            )
                            mapping_ok = bool(
                                match
                                and match.identity >= DESIGN_MIN_CHAIN_IDENTITY
                                and match.source_coverage >= DESIGN_MIN_CHAIN_COVERAGE
                            )
                            if match and not mapping_ok:
                                st.error(
                                    "純蛋白與參考複合體的蛋白鏈對應不足："
                                    f"identity {match.identity * 100:.1f}%、"
                                    f"complex coverage {match.source_coverage * 100:.1f}%。"
                                )
                            elif not match:
                                st.error("無法建立參考複合體與純蛋白之間的蛋白鏈對應。")
                    except Exception as exc:
                        st.error(f"複合體介面解析失敗：{exc}")
                next_enabled = pure_ok and complex_ok and contact_count > 0 and mapping_ok
            else:
                st.markdown("**01 · 純蛋白結構**")
                manual_upload = st.file_uploader(
                    "純蛋白（殘基選取與設計受體）",
                    type=["pdb", "cif", "mmcif"],
                    key=f"manual_protein_upload_{generation}",
                    help="僅接受純蛋白結構。",
                )
                if manual_upload is not None:
                    changed = register_design_upload(
                        manual_upload,
                        prefix="manual_protein",
                        path_key="manual_protein_path",
                        fingerprint_key="manual_protein_fingerprint",
                    )
                    if changed:
                        st.session_state["manual_selected_residue_labels"] = []
                        st.session_state["manual_residue_text_value"] = ""
                        st.session_state["manual_residue_keys"] = ""
                        st.session_state.pop("_manual_selected_residues_widget", None)
                        st.session_state.pop("_manual_residue_text_widget", None)
                protein_path = st.session_state.get("manual_protein_path")
                protein_ok, protein_summary = _structure_file_summary(protein_path, reject_nucleic=True)
                if protein_path:
                    (st.success if protein_ok else st.error)(f"{Path(protein_path).name} · {protein_summary}")

                st.markdown("**02 · 指定作用殘基**")
                options: list[str] = []
                available_keys: list[str] = []
                if protein_ok and protein_path:
                    try:
                        residues = read_structure(protein_path).protein_residues
                        options = [f"{residue.key} ({residue.name})" for residue in residues]
                        available_keys = [residue.key for residue in residues]
                    except Exception:
                        options = []
                        available_keys = []
                selected_widget_key = "_manual_selected_residues_widget"
                selected_seed = [
                    label
                    for label in st.session_state.get("manual_selected_residue_labels", [])
                    if label in options
                ]
                if selected_widget_key not in st.session_state:
                    st.session_state[selected_widget_key] = selected_seed
                else:
                    st.session_state[selected_widget_key] = [
                        label for label in st.session_state[selected_widget_key] if label in options
                    ]
                selected = st.multiselect(
                    "由結構清單選取",
                    options=options,
                    placeholder="搜尋鏈、編號或胺基酸",
                    key=selected_widget_key,
                    disabled=not protein_ok,
                )
                text_widget_key = "_manual_residue_text_widget"
                if text_widget_key not in st.session_state:
                    st.session_state[text_widget_key] = st.session_state.get("manual_residue_text_value", "")
                residue_text = st.text_area(
                    "或輸入殘基代碼",
                    placeholder="H:89; H:93; H:245",
                    key=text_widget_key,
                    help="格式為 Chain:Residue number；支援 insertion code，例如 H:77A。",
                    disabled=not protein_ok,
                )
                st.session_state["manual_selected_residue_labels"] = list(selected)
                st.session_state["manual_residue_text_value"] = residue_text
                valid_keys, invalid_keys = resolve_residue_selection(selected, residue_text, available_keys)
                resolved_keys = "; ".join(valid_keys)
                if resolved_keys != st.session_state.get("manual_residue_keys", ""):
                    invalidate_design_artifacts()
                st.session_state["manual_residue_keys"] = resolved_keys
                if invalid_keys:
                    st.error(f"下列殘基不存在於此純蛋白：{'; '.join(invalid_keys)}")
                if valid_keys:
                    st.success(f"已鎖定 {len(valid_keys)} 個殘基：{'; '.join(valid_keys)}")
                elif protein_ok:
                    st.info("請指定至少 1 個殘基。")
                next_enabled = protein_ok and bool(valid_keys) and not invalid_keys

        elif active_id == "length":
            section_heading("Step 02", "設定序列設計空間")
            inputs = active_design_inputs()
            if inputs.strategy == "complex":
                locked_target = Path(inputs.complex_path).name if inputs.complex_path else "未提供"
                locked_mode = "參考複合體自動辨識"
            else:
                locked_target = inputs.residue_keys or "未指定"
                locked_mode = "手動指定殘基"
            locked_protein = Path(inputs.protein_path).name if inputs.protein_path else "未提供"
            st.caption(f"{locked_mode} · {locked_protein} · {locked_target}")
            length_cols = st.columns(2)
            with length_cols[0]:
                min_len = st.number_input(
                    "最短長度 (nt)",
                    min_value=8,
                    max_value=120,
                    value=int(st.session_state["design_min_len"]),
                    step=1,
                    key="design_min_len_widget",
                )
            with length_cols[1]:
                max_len = st.number_input(
                    "最長長度 (nt)",
                    min_value=8,
                    max_value=120,
                    value=int(st.session_state["design_max_len"]),
                    step=1,
                    key="design_max_len_widget",
                )
            st.session_state["design_min_len"] = int(min_len)
            st.session_state["design_max_len"] = int(max_len)
            length_count = max(0, int(max_len) - int(min_len) + 1)
            generated = length_count * DESIGN_PER_LENGTH
            metric_cols = st.columns(3)
            metric_cols[0].metric("長度層級", length_count)
            metric_cols[1].metric("每層生成", DESIGN_PER_LENGTH)
            metric_cols[2].metric("候選池上限", generated)
            length_ok = int(min_len) <= int(max_len)
            inputs_ok = active_design_files_exist()
            next_enabled = length_ok and inputs_ok
            if not length_ok:
                st.error("最短長度不可大於最長長度。")
            if not inputs_ok:
                st.error("目前模式的結構輸入已失效；請回到 Step 01 重新確認。")

        else:
            section_heading("Step 03", "確認設計任務")
            inputs = active_design_inputs()
            rows = [
                ("純蛋白", Path(inputs.protein_path).name if inputs.protein_path else "尚未提供"),
                ("位點來源", "參考複合體自動辨識" if inputs.strategy == "complex" else "手動指定殘基"),
                (
                    "位點內容",
                    Path(inputs.complex_path).name
                    if inputs.strategy == "complex" and inputs.complex_path
                    else inputs.residue_keys or "—",
                ),
                ("長度", f"{st.session_state['design_min_len']}–{st.session_state['design_max_len']} nt"),
            ]
            for label, value in rows:
                st.markdown(f"**{label}**　{html.escape(str(value))}")
            checkpoints_ok = DUAL_TOWER_CKPT.exists() and GENERATOR_CKPT.exists()
            run_clicked = st.button(
                "開始結構導引設計",
                type="primary",
                width="stretch",
                disabled=not checkpoints_ok or not inputs.ready or not active_design_files_exist(),
                key="run_design",
            )
            if not checkpoints_ok:
                st.error("模型權重不完整，無法執行。")

    return next_enabled, run_clicked


def run_design_pipeline() -> None:
    inputs = active_design_inputs()
    if not inputs.ready or not active_design_files_exist():
        st.error("目前模式的輸入不完整；請回到第一步重新確認。")
        return
    min_len = int(st.session_state["design_min_len"])
    max_len = int(st.session_state["design_max_len"])
    num_candidates = max(0, max_len - min_len + 1) * DESIGN_PER_LENGTH
    out_dir = reset_output_directory(RESULTS_ROOT / "ui_design")

    command = [
        sys.executable,
        "-m",
        "scripts.modeling.inference.design_pipeline",
        "--checkpoint_path",
        str(DUAL_TOWER_CKPT),
        "--generator_ckpt",
        str(GENERATOR_CKPT),
        "--pure_path",
        str(inputs.protein_path),
        "--complex_path",
        str(inputs.complex_path if inputs.strategy == "complex" else inputs.protein_path),
        "--output_dir",
        str(out_dir),
        "--candidate_mode",
        "generator_only",
        "--ranking_mode",
        "unscored",
        "--site_scope",
        "all",
        "--num_generated_candidates",
        str(num_candidates),
        "--top_k",
        str(max(DESIGN_TOP_K * 5, 50)),
        "--target_min_len",
        str(min_len),
        "--target_max_len",
        str(max_len),
        "--generator_length_step",
        "1",
        "--max_homopolymer_run",
        str(DESIGN_MAX_HOMOPOLYMER),
        "--developability_gc_min",
        str(DESIGN_MIN_GC),
        "--developability_gc_max",
        str(DESIGN_MAX_GC),
        "--seed",
        "42",
    ]
    if inputs.strategy == "manual":
        command.extend(["--residue_keys", inputs.residue_keys])

    with st.expander("可重現執行命令", expanded=False):
        st.code(_format_command(command), language="powershell")
    return_code, _ = run_command_live(command, "位點條件化序列生成")
    if return_code != 0:
        st.session_state["design_results"] = None
        st.error("設計程序未完成；已清除本次輸出，避免顯示舊結果。")
        return

    preferred = [
        out_dir / "ALL_SITES" / "ranked_candidates_all_sites.csv",
        out_dir / "ALL_SITES" / "top_candidates_all_sites.csv",
    ]
    result_path = next((path for path in preferred if path.exists()), None)
    if result_path is None:
        candidates = sorted(out_dir.glob("**/*candidates*.csv"))
        result_path = candidates[0] if candidates else None
    if result_path is None:
        st.session_state["design_results"] = None
        st.error("程序完成，但找不到候選序列表。")
        return

    raw = pd.read_csv(result_path)
    filtered = prepare_design_results(raw, min_len, max_len)
    st.session_state["design_results"] = filtered
    st.session_state["demo_loaded"] = False
    st.session_state["admet_results_ready"] = False
    if filtered.empty:
        st.warning("沒有可用候選。")
    else:
        st.success(f"設計完成 · {len(filtered)} 條候選")


def render_candidate_results() -> None:
    df = st.session_state.get("design_results")
    if df is None or len(df) == 0 or "sequence" not in df.columns:
        return
    section_heading(
        "Candidate landscape",
        "候選序列",
    )
    data = enrich_candidates(df)
    metrics = st.columns(4)
    metrics[0].metric("候選數", len(data))
    metrics[1].metric("序列唯一率", f"{data['sequence'].nunique() / max(len(data), 1) * 100:.0f}%")
    metrics[2].metric("中位長度", f"{data['length_nt'].median():.0f} nt")
    metrics[3].metric("中位 GC", f"{data['gc_percent'].median():.1f}%")

    if st.session_state.get("demo_loaded"):
        funnel = st.columns(4)
        for col, (label, value) in zip(
            funnel,
            [("正式 SPR cohort", "6"), ("結構模型", "5 × 6"), ("實驗標的", "Thrombin"), ("證據層級", "Apparent Kᴅ")],
        ):
            with col:
                mini_card(label, value)

    table_tab, landscape_tab, sequence_tab = st.tabs(["候選表", "設計空間", "序列圖譜"])
    with table_tab:
        display = compact_design_results(df)
        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
            column_config={
                "序列": st.column_config.TextColumn("序列", width="large"),
                "GC (%)": st.column_config.ProgressColumn("GC (%)", min_value=0, max_value=100, format="%.1f%%"),
                "多指標優先分數": st.column_config.ProgressColumn(
                    "多指標優先分數", min_value=0, max_value=1, format="%.3f"
                ),
            },
        )
        st.download_button(
            "下載目前候選 CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="aptagen3d_candidates.csv",
            mime="text/csv",
            width="stretch",
        )
    with landscape_tab:
        left, right = st.columns(2)
        with left:
            if {"apparent_kd_nm", "protein_dna_buried_sasa_A2", "iptm"}.issubset(df.columns):
                st.plotly_chart(structure_vs_spr_figure(df), width="stretch", config=PLOTLY_CONFIG, key="structure_spr")
            else:
                st.plotly_chart(candidate_landscape(df), width="stretch", config=PLOTLY_CONFIG, key="candidate_landscape")
        with right:
            st.plotly_chart(base_composition_figure(df), width="stretch", config=PLOTLY_CONFIG, key="candidate_bases")
    with sequence_tab:
        st.plotly_chart(sequence_matrix_figure(df), width="stretch", config=PLOTLY_CONFIG, key="candidate_matrix")


def render_design_tab() -> None:
    section_heading(
        "Stage 01 · Design",
        "結構導引的適體設計",
    )
    current = min(max(int(st.session_state["design_wizard_step"]), 0), len(DESIGN_STEPS) - 1)
    render_stepper(current)
    control_col, viewer_col = st.columns([0.82, 1.35], gap="large")
    with control_col:
        next_enabled, run_clicked = render_design_input(current)
        nav = st.columns(2)
        with nav[0]:
            if st.button("← 上一步", width="stretch", disabled=current == 0, key="design_previous"):
                st.session_state["design_wizard_step"] = current - 1
                st.rerun()
        with nav[1]:
            if current < len(DESIGN_STEPS) - 1:
                if st.button("下一步 →", type="primary", width="stretch", disabled=not next_enabled, key="design_next"):
                    st.session_state["design_wizard_step"] = current + 1
                    st.rerun()
    with viewer_col:
        inputs = active_design_inputs()
        viewer_path = inputs.protein_path
        viewer_mode = "manual" if inputs.strategy == "manual" else "protein"
        viewer_key = f"design_structure_{inputs.strategy}"
        if inputs.strategy == "complex":
            view_options = []
            if inputs.complex_path:
                view_options.append("complex")
            if inputs.protein_path:
                view_options.append("protein")
            if len(view_options) > 1:
                source_widget_key = "_auto_view_source_widget"
                stable_source = st.session_state.get("auto_view_source_value", "complex")
                if stable_source not in view_options:
                    stable_source = view_options[0]
                if st.session_state.get(source_widget_key) not in view_options:
                    st.session_state[source_widget_key] = stable_source
                view_source = st.segmented_control(
                    "3D 顯示來源",
                    options=view_options,
                    format_func=lambda value: "參考複合體" if value == "complex" else "純蛋白",
                    key=source_widget_key,
                ) or view_options[0]
                st.session_state["auto_view_source_value"] = view_source
            else:
                view_source = view_options[0] if view_options else ""
                if view_source:
                    st.session_state["auto_view_source_value"] = view_source
            if view_source == "complex":
                viewer_path = inputs.complex_path
                viewer_mode = "complex"
                viewer_key += "_complex"
            else:
                viewer_key += "_protein"
        render_structure_viewer(
            viewer_path,
            mode=viewer_mode,
            manual_keys=inputs.residue_keys if inputs.strategy == "manual" else "",
            key_prefix=viewer_key,
            interface_cutoff=DESIGN_INTERFACE_CUTOFF_ANGSTROM,
        )
    if run_clicked:
        run_design_pipeline()
    st.divider()
    render_candidate_results()


def _admet_paths() -> tuple[Path, Path]:
    root = RESULTS_ROOT / "ui_admet"
    return root / "baseline", root / "modified"


def run_admet_simulation(selected_labels: list[str]) -> None:
    df = st.session_state.get("design_results")
    if df is None or len(df) == 0:
        st.error("請先完成設計或載入展示案例。")
        return
    baseline_out, modified_out = _admet_paths()
    reset_output_directory(baseline_out)
    reset_output_directory(modified_out)

    input_df = df.head(15).copy().reset_index(drop=True)
    input_df["sequence_id"] = [f"APT_{index:02d}" for index in range(len(input_df))]
    selected_ids = {ADMET_MODIFICATIONS[label] for label in selected_labels}
    baseline = input_df.copy()
    modified = input_df.copy()
    for modification in ADMET_MODIFICATIONS.values():
        baseline[modification] = "no"
        modified[modification] = "yes" if modification in selected_ids else "no"
    baseline_input = TEMP_DIR / "admet_baseline_input.csv"
    modified_input = TEMP_DIR / "admet_modified_input.csv"
    baseline.to_csv(baseline_input, index=False)
    modified.to_csv(modified_input, index=False)

    def command(input_path: Path, output_path: Path) -> list[str]:
        return [
            sys.executable,
            "aptamerpk.py",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--dose",
            str(ADMET_FIXED_DOSE_MG),
            "--t_max",
            str(ADMET_FIXED_T_MAX_H),
        ]

    baseline_cmd = command(baseline_input, baseline_out)
    modified_cmd = command(modified_input, modified_out)
    with st.expander("可重現執行命令", expanded=False):
        st.code(_format_command(baseline_cmd), language="powershell")
        st.code(_format_command(modified_cmd), language="powershell")
    baseline_code, _ = run_command_live(baseline_cmd, "Baseline PBPK 模擬", cwd=PROJECT_ROOT / "07_validation/admet")
    if baseline_code != 0:
        st.session_state["admet_results_ready"] = False
        st.error("Baseline 未完成，已停止比較並保留錯誤日誌。")
        return
    modified_code, _ = run_command_live(modified_cmd, "修飾後 PBPK 模擬", cwd=PROJECT_ROOT / "07_validation/admet")
    st.session_state["admet_results_ready"] = modified_code == 0
    if modified_code == 0:
        st.session_state["admet_result_source"] = "目前候選的 paired PBPK 模擬"
        st.success("PBPK 比較完成。")
    else:
        st.error("修飾後模擬未完成；不顯示不成對結果。")


def render_admet_results() -> None:
    baseline_out, modified_out = _admet_paths()
    baseline_path = baseline_out / "organ_auc_confusion_matrix.csv"
    modified_path = modified_out / "organ_auc_confusion_matrix.csv"
    if not st.session_state.get("admet_results_ready") or not baseline_path.exists() or not modified_path.exists():
        with st.container(border=True):
            st.info("尚無 PBPK 結果。")
        return
    baseline = read_csv(baseline_path)
    modified = read_csv(modified_path)
    source = st.session_state.get("admet_result_source", "")
    if source:
        st.info(f"資料來源：{source}")
    z_range = shared_auc_log_range(baseline, modified)
    heat_col_a, heat_col_b = st.columns(2)
    with heat_col_a:
        st.plotly_chart(
            auc_heatmap(baseline, "Baseline · 無修飾", z_range=z_range),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="baseline_auc",
        )
    with heat_col_b:
        st.plotly_chart(
            auc_heatmap(modified, "Modified · 目前策略", z_range=z_range),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="modified_auc",
        )
    delta_col, organ_col = st.columns([1.2, 0.8])
    with delta_col:
        section_heading("Paired change", "序列 × 器官 fold-change")
        st.plotly_chart(
            auc_fold_change_heatmap(baseline, modified),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="auc_delta",
        )
    with organ_col:
        section_heading("Organ summary", "器官平均變化")
        st.plotly_chart(
            organ_fold_change_bar(baseline, modified),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="organ_delta",
        )
    ranking_path = modified_out / "ranked_candidates.csv"
    if ranking_path.exists():
        ranking = read_csv(ranking_path)
        visible = [
            column
            for column in [
                "rank",
                "seq_id",
                "modifications",
                "target_auc_suv_h",
                "kidney_auc_suv_h",
                "liver_auc_suv_h",
                "tumor_auc_suv_h",
                "composite_score",
            ]
            if column in ranking.columns
        ]
        with st.expander("查看 PBPK 候選排序與 raw output", expanded=False):
            st.dataframe(ranking[visible], hide_index=True, width="stretch")


def render_admet_tab() -> None:
    section_heading(
        "Stage 02 · PK / ADMET",
        "化學修飾與全器官分布",
    )
    with st.container(border=True):
        section_heading("Simulation", "修飾策略")
        selected = st.multiselect(
            "化學修飾",
            options=list(ADMET_MODIFICATIONS),
            default=st.session_state.get("admet_selected_labels", []),
            key="admet_modification_widget",
        )
        st.session_state["admet_selected_labels"] = selected
        fixed = st.columns(3)
        fixed[0].metric("劑量", f"{ADMET_FIXED_DOSE_MG:g} mg")
        fixed[1].metric("時間窗", f"{ADMET_FIXED_T_MAX_H:g} h")
        candidate_count = 0 if st.session_state.get("design_results") is None else len(st.session_state["design_results"])
        fixed[2].metric("候選", candidate_count)
        simulate = st.button(
            "執行 paired PBPK 模擬",
            type="primary",
            width="stretch",
            disabled=candidate_count == 0 or len(selected) == 0,
            key="run_admet",
        )
    if simulate:
        run_admet_simulation(selected)
    st.divider()
    render_admet_results()


def _validation_display_table(df: pd.DataFrame) -> pd.DataFrame:
    data = enrich_candidates(df)
    return pd.DataFrame(
        {
            "選取": False,
            "候選": data["candidate_id"],
            "Sequence": data["sequence"],
            "長度": data["length_nt"],
            "GC (%)": data["gc_percent"].round(1),
        }
    )


def render_analysis_result(out_dir: Path, stats: dict, sequence: str, key_prefix: str) -> None:
    section_heading("Simulation", f"{key_prefix} 結果")
    st.code(sequence, language="text")
    metrics = st.columns(5)
    metrics[0].metric("穩定性代理", f"{float(stats.get('stability_score', 0)) * 100:.1f}%")
    metrics[1].metric("能量差代理", f"{float(stats.get('binding_energy_kcal', 0)):.2f}", "kcal/mol")
    metrics[2].metric("H-bond-like", int(stats.get("hbond_count", 0)))
    metrics[3].metric("原子接觸", int(stats.get("contacts", 0)))
    metrics[4].metric("最短介面", f"{float(stats.get('min_interface_distance_angstrom', 0)):.2f} Å")

    pose_path = out_dir / "complex_md_final.pdb"
    if pose_path.exists():
        snapshot_path = out_dir / "viewer_final_snapshot.pdb"
        try:
            if not snapshot_path.exists() or snapshot_path.stat().st_mtime_ns < pose_path.stat().st_mtime_ns:
                extract_last_pdb_model(pose_path, snapshot_path)
            render_structure_viewer(str(snapshot_path), mode="complex", key_prefix=f"analysis_{key_prefix}", height_caption=False)
        except Exception as exc:
            st.warning(f"模擬已完成，但最終構形無法顯示：{exc}")
    contacts = stats.get("top_contact_residues", [])
    if contacts:
        chart_col, pair_col = st.columns([1, 1])
        with chart_col:
            st.plotly_chart(contact_bar(contacts), width="stretch", config=PLOTLY_CONFIG, key=f"{key_prefix}_contact_chart")
        with pair_col:
            pairs = pd.DataFrame(stats.get("contact_residue_pairs", [])).head(15)
            if not pairs.empty:
                st.dataframe(pairs, hide_index=True, width="stretch")
    if stats.get("truncated_by_time_budget"):
        st.warning("已達執行時間上限。")


def run_selected_analyses(selected: pd.DataFrame, step_count: int, salt: float) -> None:
    inputs = active_design_inputs()
    protein_path = inputs.protein_path
    if not protein_path or not Path(protein_path).exists():
        st.error("找不到目標蛋白；請回到設計頁上傳結構。")
        return
    latest_runs: list[str] = []
    for display_index, (_, row) in enumerate(selected.iterrows(), start=1):
        candidate_index = int(row["_source_index"])
        out_dir = reset_output_directory(RESULTS_ROOT / "ui_analysis" / f"cand_{candidate_index}")
        command = [
            sys.executable,
            "07_validation/docking/parameterized_docking.py",
            "--receptor",
            str(protein_path),
            "--sequence",
            str(row["Sequence"]),
            "--output_dir",
            str(out_dir),
            "--tether_mode",
            "none",
            "--steps",
            str(step_count),
            "--salt_molar",
            str(salt),
            "--time_budget_seconds",
            "260",
            "--pose_candidates",
            "96",
        ]
        if inputs.strategy == "complex" and inputs.complex_path:
            command.extend(["--site_complex", str(inputs.complex_path)])
        elif inputs.strategy == "manual" and inputs.residue_keys:
            command.extend(["--residue_keys", inputs.residue_keys])
        with st.expander(f"{row['候選']} 可重現命令", expanded=False):
            st.code(_format_command(command), language="powershell")
        return_code, _ = run_command_live(command, f"{row['候選']} 結合穩定性分析")
        stats_path = out_dir / "sim_stats.json"
        if return_code != 0 or not stats_path.exists():
            st.error(f"{row['候選']} 未產生有效結果；已清除舊輸出。")
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        render_analysis_result(out_dir, stats, str(row["Sequence"]), f"Candidate {display_index}")
        latest_runs.append(str(out_dir))
    st.session_state["latest_analysis_runs"] = latest_runs


def render_demo_validation() -> None:
    df = st.session_state.get("design_results")
    if (
        not st.session_state.get("demo_loaded")
        or df is None
        or not {"candidate_id", "structure_path", "apparent_kd_nm"}.issubset(df.columns)
    ):
        return
    st.divider()
    section_heading(
        "Reference comparison",
        "展示案例 · 六候選結構與 SPR",
    )
    candidate_ids = df["candidate_id"].astype(str).tolist()
    default_index = candidate_ids.index("E2-1") if "E2-1" in candidate_ids else 0
    selected_id = st.selectbox(
        "選擇候選結構",
        options=candidate_ids,
        index=default_index,
        format_func=lambda candidate: (
            f"{candidate} · apparent Kd "
            f"{float(df.loc[df['candidate_id'].astype(str) == candidate, 'apparent_kd_nm'].iloc[0]):.2f} nM"
        ),
        key="demo_structure_candidate",
    )
    row = df.loc[df["candidate_id"].astype(str) == selected_id].iloc[0]
    sequence = str(row["sequence"])
    metric_cols = st.columns(6)
    for col, (label, value) in zip(
        metric_cols,
        [
            ("SPR apparent Kd", f"{float(row['apparent_kd_nm']):.2f} nM"),
            ("ipTM", f"{float(row['iptm']):.2f}"),
            ("mean pLDDT", f"{float(row['mean_atom_plddt']):.2f}"),
            ("5 Å 殘基對", f"{int(row['protein_dna_residue_contact_pairs_5A'])}"),
            ("H-bond 原子對", f"{int(row['protein_dna_potential_hbond_atom_pairs_3.5A'])}"),
            ("Buried SASA", f"{float(row['protein_dna_buried_sasa_A2']):.2f} Å²"),
        ],
    ):
        col.metric(label, value)
    st.code(sequence, language="text")
    structure_path = Path(str(row["structure_path"]))
    if structure_path.exists():
        render_structure_viewer(
            str(structure_path),
            mode="complex",
            key_prefix=f"demo_predicted_{selected_id.replace('-', '_')}",
        )
    minimum_distance = float(row["protein_dna_min_distance_A"])
    st.error(
        f"幾何 QC：{selected_id} 最短距離 {minimum_distance:.3f} Å；疑似 atomic overlap。"
    )


def render_analysis_tab() -> None:
    section_heading(
        "Stage 03 · Binding stability",
        "結合構形與穩定性檢查",
    )
    df = st.session_state.get("design_results")
    if df is None or len(df) == 0 or "sequence" not in df.columns:
        st.info("請先完成設計或載入 Thrombin / HD22 展示案例。")
        return
    selector = _validation_display_table(df)
    selector["_source_index"] = np.arange(len(selector))
    edited = st.data_editor(
        selector,
        hide_index=True,
        width="stretch",
        disabled=["候選", "Sequence", "長度", "GC (%)", "_source_index"],
        column_config={
            "選取": st.column_config.CheckboxColumn("選取", help="建議一次分析 1–2 條"),
            "Sequence": st.column_config.TextColumn("Sequence", width="large"),
            "GC (%)": st.column_config.ProgressColumn("GC (%)", min_value=0, max_value=100, format="%.1f%%"),
            "_source_index": None,
        },
        key="analysis_selector",
    )
    selected = edited[edited["選取"]].copy()
    settings_col, summary_col = st.columns([1, 1], gap="large")
    with settings_col:
        with st.container(border=True):
            section_heading("Simulation", "模擬設定")
            level = st.segmented_control(
                "取樣等級",
                options=["快速", "標準", "精細"],
                default="快速",
                key="analysis_level",
            ) or "快速"
            salt = st.select_slider(
                "鹽濃度",
                options=[round(value * 0.05, 2) for value in range(0, 11)],
                value=0.15,
                format_func=lambda value: f"{value:.2f} M",
                key="analysis_salt",
            )
    with summary_col:
        with st.container(border=True):
            section_heading("Run", "本次分析")
            cards = st.columns(3)
            cards[0].metric("已選", len(selected))
            cards[1].metric("取樣", level)
            cards[2].metric("鹽濃度", f"{salt:.2f} M")
    steps = {"快速": 50_000, "標準": 100_000, "精細": 250_000}[level]
    run_clicked = st.button(
        "開始結合穩定性分析",
        type="primary",
        width="stretch",
        disabled=selected.empty or len(selected) > 3,
        key="run_analysis",
    )
    if len(selected) > 3:
        st.warning("為維持展場回應速度，一次最多分析 3 條候選。")
    if run_clicked:
        run_selected_analyses(selected, steps, float(salt))
    render_demo_validation()


if st.query_params.get("demo") == "1" and not st.session_state.get("demo_loaded"):
    load_demo_case()


hero()
render_status_strip()
st.write("")

tabs = st.tabs(["01　結構導引設計", "02　PK / ADMET", "03　結合穩定性"])
with tabs[0]:
    render_design_tab()
with tabs[1]:
    render_admet_tab()
with tabs[2]:
    render_analysis_tab()

st.markdown(
    "<div style='text-align:center;color:#83939a;font-size:.72rem;margin-top:2.5rem'>"
    "Research use only"
    "</div>",
    unsafe_allow_html=True,
)
