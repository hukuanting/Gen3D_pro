"""Render the standalone Traditional Chinese research report from frozen evidence."""
from __future__ import annotations

import json
from math import log10
import platform
import sys
from pathlib import Path

import jinja2

from .bibliography import HERE
from .inventory import sha
from .study import analyze

DOCS = HERE.parents[1] / "docs"
HTML = DOCS / "measured-evidence.html"
TEMPLATE = HERE / "report.html.j2"

FORMS = {
    "single": "單一中心值，量綱與單位明確",
    "interval": "區間",
    "lower_bound": "下限（大於某值）",
    "upper_bound": "上限（小於某值）",
    "two_methods": "兩方法，兩個值均附單位",
    "two_methods_unit_absent": "兩方法，資料庫文字未列單位",
    "two_contexts_or_components": "雙情境、物種或結合成分",
    "pooled_values": "混合樣本的兩個讀值",
    "biphasic_single_component": "雙相結合只列一個值",
    "missing_unit": "缺濃度單位或附無法解析的註記",
    "ambiguous_notation": "符號或單位含糊",
    "dimension_incompatible": "量綱不符",
    "labelled_ka": "標為 Ka",
    "mixed_computational_experimental": "計算與實測混列",
    "no_estimate": "未報告、不適用或待定",
    "other_endpoint": "其他終點，如 IC₅₀ 或 Ki",
    "qualitative": "僅定性敘述或概數",
}
VERDICTS = {
    "text_centre": "文字欄換算值吻合",
    "numeric_column": "數值欄吻合",
    "neither_in_paper_set": "兩欄均未對上",
    "numeric_in_range_only": "數值欄落在原文範圍",
    "order_only": "僅量級",
    "not_unique": "非唯一",
    "no_conclusion": "未決",
    "unresolved": "未決",
}
SCOPE = {"Abstract": "摘要", "Abstract + Results": "摘要與結果段",
         "Abstract + Table 1": "摘要與表 1", "Abstract + Table 2": "摘要與表 2"}
ROLES = {"cross_reference_no_affinity_column": "對照工作表，無親和力欄",
         "paired_fields": "唯一具有文字與統一數值雙欄的主分析表",
         "single_field": "單一 Kd 欄，單獨統計",
         "no_dedicated_kd_column": "無獨立 Kd 欄"}
PUBMED = "https://pubmed.ncbi.nlm.nih.gov/{}/"


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def pct(n, d):
    return format(100 * n / d, ".2f") + "%"


def axis(factor):
    return round(100 * log10(factor) / log10(32), 4)


def render() -> str:
    r, refs, reviews = load("results.json"), load("primary.json"), load("discrepancies.json")
    if r != analyze() or sha(HERE / "results.json") != load("run.json")["results_sha256"]:
        raise ValueError("Recompute the numerical report first")
    u = r["utexas"]
    if set(FORMS) != set(u["forms"]):
        raise ValueError("Unlabelled observation type")
    p = r["published"]
    a = u["sensitivity"]["by_publication"]
    outside = u["by_conversion"]
    overlap = a["within_publication_10x"]
    groups = [
        ("人類 thrombin · DNA", "APCE 與 FA", "Hill Kₐ", p["thrombin_readout"]["paired"], refs["thrombin_readout"]["url"]),
        ("細胞 · RNA", "比色法與流式細胞術", "表觀 Kd", p["cell_rna"]["target_pairs"], refs["cell_rna"]["primary_pdf"]),
        ("螢光蛋白 · nanobody", "BLI 與 ITC", "Kd", p["nanobody"]["pairs"], refs["nanobody"]["url"]),
    ]
    rate_rows = [(key, population["unit_factor_not_1"], population["unit_factor_1"])
                 for key, population in [("主表全部可比紀錄", outside), ("同篇內有兩類單位", overlap)]]
    review = []
    for entry in sorted(u["discrepancy_papers"]["review"], key=lambda entry: int(entry["pmid"])):
        key = entry["pmid"]
        desc = reviews["publications"][key]
        counts = entry["evidence"]
        status = ("exact" if "text_centre" in counts or "numeric_column" in counts else
                  "range" if "numeric_in_range_only" in counts or "order_only" in counts else "open")
        review.append({"id": key, "scope": SCOPE[desc["scope"]], "note": desc["note"],
                       "status": status, "url": desc.get("url", PUBMED.format(key)),
                       "evidence": "、".join(f"{VERDICTS[k]} {v} 筆" for k, v in counts.items())})
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(HERE), autoescape=True,
                             undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    return env.get_template(TEMPLATE.name).render(
        r=r, refs=refs, u=u, p=p, a=a, t=r["thrombin"], h=r["thrombin"]["human_only"],
        b=r["bibliography"], g=groups, overlap=overlap, rates=rate_rows,
        pct=pct, axis=axis, pm=PUBMED.format, label=FORMS, review=review,
        roles=ROLES, run=load("run.json"), version=jinja2.__version__,
    ).rstrip() + "\n"


def main() -> None:
    report = render()
    if sys.argv[1:] == ["--check"]:
        if HTML.read_text(encoding="utf-8") != report:
            raise SystemExit("Stored report differs")
        print("Verified report and numerical dependencies.")
        return
    if sys.argv[1:]:
        raise SystemExit("Expected no arguments or --check")
    HTML.write_text(report, encoding="utf-8", newline="\n")
    checks = {"python": platform.python_version(), "jinja2": jinja2.__version__,
              "hashes": {x.name: sha(x) for x in (Path(__file__), TEMPLATE, HTML, HERE / "run.json")}}
    (HERE / "render.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Created", HTML.name, sha(HTML))


if __name__ == "__main__":
    main()
