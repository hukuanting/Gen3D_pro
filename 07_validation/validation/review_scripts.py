"""Static inventory. Run from repository root, without importing audited scripts."""
import ast
from pathlib import Path

ROOTS = ("02_data_processing", "04_model_training", "06_inference/inference",
         "06_inference/inference_data", "07_validation", "08_application",
         "09_publication/paper", "09_publication/thesis_assets", "tests", "experiments")


def inspect_file(p):
    source = p.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    funcs = [x for x in nodes if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))]
    longest = max(funcs, key=lambda f: f.end_lineno-f.lineno, default=None)
    notes = {}
    for n in nodes:
        flag = None
        if isinstance(n, ast.ExceptHandler) and (not n.type or ast.unparse(n.type) == "Exception"):
            if all(isinstance(x, (ast.Pass, ast.Continue)) for x in n.body):
                flag = "靜默略過例外"
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            if name.endswith(".iterrows"):
                flag = "逐列迴圈"
            elif name.endswith((".sample", "random_split", "train_test_split")):
                flag = "抽樣或切分"
            elif name.endswith((".unlink", ".rmtree", "os.remove")):
                flag = "刪除操作"
            elif name == "torch.load" and not any(k.arg=="weights_only" for k in n.keywords):
                flag = "未指定權重載入模式"
        if flag:
            notes.setdefault(flag, []).append(n.lineno)
    detail = "；".join(f"{tag} L{','.join(map(str, sorted(nums)))}" for tag,nums in notes.items())
    main = f"{longest.name} L{longest.lineno}–{longest.end_lineno}" if longest else "—"
    return f"| `{p.as_posix()}` | {len(source.splitlines())} | {main} | {detail or '—'} |"


def main():
    files = [Path("scripts.py")]
    for root in ROOTS:
        files.extend(sorted(p for p in Path(root).rglob("*.py") if
                            not set(p.parts) & {"temp_ui_uploads", "__pycache__", "outputs", "results"}))
    rows = [inspect_file(p) for p in files]
    print(len(files), "files")
    Path("docs/script-review.md").write_text(
        f"# Python 逐檔靜態清單（{len(rows)} 檔）\n\n"
        "行號指向待查位置。命中規則不等於有錯，空白也不代表通過科學審查。排除第三方工具、環境、上傳及輸出。\n\n"
        "| 檔案 | 行數 | 最長函式 | 複查項目 |\n|---|---:|---|---|\n"+
        "\n".join(rows)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
