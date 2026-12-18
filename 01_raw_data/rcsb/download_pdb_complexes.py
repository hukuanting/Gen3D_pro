#!/usr/bin/env python3
"""Download Protein-Protein / Protein-RNA / Protein-DNA complexes from RCSB PDB.

Pipeline: RCSB Search API v2 (select PDB IDs by polymer composition)
          -> files.rcsb.org (download structure files, resumable, parallel)
          -> manifest CSV per category.

Needs only the standard library, plus tomli on Python 3.10.

Categories (by polymer-entity composition of the entry):
  protein_dna      : >=1 protein entity, >=1 DNA entity, 0 RNA entity
  protein_rna      : >=1 protein entity, >=1 RNA entity, 0 DNA entity
  protein_dna_rna  : >=1 protein, >=1 DNA and >=1 RNA entity (ternary complexes)
  protein_protein  : >=2 protein entities (hetero-complex), no DNA/RNA
                     (--include-homo also keeps single-entity multi-chain
                      homo-oligomers)

Examples:
  python download_pdb_complexes.py --types all --list-only
  python download_pdb_complexes.py --types protein_rna protein_dna --max-resolution 3.5
  python download_pdb_complexes.py --types protein_protein --limit 200 --format cif
"""
import argparse
import csv
import gzip
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.archive.config import load_config  # noqa: E402

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
FILE_URL = "https://files.rcsb.org/download/{pdb_id}.{ext}"
PAGE = 10000  # max rows per Search API request
UA = "complex-downloader/1.0"

def _make_ssl_context():
    """Default context + Windows system cert store (fixes corporate/AV TLS interception)."""
    try:
        import truststore  # optional: pip install truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    ctx = ssl.create_default_context()
    if sys.platform == "win32":
        for store in ("ROOT", "CA"):
            try:
                for cert, enc, _ in ssl.enum_certificates(store):
                    if enc == "x509_asn":
                        try:
                            ctx.load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(cert))
                        except ssl.SSLError:
                            pass
            except OSError:
                pass
    return ctx


_CTX = _make_ssl_context()
urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPSHandler(context=_CTX)))

EXT = {"cif": "cif.gz", "pdb": "pdb.gz", "bcif": "bcif.gz"}


def _num(attr, op, value):
    return {
        "type": "terminal",
        "service": "text",
        "parameters": {"attribute": attr, "operator": op, "value": value},
    }


def build_query(category, max_res, methods, include_homo, released_before):
    P = "rcsb_entry_info.polymer_entity_count_protein"
    D = "rcsb_entry_info.polymer_entity_count_DNA"
    R = "rcsb_entry_info.polymer_entity_count_RNA"
    nodes = []
    if category == "protein_dna":
        nodes += [_num(P, "greater_or_equal", 1), _num(D, "greater_or_equal", 1), _num(R, "equals", 0)]
    elif category == "protein_dna_rna":
        nodes += [_num(P, "greater_or_equal", 1), _num(D, "greater_or_equal", 1), _num(R, "greater_or_equal", 1)]
    elif category == "protein_rna":
        nodes += [_num(P, "greater_or_equal", 1), _num(R, "greater_or_equal", 1), _num(D, "equals", 0)]
    elif category == "protein_protein":
        nodes += [_num(D, "equals", 0), _num(R, "equals", 0)]
        if include_homo:
            nodes.append(_num("rcsb_entry_info.deposited_polymer_entity_instance_count", "greater_or_equal", 2))
            nodes.append(_num(P, "greater_or_equal", 1))
        else:
            nodes.append(_num(P, "greater_or_equal", 2))
    else:
        raise ValueError(category)

    if max_res is not None:
        nodes.append(_num("rcsb_entry_info.resolution_combined", "less_or_equal", max_res))
    if methods:
        nodes.append(_num("exptl.method", "in", methods))
    if released_before:
        nodes.append(_num("rcsb_accession_info.initial_release_date", "less_or_equal", released_before))

    return {
        "type": "group",
        "logical_operator": "and",
        "nodes": nodes,
    }


def http_json(url, payload, retries=5):
    data = json.dumps(payload).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json", "User-Agent": UA}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 204:
                    return {"result_set": [], "total_count": 0}
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def search_ids(category, args):
    query = build_query(category, args.max_resolution, args.methods, args.include_homo, args.released_before)
    ids, start = [], 0
    while True:
        payload = {
            "query": query,
            "return_type": "entry",
            "request_options": {
                "paginate": {"start": start, "rows": PAGE},
                "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "asc"}],
                "results_content_type": ["experimental"],
            },
        }
        res = http_json(SEARCH_URL, payload)
        batch = [h["identifier"] for h in res.get("result_set", [])]
        ids += batch
        total = res.get("total_count", 0)
        print(f"  [{category}] fetched {len(ids)}/{total} IDs", flush=True)
        if not batch or len(ids) >= total:
            break
        start += PAGE
    return ids


def download_one(pdb_id, out_dir, ext, retries=4):
    dest = out_dir / f"{pdb_id}.{ext}"
    if dest.exists() and dest.stat().st_size > 0:
        return pdb_id, "skipped", dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = FILE_URL.format(pdb_id=pdb_id, ext=ext)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            if ext.endswith(".gz"):  # integrity check
                with gzip.open(tmp, "rb") as g:
                    while g.read(1 << 20):
                        pass
            tmp.replace(dest)
            return pdb_id, "ok", dest.stat().st_size
        except urllib.error.HTTPError as e:
            if e.code == 404:  # e.g. no .pdb format for large entries
                tmp.unlink(missing_ok=True)
                return pdb_id, "not_found", 0
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, OSError, EOFError) as e:
            err = str(e)
        time.sleep(2 ** attempt)
    tmp.unlink(missing_ok=True)
    return pdb_id, f"failed: {err}", 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--types", nargs="+", default=["all"],
                    choices=["all", "protein_protein", "protein_rna", "protein_dna", "protein_dna_rna"])
    ap.add_argument("--out", default=str(load_config().archive_root),
                    help="output root directory (default: archive_root in configs/archive.toml)")
    ap.add_argument("--format", choices=list(EXT), default="cif", help="structure file format (default cif)")
    ap.add_argument("--max-resolution", type=float, default=None, help="e.g. 3.5 (Å); NMR entries have none and are dropped")
    ap.add_argument("--methods", nargs="+", default=None,
                    help='e.g. "X-RAY DIFFRACTION" "ELECTRON MICROSCOPY" "SOLUTION NMR"')
    ap.add_argument("--include-homo", action="store_true", help="protein_protein: also keep homo-oligomers")
    ap.add_argument("--released-before", default=None, help="YYYY-MM-DD cutoff (reproducible snapshots)")
    ap.add_argument("--limit", type=int, default=None, help="max entries per category (for testing)")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads (be polite; <=16)")
    ap.add_argument("--list-only", action="store_true", help="only write ID lists, do not download")
    args = ap.parse_args()

    cats = ["protein_protein", "protein_rna", "protein_dna", "protein_dna_rna"] if "all" in args.types else args.types
    root = Path(args.out)
    ext = EXT[args.format]

    for cat in cats:
        print(f"== {cat} ==")
        ids = search_ids(cat, args)
        if args.limit:
            ids = ids[: args.limit]
        out_dir = root / cat
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ids.txt").write_text("\n".join(ids) + "\n")
        print(f"  {len(ids)} entries -> {out_dir / 'ids.txt'}")
        if args.list_only or not ids:
            continue

        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(download_one, i, out_dir, ext) for i in ids]
            for n, fut in enumerate(as_completed(futs), 1):
                results.append(fut.result())
                if n % 100 == 0 or n == len(ids):
                    print(f"  downloaded {n}/{len(ids)}", flush=True)

        with open(out_dir / "manifest.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pdb_id", "status", "bytes"])
            w.writerows(sorted(results))
        bad = [r for r in results if r[1].startswith(("failed", "not_found"))]
        print(f"  done: {len(results) - len(bad)} ok/skipped, {len(bad)} problems (see manifest.csv)")


if __name__ == "__main__":
    sys.exit(main())
