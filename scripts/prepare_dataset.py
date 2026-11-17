"""Build a new, versioned training dataset without overwriting A-D inputs.

    python scripts/prepare_dataset.py --raw-root /data/castus_raw
    python scripts/prepare_dataset.py --raw-root /data/castus_raw --skip-download

Steps: optionally download -> import and validate -> retain eligible frozen assignments -> merge/split -> YOLO export.
Output: datasets/mapping_v2/ by default. BePLi images require an explicit manual completeness-audit CSV.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
PY = sys.executable


def run(*args: str) -> None:
    cmd = [PY, *args]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-root", type=Path, default=WORKSPACE)
    p.add_argument("--frozen-splits", type=Path, default=Path("configs/splits/splits.json"))
    p.add_argument("--output-root", type=Path, default=Path("datasets/mapping_v2"),
                   help="new, versioned output location; historical A-D inputs are not overwritten")
    p.add_argument("--mapping-version", default="mapping-v2")
    p.add_argument("--bepli-manual-audit", type=Path,
                   help="human completeness-audit CSV; without it all BePLi images remain quarantined")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="parallel TACO downloads (1 is fastest; Flickr throttles parallel use)")
    a = p.parse_args()
    raw = a.raw_root.resolve()
    output_root = a.output_root.resolve()
    internal = output_root / "internal"
    merged = output_root / "merged"
    yolo = output_root / "yolo"

    if not a.skip_download:
        run("scripts/download_data.py", "--raw-root", str(raw), "--workers", str(a.workers))

    for ds in ("taco", "bepli"):
        args = ["scripts/import_dataset.py", "--dataset", ds, "--raw-root", str(raw), "--out-dir", str(internal)]
        if ds == "bepli" and a.bepli_manual_audit:
            args.extend(["--manual-audit", str(a.bepli_manual_audit.resolve())])
        run(*args)
        run("scripts/validate_dataset.py", str(internal / f"{ds}.coco.json"))

    frozen_src = ROOT / a.frozen_splits
    if not frozen_src.is_file():
        raise SystemExit(f"frozen split manifest {frozen_src} not found")
    merged.mkdir(parents=True, exist_ok=True)
    versioned_splits = merged / "splits.json"
    if not versioned_splits.is_file():
        shutil.copy2(frozen_src, versioned_splits)  # pin retained IDs without changing the historical manifest
    run(
        "scripts/build_splits.py", "--inputs", str(internal / "taco.coco.json"),
        str(internal / "bepli.coco.json"), "--out-dir", str(merged),
        "--mapping-version", a.mapping_version,
    )

    frozen = json.loads(frozen_src.read_text())
    built = json.loads(versioned_splits.read_text())
    changed = [k for k, v in built["images"].items() if k in frozen["images"] and frozen["images"][k]["split"] != v["split"]]
    new = [k for k in built["images"] if k not in frozen["images"]]
    missing = [k for k in frozen["images"] if k not in built["images"]]
    excluded_frozen = sum(k in built.get("excluded", {}) for k in missing)
    print(f"\nsplit check: changed={len(changed)} new_images={len(new)} "
          f"missing_vs_frozen={len(missing)} excluded_from_frozen={excluded_frozen}")
    if changed:
        raise SystemExit("splits differ from the frozen manifest; refusing to continue")
    if new or missing:
        print("WARNING: image set differs from the historical manifest (see excluded_from_frozen and the "
              "composition report for policy exclusions; remaining differences may be unavailable files/new data). "
              "Results are not strictly comparable to runs made on the original dataset.", file=sys.stderr)
    same = built["dataset_version"] == frozen["dataset_version"]
    print(f"dataset_version: frozen={frozen['dataset_version']} built={built['dataset_version']} "
          f"-> {'IDENTICAL' if same else 'DIFFERENT'}")

    run("scripts/export_yolo.py", "--merged", str(merged / "merged.coco.json"),
        "--splits", str(versioned_splits), "--out-dir", str(yolo))
    run("scripts/make_yolo_lists.py", "--yolo-dir", str(yolo))
    print(f"\nDone. Versioned dataset is in {output_root}. "
          "Update a copied training config's data.root before training.")


if __name__ == "__main__":
    main()
