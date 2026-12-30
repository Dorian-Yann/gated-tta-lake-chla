"""R20: synchronize Water source and supplementary delivery archives."""
from pathlib import Path
import hashlib
import io
import json
import os
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_mdpi"
RES = ROOT / "results"
CODE = ROOT / "code"
DS18 = "supplementary_data/DS18_weis_operational_and_rebatch_sensitivity.zip"
DS15 = "supplementary_data/DS15_weis_windows_requests_and_code.zip"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rewrite_zip(source, replacements, additions=None):
    additions = additions or {}
    target = source.with_suffix(source.suffix + ".r20tmp")
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(target, "w") as zout:
        for info in zin.infolist():
            data = replacements.get(info.filename, zin.read(info.filename))
            zout.writestr(info, data)
        for name, data in additions.items():
            if name not in zin.namelist():
                info = zipfile.ZipInfo(name, time.localtime()[:6])
                info.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(info, data)
    os.replace(target, source)


def nested_bytes(data, replacements, additions=None):
    buffer = io.BytesIO(data)
    target = io.BytesIO()
    additions = additions or {}
    with zipfile.ZipFile(buffer, "r") as zin, zipfile.ZipFile(target, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info, replacements.get(info.filename, zin.read(info.filename)))
        for name, content in additions.items():
            if name not in zin.namelist():
                info = zipfile.ZipInfo(name, time.localtime()[:6])
                info.compress_type = zipfile.ZIP_DEFLATED
                zout.writestr(info, content)
    return target.getvalue()


def main():
    main_zip = PAPER / "water_main_package.zip"
    rewrite_zip(main_zip, {
        "main_mdpi.tex": (PAPER / "main_mdpi.tex").read_bytes(),
        "main_mdpi.pdf": (PAPER / "main_mdpi.pdf").read_bytes(),
        "fig1_schematic.png": (PAPER / "fig1_schematic.png").read_bytes(),
    })

    supp_zip = PAPER / "water_supplementary_files.zip"
    with zipfile.ZipFile(supp_zip, "r") as z:
        ds18_old = z.read(DS18)
        ds15_old = z.read(DS15)
        manifest = json.loads(z.read("supplementary_data/manifest.json"))

    ds18_new = nested_bytes(
        ds18_old,
        {"step44_operational_estimands.csv": (RES / "step44_operational_estimands.csv").read_bytes()},
        {
            "step50_weis_lake_sensitivity.csv": (RES / "step50_weis_lake_sensitivity.csv").read_bytes(),
            "step50_sd_reconciliation.csv": (RES / "step50_sd_reconciliation.csv").read_bytes(),
            "step50_r20_analysis_anchor.json": (RES / "step50_r20_analysis_anchor.json").read_bytes(),
        },
    )
    ds15_new = nested_bytes(
        ds15_old,
        {"code/step44_operational_estimands.py": (CODE / "step44_operational_estimands.py").read_bytes()},
        {"code/step50_r20_revision_anchors.py": (CODE / "step50_r20_revision_anchors.py").read_bytes()},
    )
    for item in manifest["files"]:
        if item["name"] == DS18:
            item.update({"bytes": len(ds18_new), "sha256": sha(ds18_new), "nested_entries": 8})
        elif item["name"] == DS15:
            item.update({"bytes": len(ds15_new), "sha256": sha(ds15_new), "nested_entries": 3778})
    command = "python code/step50_r20_revision_anchors.py"
    if command not in manifest["reproduce"]:
        manifest["reproduce"].append(command)
    manifest["r20_revision"] = {
        "weis_paired_common_covered_events": 108,
        "weis_rejected_events": 2,
        "weis_adapt_by_lake": {"14744": 12, "14788": 1, "14822": 2},
        "sd_convention": "sample standard deviation across five seeds, ddof=1",
    }
    rewrite_zip(supp_zip, {
        "supplement.pdf": (PAPER / "supplement/supplement.pdf").read_bytes(),
        DS18: ds18_new,
        DS15: ds15_new,
        "supplementary_data/manifest.json": json.dumps(manifest, indent=2).encode("utf-8"),
    })

    with zipfile.ZipFile(main_zip) as z:
        assert z.testzip() is None
        assert z.read("main_mdpi.tex") == (PAPER / "main_mdpi.tex").read_bytes()
        assert z.read("main_mdpi.pdf") == (PAPER / "main_mdpi.pdf").read_bytes()
    with zipfile.ZipFile(supp_zip) as z:
        assert z.testzip() is None
        assert z.read("supplement.pdf") == (PAPER / "supplement/supplement.pdf").read_bytes()
        ds18_check = zipfile.ZipFile(io.BytesIO(z.read(DS18)))
        assert ds18_check.testzip() is None
        assert ds18_check.read("step44_operational_estimands.csv") == (RES / "step44_operational_estimands.csv").read_bytes()
        ds15_check = zipfile.ZipFile(io.BytesIO(z.read(DS15)))
        assert ds15_check.testzip() is None
        assert ds15_check.read("code/step44_operational_estimands.py") == (CODE / "step44_operational_estimands.py").read_bytes()
    print(json.dumps({
        "status": "passed",
        "main_zip_bytes": main_zip.stat().st_size,
        "main_zip_md5": hashlib.md5(main_zip.read_bytes()).hexdigest(),
        "supplementary_zip_bytes": supp_zip.stat().st_size,
        "supplementary_zip_md5": hashlib.md5(supp_zip.read_bytes()).hexdigest(),
        "ds18_nested_entries": 8,
        "ds15_nested_entries": 3778,
    }, indent=2))


if __name__ == "__main__":
    main()
