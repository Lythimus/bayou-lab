"""Max depth and max WSE GeoTIFFs (sloping) for both cases. Usage: python export_maps.py config.json"""
import shutil
import sys

from ras_commander import RasProcess, init_ras_project

import common as c


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    cfg = c.Config(sys.argv[1])
    out = cfg.out / "maps"
    for case in c.CASES:
        raw = out / f"{case}-raw"
        raw.mkdir(parents=True, exist_ok=True)
        ras = init_ras_project(cfg.case_dir(case), str(cfg.ras_exe), load_results_summary=False)
        files = RasProcess.store_maps(
            plan_number=cfg.plan, output_path=raw, profile="Max", render_mode="sloping",
            depth=True, wse=True, velocity=False, ras_object=ras, timeout=3600,
        )
        for kind, label in (("depth", "maxdepth"), ("wse", "maxwse")):
            tifs = [p for p in files.get(kind, []) if p.suffix.lower() == ".tif"]
            if len(tifs) != 1:
                raise SystemExit(f"{case}: expected one {kind} tif, got {tifs} (all: {files})")
            target = out / f"p{cfg.plan}_{label}_{case}.tif"
            shutil.copy2(tifs[0], target)
            print(target, flush=True)


if __name__ == "__main__":
    main()
