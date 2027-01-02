"""Compute the plan for one built case and record its quality.

Usage: python run_case.py config.json control|fill
"""
import json
import sys
import time

from ras_commander import RasCmdr, RasTcu, init_ras_project

import common as c


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in c.CASES:
        raise SystemExit(__doc__)
    cfg, case = c.Config(sys.argv[1]), sys.argv[2]
    hdf = cfg.results(case)
    if hdf.exists():
        raise SystemExit(f"{hdf} already exists")
    ras = init_ras_project(cfg.case_dir(case), str(cfg.ras_exe), load_results_summary=False)
    if RasTcu.status(ras_object=ras).accepted is False:
        raise SystemExit("HEC-RAS terms are not accepted. The user must open HEC-RAS and accept them.")
    started = time.time()
    RasCmdr.compute_plan(cfg.plan, ras_object=ras, force_rerun=True, max_runtime=c.MAX_SECONDS)
    record = {"case": case, "wall_clock_seconds": round(time.time() - started),
              "produced_hdf": hdf.exists()}
    errors = cfg.case_dir(case) / f"{cfg.name}.p{cfg.plan}.data_errors.txt"
    if errors.exists():
        record["data_errors"] = errors.read_text(encoding="latin1")
    if hdf.exists():
        solution, error, messages = c.quality(hdf)
        record.update(solution=solution, volume_error_percent=error)
        (cfg.case_dir(case) / f"p{cfg.plan}.computeMsgs.txt").write_text(messages, encoding="utf-8")
    (cfg.out / f"quality-{case}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
