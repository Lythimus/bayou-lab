#!/usr/bin/env python3
"""The declared tests of river-sulfate. `prep` and `run` never open the published trends; `score` does.

Data folder, all public (SKILL.md gives the sources):
  benchmark/SiteTable.csv, benchmark/bootOut.csv     USGS release doi 10.5066/P9EZZ17E
  benchmark/wq/<site>.csv, benchmark/dv/<gauge>.rdb  Portal samples and USGS flow at the benchmark sites
  benchmark/release-flow/Q_<site>*.csv               the release's flow, for Army Corps gauges
  louisiana/<Sulfate|Chloride>-*.csv, louisiana/dv/<gauge>.csv
Exit codes as rsulf.py.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsulf as r  # noqa: E402

PERIOD, FIRST_WY, LAST_WY = "2002-2017", 1992, 2017


def draw(data: Path) -> pd.DataFrame:
    """The benchmark sites, from identifier columns only."""
    k = pd.read_csv(data / "benchmark/bootOut.csv", usecols=["Site_no", "param", "trendStart", "trendEnd", "trendPeriod"], dtype={"Site_no": str})
    k = k[(k.param == "Sulfate") & (k.trendPeriod == PERIOD)].sort_values("Site_no")
    t = pd.read_csv(data / "benchmark/SiteTable.csv", dtype=str, encoding="latin1")
    m = k.merge(t[t.parameter == "Sulfate"].drop_duplicates("Site_no"), on="Site_no", how="left")
    la, rest = m[m.staAbbrev == "LA"], m[m.staAbbrev != "LA"].reset_index(drop=True)
    g = np.random.default_rng(r.SEED)
    first = np.sort(g.choice(len(rest), 30, replace=False))
    lab = (rest.primary_source.fillna("") + rest.secondary_source.fillna("")).str.contains("HDLBG")
    keep = [i for i in first if not lab[i]]
    pool = [i for i in range(len(rest)) if i not in set(first) and not lab[i]]
    more = g.choice(pool, 30 - len(keep), replace=False)
    return pd.concat([rest.iloc[sorted([*keep, *more])], la], ignore_index=True)


def portal_ids(row) -> list[str]:
    ids = ["USGS-" + re.sub("[ab]$", "", row.primary_site)] if row.primary_source == "USGS" else []
    if row.primary_source == "TX CEQ":
        ids.append("TCEQMAIN-" + re.sub(r"\D", "", row.primary_site))
    if row.secondary_source == "ND DOH":
        ids += [f"21NDHDWQ{x}-" + re.sub(r"\D", "", row.secondary_site) for x in ("", "_WQX")]
    return ids


def bench_flow(data: Path, site: str, gauge: str) -> pd.Series:
    """USGS daily flow, or the release's own flow file where the gauge belongs to the Army Corps."""
    b = data / "benchmark"
    if re.fullmatch(r"\d{8,15}", gauge):
        return r.parse_rdb((b / f"dv/{gauge}.rdb").read_text())
    f = sorted((b / "release-flow").glob(f"Q_{site}*.csv"))
    if len(f) != 1:
        raise r.Stop(f"INCOMPLETE: {len(f)} release flow files for {site}; one is needed", 5)
    t = pd.read_csv(f[0], parse_dates=["start_date"]).set_index("start_date")
    return t.scaledQ.dropna().rename_axis(None).sort_index()


def louisiana(data: Path):
    s = r.read_portal(sorted((data / "louisiana").glob("Sulfate-*.csv")))
    return s, r.read_portal(sorted((data / "louisiana").glob("Chloride-*.csv")))


def cmd_prep(a) -> int:
    d, jobs, bad = Path(a.data), Path(a.jobs), []
    sites = draw(d)
    jobs.mkdir(parents=True, exist_ok=True)
    sites.to_csv(jobs / "bench_sites.csv", index=False)
    for x in sites.itertuples():
        try:
            c = r.clean(r.read_portal([d / f"benchmark/wq/{i}.csv" for i in portal_ids(x)]).assign(site=x.Site_no))
            wy = r.water_year(c.date)
            q = r.fill_gaps(bench_flow(d, x.Site_no, x.Gage_number))
            r.write_job(jobs / "A" / x.Site_no, c[(wy >= FIRST_WY) & (wy <= LAST_WY)], q[q.index >= f"{FIRST_WY - 1}-10-01"], int(x.trendStart), int(x.trendEnd))
        except (r.Stop, FileNotFoundError) as e:
            bad.append(f"A/{x.Site_no}: {e}")
    raw, _ = louisiana(d)
    raw = raw[raw.site.isin(r.SITES)]
    for i, (site, gauge) in enumerate(r.SITES.items()):
        q = r.fill_gaps(pd.read_csv(d / f"louisiana/dv/{gauge}.csv", index_col=0, parse_dates=True).iloc[:, 0])
        own = raw[raw.site == site]
        c = r.clean(own)
        wy = r.water_year(c.date)
        c = c[(wy >= r.FIRST) & (wy <= r.END) & c.date.isin(q.index)]
        c = c.assign(limit=r.limits_in_force(c, raw))
        y1 = r.START_AT.get(site, r.START)
        try:
            r.write_job(jobs / "real" / site, c, q, y1, r.END)
            for j, pct in enumerate(r.CHANGES):
                r.write_job(jobs / "B" / f"{site}_{pct:+d}", r.simulate(c, q, pct, (r.SEED, i, j), y1), q, y1, r.END)
        except r.Stop as e:
            bad.append(f"{site}: {e}")
    rows = [(f.parent.parent.name, f.parent.name, *(lambda s: (len(s), int((s.detected == 0).sum()), s.date.min(), s.date.max()))(pd.read_csv(f)))
            for f in sorted(jobs.glob("*/*/sample.csv")) if "_+25" not in f.parent.name and "_-25" not in f.parent.name]
    print(pd.DataFrame(rows, columns="test job samples below first last".split()).to_string(index=False))
    print("PROBLEMS\n" + "\n".join(bad) if bad else "all jobs written")
    return 5 if bad else 0


def cmd_run(a) -> int:
    f = [p.parent for t in a.test for p in sorted((Path(a.jobs) / t).glob("*/job.csv"))]
    bad = r.run_jobs(f)
    print("\n".join(bad) or f"{len(f)} jobs finished")
    return 5 if bad else 0


def table_a(d: Path, jobs: Path, what: str) -> pd.DataFrame:
    s = pd.read_csv(jobs / "bench_sites.csv", dtype=str)
    k = pd.read_csv(d / "benchmark/bootOut.csv", dtype={"Site_no": str})
    k = k[(k.param == "Sulfate") & (k.trendPeriod == PERIOD)].set_index("Site_no").loc[s.Site_no]
    c = {"conc": "C", "load": "F"}[what]
    base = k["base" + {"conc": "Conc", "load": "Flux"}[what]]
    t = pd.DataFrame({"pub": 100 * k["est" + c] / base, "pub_lo": 100 * k["low" + c] / base, "pub_hi": 100 * k["up" + c] / base})
    o = pd.DataFrame([r.result(jobs / "A" / x, what) for x in s.Site_no], index=s.Site_no)
    return t.join(o[["est", "lo", "hi"]])


def table_b(jobs: Path, what: str) -> pd.DataFrame:
    return pd.DataFrame([{"site": s, "true": float(p), **{k: v for k, v in r.result(jobs / "B" / f"{s}_{p:+d}", what).items() if k in ("est", "lo", "hi")}}
                         for s in r.SITES for p in r.CHANGES]).set_index("site")


def cmd_score(a) -> int:
    d, jobs, ok, out = Path(a.data), Path(a.jobs), [], {}
    pd.set_option("display.width", 200)
    for t in a.test:
        if t in "AB":
            for w in ("conc", "load"):
                tab = table_a(d, jobs, w) if t == "A" else table_b(jobs, w)
                s = (r.score_a if t == "A" else r.score_b)(tab)
                print(f"## {t} {w}\n{tab.round(1).to_string()}\n{s}")
                out[f"{t}-{w}"] = s
                if w == "conc":
                    ok += s["pass"]
        elif t == "C":
            for name, (x, y) in r.AGENCY_PAIRS.items():
                b = [pd.read_csv(jobs / "real" / i / "boot.csv").conc for i in (x, y)]
                e = [r.result(jobs / "real" / i) for i in (x, y)]
                s = r.score_c(e[0]["est"], e[1]["est"], *b)
                print(f"## C {name}\n{e[0]}\n{e[1]}\n{s}")
                out[f"C-{name}"] = s
                ok += s["pass"]
        elif t == "D":
            s = score_salt(d)
            print(f"## D\n{s}")
            out["D"] = s
            ok += s["pass"]
    with open(jobs / f"score-{''.join(a.test)}.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("PASS" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


def salt_errors(d: Path):
    s, c = louisiana(d)
    bench = r.read_portal(sorted((d / "benchmark/wq").glob("*.csv")))
    ps = r.replicate_pairs(pd.concat([s, bench], ignore_index=True)).drop_duplicates()
    pc = r.replicate_pairs(c, "Chloride").drop_duplicates()
    es = r.relative_error(ps.main, ps.value)
    ec = r.relative_error(pc.main, pc.value) if len(pc) >= 20 else es
    print(f"replicate pairs: sulfate {len(ps)}, chloride {len(pc)}; relative error {es:.4f}, {ec:.4f}")
    return s, c, es, ec


def score_salt(d: Path) -> dict:
    s, c, es, ec = salt_errors(d)
    s, c = r.clean(s), r.clean(c, "Chloride")
    c = c[c.detected & (c.high >= r.D_CHLORIDE)]
    t = s.merge(c[["site", "date", "high"]].rename(columns={"high": "cl"}), on=["site", "date"])
    t = r.sea_salt(t.rename(columns={"low": "so4_low", "high": "so4_high"}), es, ec)
    return {**r.score_d(t), "non_detects": int((~t.detected).sum()), "median_excess_mgl": float(t.excess.median())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n, f, tests in (("prep", cmd_prep, None), ("run", cmd_run, ["A", "B", "real"]), ("score", cmd_score, ["A", "B", "C", "D"])):
        q = sub.add_parser(n)
        q.add_argument("--data", required=n != "run")
        q.add_argument("--jobs", required=True)
        if tests:
            q.add_argument("--test", nargs="+", choices=tests, default=tests)
        q.set_defaults(f=f)
    a = p.parse_args(argv)
    try:
        return a.f(a)
    except r.Stop as e:
        print(e, file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
