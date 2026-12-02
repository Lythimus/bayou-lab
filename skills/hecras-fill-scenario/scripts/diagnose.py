"""Where the solver struggles in one case. Usage: python diagnose.py config.json control|fill"""
import collections
import re
import sys

import h5py
from shapely.geometry import Point

import common as c


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in c.CASES:
        raise SystemExit(__doc__)
    cfg, case = c.Config(sys.argv[1]), sys.argv[2]
    solution, volume_error, messages = c.quality(cfg.results(case))
    print(f"solution: {solution} | volume error %: {volume_error}")
    for line in messages.splitlines():
        if re.search(r"culvert lower|weir was raised|weir elevation lower|error with the connection", line, re.I):
            print("message:", line.strip())

    worst, count, first = {}, collections.Counter(), {}
    for line in messages.splitlines():
        m = re.match(r"(\d\d[A-Z]{3}\d{4} [\d:]{8}) +(.+?) *\t *(\d+)\t *([-\d.]+)\t *([-\d.]+)", line)
        if not m:
            continue
        when, area, cell, wse, error = m.groups()
        key = (area, int(cell))
        count[key] += 1
        first.setdefault(key, when)
        if float(error) > worst.get(key, (-1,))[0]:
            worst[key] = (float(error), float(wse), when)

    outline = cfg.outline()
    lines = c.connections(cfg.geometry(case))
    print("cells listed:", len(worst), "| with error over 1 ft:", sum(v[0] > 1 for v in worst.values()))
    with h5py.File(cfg.geometry(case), "r") as f:
        for key in sorted(worst, key=lambda k: -worst[k][0])[:8]:
            area, cell = key
            group = f[f"{c.AREAS}/{area}"]
            point = Point(group["Cells Center Coordinate"][cell])
            nearest = min(lines.items(), key=lambda item: item[1].distance(point), default=None)
            print(f"{area} cell {cell}: error {worst[key][0]} wse {worst[key][1]} at {worst[key][2]}; "
                  f"listed {count[key]}x from {first[key]}; low {group['Cells Minimum Elevation'][cell]:.2f}; "
                  f"inside={outline.contains(point)} to_outline={outline.exterior.distance(point):.0f} ft"
                  + (f"; structure {nearest[0]} {nearest[1].distance(point):.0f} ft" if nearest else ""))


if __name__ == "__main__":
    main()
