"""Copy a geometry HDF without its cell and face property tables, so HEC-RAS rebuilds them from the terrain.

Usage: python strip_tables.py source.g01.hdf out.g01.hdf
Only tables derived from terrain and land cover go. The mesh, perimeter, break lines and Manning's n overrides stay.
"""
import sys
from pathlib import Path

import h5py

TABLES = ("Cells Minimum Elevation", "Cells Volume Elevation Info", "Cells Volume Elevation Values",
          "Cells Center Manning's n", "Faces Area Elevation Info", "Faces Area Elevation Values",
          "Faces Minimum Elevation", "Faces Low Elevation Centroid")
STAMPS = ("Property Tables Last Computed", "Property Tables LC Hash")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, out = map(Path, sys.argv[1:])
    if out.exists():
        raise SystemExit(f"{out} already exists")
    # Copy object by object: deleting inside a copied file leaves the old tables' bytes in it.
    with h5py.File(source, "r") as a, h5py.File(out, "w") as b:
        for key, value in a.attrs.items():
            b.attrs[key] = value

        written = {}  # some groups are reachable by two paths; keep them one object

        def walk(src, dst):
            for name, item in src.items():
                address = h5py.h5o.get_info(item.id).addr
                if address in written:
                    dst[name] = b[written[address]]
                    continue
                in_area = src.name.startswith("/Geometry/2D Flow Areas/")
                if in_area and name in TABLES:
                    print("dropped", item.name, item.shape)
                    continue
                written[address] = f"{dst.name.rstrip('/')}/{name}"
                if isinstance(item, h5py.Group):
                    group = dst.create_group(name)
                    for key, value in item.attrs.items():
                        if not (key in STAMPS and item.parent.name == "/Geometry/2D Flow Areas"):
                            group.attrs.create(key, value, dtype=item.attrs.get_id(key).dtype)
                    walk(item, group)
                else:
                    src.copy(name, dst)
        walk(a, b)


if __name__ == "__main__":
    main()
