import dataclasses
import hashlib
import http.client
import io
import json
import time
import types
import urllib.error

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from scipy.ndimage import gaussian_filter

import sharpen as sh
from sharpen import Crop, SharpenError, masked, offset_dn, read_crop, same_ground, to_reflectance

UTM = "EPSG:32615"
ORIGIN = (499980.0, 3300000.0)


@pytest.fixture
def crop():
    return Crop(refl=np.full((4, 6, 8), 0.1, "float32"), scl=np.full((6, 8), 4, "uint8"),
                transform=from_origin(500000, 3299000, 10, 10), crs=UTM, item="a", date="2024-01-01",
                baseline="05.11")


def test_offset_by_baseline():
    assert [offset_dn(b) for b in ("02.14", "03.01", "04.00", "05.11")] == [0, 0, 1000, 1000]


@pytest.mark.parametrize("bad", ["", None, "N/A"])
def test_unknown_baseline_is_an_error_not_a_guess(bad):
    with pytest.raises(SharpenError, match="baseline"):
        offset_dn(bad)


def test_reflectance_masks_nodata_and_clips():
    r = to_reflectance(np.array([[0, 500, 1000, 3000]], dtype="uint16"), "05.11")
    assert np.isnan(r[0, 0]) and r[0, 1] == 0 and r[0, 2] == 0 and abs(r[0, 3] - 0.2) < 1e-6
    assert r.dtype == np.float32


def test_reflectance_keeps_old_baseline_unshifted():
    r = to_reflectance(np.array([3000], dtype="uint16"), "03.01")
    assert abs(r[0] - 0.3) < 1e-6


def test_masked_blanks_cloud_shadow_nodata_classes(crop):
    scl = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 4, 4, 4, 4]] + [[4] * 8] * 4, "uint8")
    refl = crop.refl.copy()
    refl[:, 5, 5] = np.nan
    c = dataclasses.replace(crop, scl=scl, refl=refl)
    out = masked(c)
    hidden = np.isin(scl, [0, 1, 3, 8, 9, 10])
    hidden[5, 5] = True
    assert out.shape == refl.shape and out.dtype == np.float32
    assert (np.isnan(out) == hidden[None]).all()
    assert np.isnan(c.refl).sum() == 4  # the crop itself is left alone


def test_same_ground_accepts_identical_grid(crop):
    same_ground(crop, dataclasses.replace(crop, item="b"))


def test_same_ground_rejects_other_crs(crop):
    with pytest.raises(SharpenError, match="CRS"):
        same_ground(crop, dataclasses.replace(crop, crs="EPSG:32616"))


@pytest.mark.parametrize("transform", [from_origin(500010, 3299000, 10, 10), from_origin(500000, 3298990, 10, 10),
                                       from_origin(500005, 3299000, 10, 10), from_origin(500000, 3299000, 20, 20)])
def test_same_ground_rejects_offset_grid(crop, transform):
    with pytest.raises(SharpenError, match="grid"):
        same_ground(crop, dataclasses.replace(crop, transform=transform))


def test_same_ground_rejects_other_extent(crop):
    other = dataclasses.replace(crop, refl=crop.refl[:, :, :7], scl=crop.scl[:, :7])
    with pytest.raises(SharpenError, match="size"):
        same_ground(crop, other)


def write_tif(path, data, origin, res):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype=data.dtype, crs=UTM, transform=from_origin(*origin, res, res)) as dst:
        dst.write(data, 1)


@pytest.fixture
def tiles(tmp_path, monkeypatch):
    """Scenes served from local files in place of the catalogue: 100x100 px at 10 m, SCL at 20 m."""
    items = {}

    def add(name, origin=ORIGIN, baseline="05.11", size=100, refl=None, classes=None, date="2024-03-05"):
        row, col = np.mgrid[0:size, 0:size]
        assets = {}
        for k, band in enumerate(("B04", "B03", "B02", "B08")):
            p = tmp_path / f"{name}_{band}.tif"
            dn = 2000 + 1000 * k + 100 * row + col
            if refl is not None:
                dn = np.round(np.broadcast_to(refl, (4, size, size))[k] * 10000) + 1000
            write_tif(p, dn.astype("uint16"), origin, 10)
            assets[band] = {"href": str(p)}
        r20, c20 = np.mgrid[0:size // 2, 0:size // 2]
        p = tmp_path / f"{name}_SCL.tif"
        scl = 1 + (r20 + 3 * c20) % 11 if classes is None else np.broadcast_to(classes, r20.shape)
        write_tif(p, scl.astype("uint8"), origin, 20)
        assets["SCL"] = {"href": str(p)}
        items[name] = {"id": name, "assets": assets,
                       "properties": {"datetime": date + "T16:00:00Z", "s2:processing_baseline": baseline}}

    def get_json(url):
        if "/token/" in url:
            return {"token": ""}
        return items[url.rsplit("/", 1)[1]]

    monkeypatch.setattr(sh, "_get_json", get_json)
    add("a")
    add.items = items
    return add


def lonlat(left, bottom, right, top):
    return transform_bounds(UTM, "EPSG:4326", left, bottom, right, top)


INSIDE = lonlat(500205, 3299505, 500495, 3299695)


def rows_cols(c):
    col = int(round((c.transform.c - ORIGIN[0]) / 10))
    row = int(round((ORIGIN[1] - c.transform.f) / 10))
    return np.arange(row, row + c.scl.shape[0]), np.arange(col, col + c.scl.shape[1])


def test_read_crop_window_is_on_the_grid_and_covers_the_box(tiles):
    c = read_crop("a", INSIDE, pad_m=0)
    assert (c.item, c.date, c.baseline, c.crs) == ("a", "2024-03-05", "05.11", UTM)
    assert c.transform.a == 10 and c.transform.e == -10
    assert c.transform.c % 10 == 0 and c.transform.f % 10 == 0
    h, w = c.scl.shape
    assert c.refl.shape == (4, h, w) and c.refl.dtype == np.float32 and h != w
    assert c.transform.c <= 500205 and c.transform.c + 10 * w >= 500495
    assert c.transform.f >= 3299695 and c.transform.f - 10 * h <= 3299505
    rows, cols = rows_cols(c)
    for k in range(4):
        want = (1000 + 1000 * k + 100 * rows[:, None] + cols) / 10000
        np.testing.assert_allclose(c.refl[k], want, atol=1e-6)
    np.testing.assert_array_equal(c.scl, 1 + (rows[:, None] // 2 + 3 * (cols // 2)) % 11)


def test_read_crop_pads(tiles):
    a, b = read_crop("a", INSIDE, pad_m=0), read_crop("a", INSIDE)
    assert 39 <= b.scl.shape[0] - a.scl.shape[0] <= 41
    assert 39 <= b.scl.shape[1] - a.scl.shape[1] <= 41


def test_read_crop_past_tile_edge_is_nan_not_shifted(tiles):
    box = lonlat(499885, 3299805, 500095, 3300095)
    c = read_crop("a", box, pad_m=0)
    assert c.transform.c <= 499885 and c.transform.f >= 3300095
    rows, cols = rows_cols(c)
    outside = (rows[:, None] < 0) | (cols[None, :] < 0)
    assert outside.any() and not outside.all()
    assert (np.isnan(c.refl) == outside[None]).all()
    assert (c.scl[outside] == 0).all() and (c.scl[~outside] > 0).all()


def test_read_crop_outside_tile_is_an_error(tiles):
    with pytest.raises(SharpenError, match="does not overlap"):
        read_crop("a", lonlat(510000, 3299000, 510500, 3299500), pad_m=0)


@pytest.mark.parametrize("box", [(-92.0, 29.0, -92.1, 29.1), (-92.1, 29.1, -92.0, 29.0)])
def test_read_crop_rejects_inverted_box(tiles, box):
    with pytest.raises(SharpenError, match="bbox"):
        read_crop("a", box)


def test_neighbouring_tiles_and_baselines_land_on_the_same_ground(tiles):
    tiles("b", origin=(ORIGIN[0] + 200, ORIGIN[1] + 100), baseline="03.01")
    a, b = read_crop("a", INSIDE), read_crop("b", INSIDE)
    same_ground(a, b)
    assert b.baseline == "03.01"


def test_read_crop_applies_each_scene_its_own_offset(tiles):
    tiles("old", baseline="03.01")
    new, old = read_crop("a", INSIDE, pad_m=0), read_crop("old", INSIDE, pad_m=0)
    rows, cols = rows_cols(old)
    dn = np.stack([2000 + 1000 * k + 100 * rows[:, None] + cols for k in range(4)])
    np.testing.assert_allclose(old.refl, dn / 10000, atol=1e-6)
    np.testing.assert_allclose(new.refl, (dn - 1000) / 10000, atol=1e-6)


@pytest.mark.parametrize("path", [("assets",), ("assets", "B08"), ("assets", "SCL"), ("assets", "B04", "href"),
                                  ("properties",), ("properties", "datetime"),
                                  ("properties", "s2:processing_baseline")])
def test_read_crop_wraps_incomplete_item(tiles, path):
    parent = tiles.items["a"]
    for key in path[:-1]:
        parent = parent[key]
    del parent[path[-1]]
    with pytest.raises(SharpenError, match="baseline" if "baseline" in path[-1] else path[-1]):
        read_crop("a", INSIDE)


def test_read_crop_wraps_missing_token(tiles, monkeypatch):
    serve = sh._get_json
    monkeypatch.setattr(sh, "_get_json", lambda url: {} if "/token/" in url else serve(url))
    with pytest.raises(SharpenError, match="token"):
        read_crop("a", INSIDE)


@pytest.mark.parametrize("band,origin,res", [
    ("B08", (ORIGIN[0] + 10, ORIGIN[1]), 10),   # band shifted against B04
    ("B03", ORIGIN, 20),                        # band at another pixel size
    ("SCL", (ORIGIN[0], ORIGIN[1] - 20), 20),   # classes shifted against the bands
    ("SCL", ORIGIN, 10),                        # classes not at 20 m
])
def test_read_crop_rejects_assets_off_the_grid(tiles, band, origin, res):
    write_tif(tiles.items["a"]["assets"][band]["href"], np.ones((100, 100), "uint16"), origin, res)
    with pytest.raises(SharpenError, match="grid.*%s|%s.*grid" % (band, band)):
        read_crop("a", INSIDE)


def test_read_crop_rejects_origin_between_grid_lines(tiles):
    tiles("off", origin=(ORIGIN[0] + 5, ORIGIN[1]))
    with pytest.raises(SharpenError, match="grid"):
        read_crop("off", INSIDE)


@pytest.fixture
def replies(monkeypatch):
    """Queue what urlopen does on successive calls: bytes are served, exceptions raised."""
    queue, calls = [], []

    def urlopen(req, timeout):
        calls.append(req.full_url)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(reply)

    monkeypatch.setattr(sh.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sh.time, "sleep", lambda s: None)
    return queue, calls


def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, None)


@pytest.mark.parametrize("fault", [http_error(500), http_error(429), urllib.error.URLError("down"),
                                   http.client.IncompleteRead(b""), b"not json"])
def test_get_json_retries_transient_faults(replies, fault):
    queue, calls = replies
    queue += [fault, b'{"ok": 1}']
    assert sh._get_json("https://x/y") == {"ok": 1} and len(calls) == 2


@pytest.mark.parametrize("fault,tries", [(http_error(404), 1), (http_error(503), 3),
                                         (http.client.IncompleteRead(b""), 3)])
def test_get_json_gives_up(replies, fault, tries):
    queue, calls = replies
    queue += [fault] * 3
    with pytest.raises(SharpenError, match="https://x/y"):
        sh._get_json("https://x/y")
    assert len(calls) == tries


def test_read_error_hides_the_token(tiles, monkeypatch):
    serve = sh._get_json
    monkeypatch.setattr(sh, "_get_json", lambda url: {"token": "sig=SECRET"} if "/token/" in url else serve(url))

    def refuse(url):
        raise rasterio.errors.RasterioIOError("cannot open " + url)

    monkeypatch.setattr(sh.rasterio, "open", refuse)
    with pytest.raises(SharpenError) as e:
        read_crop("a", INSIDE)
    assert "SECRET" not in str(e.value) and "<token>" in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


# pair

ZONE_M = (500900, 3298900, 501100, 3299100)  # the middle of a 200 px tile


def ring(left, bottom, right, top):
    w, s, e, n = lonlat(left, bottom, right, top)
    return [[w, s], [e, s], [e, n], [w, n], [w, s]]


def write_zones(path, *polygons):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": rings}}
        for rings in polygons]}))
    return path


def repeat4(batch):
    return batch.repeat(4, 2).repeat(4, 3)


@pytest.fixture
def pair(tmp_path, tiles, monkeypatch):
    """Run `pair` on made-up scenes with a net that only enlarges, and keep the image and panel boxes it wrote."""
    run = types.SimpleNamespace(net=repeat4, loaded=[], out=tmp_path / "p.png",
                                zones=write_zones(tmp_path / "zones.geojson", [ring(*ZONE_M)]))

    def load_model(model, yes=False):
        run.loaded.append((model, yes))
        return run.net

    compose = sh.compose

    def keep(*args, **kwargs):
        image, run.boxes = compose(*args, **kwargs)
        return image, run.boxes

    monkeypatch.setattr(sh, "load_model", load_model)
    monkeypatch.setattr(sh, "compose", keep)

    def scene(name, refl=0.1, classes=4, **kwargs):
        tiles(name, size=200, refl=refl, classes=classes, **kwargs)

    def go(*extra, before="b0", after="a1", zones=None, out=None):
        code = sh.main(["pair", "--zones", str(zones or run.zones), "--before", before, "--after", after,
                        "--out", str(out or run.out), *extra])
        if code == 0:
            run.image = np.asarray(Image.open(out or run.out).convert("RGB"))
        return code

    def panel(row, col):
        x0, y0, x1, y1 = run.boxes[row][col]
        return run.image[y0:y1, x0:x1]

    def band(row, col):
        """The strip of the canvas above a panel's picture, down to the top of its cell."""
        x0, y0, x1, _ = run.boxes[row][col]
        return run.image[max(y0 - 40, 0):y0, x0:x1]

    run.scene, run.go, run.panel, run.band = scene, go, panel, band
    run.sidecar = lambda: json.loads(run.out.with_suffix(".json").read_text())
    return run


def has_colour(pixels, rgb):
    return bool((pixels == np.array(rgb, "uint8")).all(-1).any())


NOISE = np.random.default_rng(0).uniform(0.02, 0.2, (4, 200, 200))


@pytest.fixture
def drawn(monkeypatch):
    """The strings written by each drawing surface, in the order the surfaces were first written on."""
    surfaces = {}
    real = sh.ImageDraw.ImageDraw.text

    def text(self, xy, string, *args, **kwargs):
        surfaces.setdefault(self, []).append(string)
        return real(self, xy, string, *args, **kwargs)

    monkeypatch.setattr(sh.ImageDraw.ImageDraw, "text", text)
    return lambda first: [lines for lines in surfaces.values() if lines[0].startswith(first)]


LONG_ID = "S2A_MSIL2A_20240305T163049_R083_T15RXN_20240306T000000"
BELOW = 40  # rows of a panel the mark inside the picture can reach


def test_stamp_says_what_scene_and_date(drawn):
    sh.stamp(Image.new("RGB", (200, 100)), LONG_ID, "2024-03-07", "lite")
    (band,) = drawn(sh.STAMP)
    assert band[0] == sh.STAMP
    assert "2024-03-07" in "".join(band) and "lite" in "".join(band) and LONG_ID in "".join(band)


@pytest.mark.parametrize("size,lines", [((400, 300), ["SHARPENED: model output"]),
                                        ((110, 110), ["SHARPENED:", "model output"])])
@pytest.mark.parametrize("ground", [(0, 0, 0), (255, 255, 255)])
def test_stamp_marks_a_corner_of_the_picture_itself(drawn, size, lines, ground):
    img = Image.new("RGB", size, ground)
    out = sh.stamp(img, "a", "2024-03-05", "lite")
    assert lines in drawn("SHARPENED:")
    x = (out.width - img.width) // 2
    picture = np.asarray(out.crop((x, out.height - img.height, x + img.width, out.height)))
    changed = (picture != np.array(ground, "uint8")).any(-1)
    assert has_colour(picture, sh.STAMP_BG) and has_colour(picture, sh.STAMP_FG)
    rows, cols = np.nonzero(changed) if ground == (0, 0, 0) else np.nonzero((picture == sh.STAMP_BG).all(-1))
    assert rows.max() < BELOW and cols.max() < 170  # the top left corner and no more
    assert img.getpixel((0, 0)) == ground  # the caller's picture is not written on


@pytest.mark.parametrize("size", [(40, 200), (200, 10)])
def test_picture_too_small_for_the_mark_is_refused_not_cut(size):
    with pytest.raises(SharpenError, match="--pad"):
        sh.stamp(Image.new("RGB", size), "a", "2024-03-05", "lite")


def test_stamp_adds_a_band_and_keeps_the_rest_of_the_picture():
    img = Image.new("RGB", (120, 120), (1, 2, 3))
    out = sh.stamp(img, "S2A_MSIL2A_20240305T163049_R083_T15RXN_20240306T000000", "2024-03-05", "lite")
    assert out.width >= sh.MIN_CELL and out.height > img.height
    x = (out.width - 120) // 2
    rest = (x, out.height - 120 + BELOW, x + 120, out.height)
    assert out.crop(rest).tobytes() == img.crop((0, BELOW, 120, 120)).tobytes()
    band = np.asarray(out)[:-120]
    assert has_colour(band, sh.STAMP_BG) and has_colour(band, sh.STAMP_FG)


def test_stamp_text_is_exact_and_never_cut():
    assert sh.STAMP == "SHARPENED: model output, not a photograph"
    item = "S2A_MSIL2A_20240305T163049_R083_T15RXN_20240306T000000"
    lines = sh._wrap([sh.STAMP, item], sh.MIN_CELL)
    assert lines[0] == sh.STAMP
    assert "".join(lines[1:]) == item
    assert all(sh._font().getlength(line) <= sh.MIN_CELL - 2 * sh.PAD_PX for line in lines)


def test_pair_writes_panel_and_sidecar(pair):
    pair.scene("b0", baseline="03.01")
    pair.scene("a1")
    assert pair.go() == 0
    d = pair.sidecar()
    assert set(d) == {"items", "dates", "baselines", "model", "weights_sha256", "bbox", "stretch"}
    assert d["items"] == {"before": "b0", "after": "a1"}
    assert d["dates"] == {"before": "2024-03-05", "after": "2024-03-05"}
    assert d["baselines"] == {"before": "03.01", "after": "05.11"}
    assert d["model"] == "lite" and pair.loaded == [("lite", False)]
    assert d["weights_sha256"] == {n: f["sha256"] for n, f in sh.WEIGHTS["lite"]["files"].items()}
    assert d["bbox"]["crs"] == "EPSG:4326"
    west, south, east, north = d["bbox"]["lonlat"]
    w, s, e, n = lonlat(*ZONE_M)
    assert west < w and south < s and east > e and north > n


def test_pair_shows_the_padded_zone_and_hides_the_margin(pair):
    pair.scene("b0")
    pair.scene("a1")
    assert pair.go("--pad", "100") == 0
    for row in (0, 1):
        for col in (0, 1):
            h, w, _ = pair.panel(row, col).shape
            # 200 m zone and 100 m each side at 2.5 m, plus at most the outward snap to the 10 m grid.
            assert 160 <= w <= 176 and 160 <= h <= 176


def test_only_sharpened_panels_are_stamped(pair):
    pair.scene("b0", refl=NOISE)
    pair.scene("a1", refl=NOISE)
    assert pair.go() == 0
    for row in (0, 1):
        assert has_colour(pair.band(row, 1), sh.STAMP_BG)
        assert not has_colour(pair.band(row, 0), sh.STAMP_BG)
        np.testing.assert_array_equal(pair.panel(row, 0)[BELOW:], pair.panel(row, 1)[BELOW:])


def test_every_sharpened_picture_carries_the_mark(pair):
    pair.scene("b0", refl=NOISE)
    pair.scene("a1", refl=NOISE)
    assert pair.go() == 0
    for row in (0, 1):
        assert has_colour(pair.panel(row, 1)[:BELOW], sh.STAMP_BG)
        assert has_colour(pair.panel(row, 1)[:BELOW], sh.STAMP_FG)
        assert not has_colour(pair.panel(row, 0), sh.STAMP_BG)


def test_each_row_is_stamped_with_its_own_scene(pair, drawn):
    before, after = LONG_ID, LONG_ID.replace("20240305", "20241009")
    pair.scene(before, date="2024-03-05")
    pair.scene(after, date="2024-10-09")
    assert pair.go(before=before, after=after) == 0
    first, second = ["".join(lines) for lines in drawn(sh.STAMP)]
    assert before in first and "2024-03-05" in first and after not in first and "2024-10-09" not in first
    assert after in second and "2024-10-09" in second and before not in second and "2024-03-05" not in second


def test_right_column_is_the_output_of_the_network(pair):
    pair.scene("b0", refl=0.05)
    pair.scene("a1", refl=0.25)
    pair.net = lambda batch: 3 * repeat4(batch)
    assert pair.go() == 0
    middle = [[pair.panel(r, c)[pair.panel(r, c).shape[0] // 2, 5].astype(int) for c in (0, 1)] for r in (0, 1)]
    # Stretched from 0.05 to 0.25: the network's 0.15 is halfway, its 0.75 is off the top.
    assert abs(middle[0][0] - 0).max() <= 1 and abs(middle[0][1] - 128).max() <= 1
    assert abs(middle[1][0] - 255).max() <= 1 and abs(middle[1][1] - 255).max() <= 1


def test_equal_input_gives_equal_pixels_in_all_four_panels(pair):
    pair.scene("b0", refl=NOISE)
    pair.scene("a1", refl=NOISE)
    assert pair.go() == 0
    for row, col in ((0, 1), (1, 0), (1, 1)):
        np.testing.assert_array_equal(pair.panel(0, 0)[BELOW:], pair.panel(row, col)[BELOW:])
    np.testing.assert_array_equal(pair.panel(0, 1), pair.panel(1, 1))


def test_one_stretch_from_native_pixels_of_both_dates(pair):
    pair.scene("b0", refl=0.05)
    pair.scene("a1", refl=0.25)
    pair.net = lambda batch: 3 * repeat4(batch)
    assert pair.go() == 0
    stretch = pair.sidecar()["stretch"]
    assert stretch["low"] == pytest.approx(0.05, abs=1e-4) and stretch["high"] == pytest.approx(0.25, abs=1e-4)
    # A stretch per panel would render both flat scenes alike.
    assert pair.panel(0, 0)[2, 2].max() == 0 and pair.panel(1, 0)[2, 2].min() == 255


def test_zone_outlines_with_holes_fall_on_the_same_pixels(pair, tmp_path):
    pair.scene("b0")
    pair.scene("a1")
    zones = tmp_path / "multi.geojson"
    zones.write_text(json.dumps({"type": "MultiPolygon", "coordinates": [
        [ring(*ZONE_M), ring(500960, 3298960, 501040, 3299040)], [ring(501150, 3298900, 501200, 3298950)]]}))
    assert pair.go("--pad", "100", zones=zones) == 0
    marks = [(pair.panel(r, c) == sh.OUTLINE).all(-1) for r in (0, 1) for c in (0, 1)]
    for m in marks[1:]:
        np.testing.assert_array_equal(m[BELOW:], marks[0][BELOW:])
    # The hole's edge, 160 m into the shown area, and the zone's outer edge, 100 m in.
    mid = marks[0][marks[0].shape[0] // 2]
    columns = np.nonzero(mid)[0]
    assert any(abs(columns - 40) <= 5) and any(abs(columns - 64) <= 5)
    assert marks[0].mean() < 0.1  # a thin line, not a fill


def test_masked_ground_is_one_flat_colour_in_both_panels_of_its_date(pair, capsys):
    classes = np.full((100, 100), 4)
    classes[:, :50] = 9  # cloud over the western half
    pair.scene("b0", classes=classes)
    pair.scene("a1")
    assert pair.go() == 0
    native, sharp = [(pair.panel(0, c) == sh.MASK_RGB).all(-1) for c in (0, 1)]
    np.testing.assert_array_equal(native[BELOW:], sharp[BELOW:])
    assert 0.4 < native.mean() < 0.6
    assert not (pair.panel(1, 0) == sh.MASK_RGB).all(-1).any()
    out = capsys.readouterr().out
    assert "0.0% masked inside the zones, 0.0% in the area shown" in out


@pytest.mark.parametrize("name", ["b0", "a1"])
def test_scene_with_nothing_usable_is_an_error(pair, capsys, name):
    for n in ("b0", "a1"):
        pair.scene(n, classes=9 if n == name else 4)
    assert pair.go() == 3
    assert name in capsys.readouterr().err and not pair.out.exists()


def test_different_grids_exit_3(pair, capsys, monkeypatch):
    pair.scene("b0")
    pair.scene("a1")
    real = sh.read_crop
    monkeypatch.setattr(sh, "read_crop", lambda item, *a, **k: dataclasses.replace(
        real(item, *a, **k), **({"crs": "EPSG:32616"} if item == "a1" else {})))
    assert pair.go() == 3
    assert "CRS" in capsys.readouterr().err and not pair.out.exists()


@pytest.mark.parametrize("out", ["no/such/dir/p.png", "p.jpg", "p.json", "zones.png", "locked/p.png", "taken.png"])
def test_unusable_out_fails_before_any_work(pair, tmp_path, monkeypatch, capsys, out):
    zones = write_zones(tmp_path / "zones.json", [ring(*ZONE_M)])
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked").chmod(0o500)
    (tmp_path / "taken.png").mkdir()
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("fetched"))
    before = zones.read_text()
    try:
        assert pair.go(zones=zones, out=tmp_path / out) == 3
    finally:
        (tmp_path / "locked").chmod(0o700)
    assert capsys.readouterr().err and not pair.loaded and zones.read_text() == before


@pytest.mark.parametrize("text", [None, "{", "[]", '{"type": "FeatureCollection", "features": []}',
                                  '{"type": "Point", "coordinates": [0, 0]}',
                                  '{"type": "Polygon", "coordinates": [[[500000, 3299000], [500100, 3299000], '
                                  '[500100, 3299100]]]}',
                                  '{"type": "Polygon", "coordinates": [[[0, 0]]]}',
                                  '{"type": "Polygon", "coordinates": "x"}'])
def test_bad_zone_file_exits_3(pair, tmp_path, capsys, text):
    path = tmp_path / "bad.geojson"
    if text is not None:
        path.write_text(text)
    assert pair.go(zones=path) == 3
    assert "bad.geojson" in capsys.readouterr().err


@pytest.mark.parametrize("pad", ["-1", "nan", "inf"])
def test_bad_pad_exits_3(pair, capsys, pad):
    assert pair.go("--pad", pad) == 3
    assert "--pad" in capsys.readouterr().err


def test_large_area_read_needs_yes(pair, tmp_path, monkeypatch, capsys):
    zones = write_zones(tmp_path / "big.geojson", [ring(480000, 3270000, 520000, 3310000)])
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("fetched"))
    with pytest.raises(SystemExit) as e:
        pair.go(zones=zones)
    err = capsys.readouterr().err
    assert e.value.code == 2 and "MB" in err and "--yes" in err


def test_failed_scene_lookup_exits_3_without_a_traceback(pair, monkeypatch, capsys):
    def refuse(url):
        raise SharpenError("%s: HTTP 404" % url)
    monkeypatch.setattr(sh, "_get_json", refuse)
    assert pair.go() == 3
    err = capsys.readouterr().err
    assert "HTTP 404" in err and "Traceback" not in err


def test_cloud_over_the_zones_is_an_error_even_with_a_clear_surround(pair, capsys):
    classes = np.full((100, 100), 4)
    classes[43:58, 43:58] = 9  # 500840 to 501140 east, 3298840 to 3299140 north: a little past the zones
    pair.scene("b0")
    pair.scene("a1", classes=classes)
    assert pair.go() == 3
    out = capsys.readouterr()
    assert "a1" in out.err and "zones" in out.err and not pair.out.exists()
    assert "100.0% masked inside the zones" in out.out and "100.0% in the area shown" not in out.out


def test_ground_in_a_hole_does_not_count_as_inside_the_zones(pair, tmp_path, capsys):
    classes = np.full((100, 100), 4)
    classes[48:52, 48:52] = 9  # well inside the hole
    pair.scene("b0", classes=classes)
    pair.scene("a1")
    zones = write_zones(tmp_path / "hole.geojson",
                        [ring(*ZONE_M), ring(500900 + 40, 3298900 + 40, 501100 - 40, 3299100 - 40)])
    assert pair.go(zones=zones) == 0
    assert "0.0% masked inside the zones" in capsys.readouterr().out


def test_later_before_than_after_is_an_error(pair, capsys):
    pair.scene("b0", date="2024-10-09")
    pair.scene("a1", date="2024-03-05")
    assert pair.go() == 3
    err = capsys.readouterr().err
    assert "2024-10-09" in err and "later" in err and not pair.out.exists()


def test_one_scene_as_both_is_an_error_before_any_work(pair, capsys, monkeypatch):
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("fetched"))
    assert pair.go(before="b0", after="b0") == 3
    assert "same scene" in capsys.readouterr().err and not pair.loaded


def outputs(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("p."))


@pytest.mark.parametrize("step", ["write_record", "move_record", "move_panel"])
def test_panel_and_record_are_written_together_or_not_at_all(pair, tmp_path, monkeypatch, capsys, step):
    pair.scene("b0")
    pair.scene("a1")

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    if step == "write_record":
        monkeypatch.setattr(sh.Path, "write_text", full)
    else:
        real, suffix = sh.os.replace, ".json" if step == "move_record" else ".png"
        monkeypatch.setattr(sh.os, "replace",
                            lambda a, b: full() if str(b).endswith(suffix) else real(a, b))
    assert pair.go() == 3
    assert "No space left" in capsys.readouterr().err and outputs(tmp_path) == []


def test_failed_rewrite_keeps_the_earlier_pair(pair, tmp_path, monkeypatch):
    pair.scene("b0")
    pair.scene("a1")
    assert pair.go() == 0
    earlier = [(tmp_path / n).read_bytes() for n in ("p.png", "p.json")]

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(sh.Path, "write_text", full)
    assert pair.go() == 3
    assert outputs(tmp_path) == ["p.json", "p.png"]
    assert [(tmp_path / n).read_bytes() for n in ("p.png", "p.json")] == earlier


# lines

LAND, WATER = (0.08, 0.09, 0.06, 0.25), (0.05, 0.07, 0.06, 0.02)
SHELL = (0.20, 0.19, 0.17, 0.27)  # a road surface
THRESH = 0.15


def ground(values=LAND, h=240, w=320, noise=0.03, seed=0):
    """A (4, h, w) image at 2.5 m, one land cover with relative noise as wide as the scene's own 10 m blur."""
    field = gaussian_filter(np.random.default_rng(seed).normal(size=(4, h, w)), (0, 1.5, 1.5))
    return (np.array(values)[:, None, None] * (1 + noise * field / field.std())).astype("float32")


def paint(img, weight, values, blur=1.5):
    weight = gaussian_filter(weight.astype("float32"), blur)
    return (img * (1 - weight) + np.array(values, "float32")[:, None, None] * weight).astype("float32")


def bar(img, angle=0, length=200, width=10, at=(160, 120), values=SHELL, gaps=None, blur=1.5):
    """Paint a straight strip, sizes in metres, centred on pixel (x, y) and turned `angle` degrees."""
    y, x = np.mgrid[0:img.shape[1], 0:img.shape[2]]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    along, across = ((x - at[0]) * c + (y - at[1]) * s) * 2.5, ((y - at[1]) * c - (x - at[0]) * s) * 2.5
    weight = (abs(along) <= length / 2) & (abs(across) <= width / 2)
    if gaps:
        weight &= (along + length / 2) % gaps[0] >= gaps[1]
    return paint(img, weight, values, blur)


def half(img, values, column, blur=1.5):
    weight = np.zeros(img.shape[1:])
    weight[:, column:] = 1
    return paint(img, weight, values, blur)


def total(lines):
    return sum(line.length_m for line in lines)


def lines_of(img, thresh=THRESH, **kwargs):
    return sh.find_lines(img, 2.5, thresh, **kwargs)


@pytest.mark.parametrize("angle", [0, 30, 45, 90, 137])
@pytest.mark.parametrize("width", [5, 10, 20])
def test_line_is_found_once_with_its_length_and_place(angle, width):
    (line,) = lines_of(bar(ground(), angle, width=width))
    assert abs(line.length_m - 200) <= 20
    assert line.sign == 1 and line.contrast >= THRESH and line.layer in ("brightness", "ndwi")
    assert 5 <= line.width_m <= 30
    x, y = line.coords.T
    a = np.radians(angle)
    assert abs((y - 120) * np.cos(a) - (x - 160) * np.sin(a)).max() * 2.5 <= 4
    assert line.length_m == pytest.approx(np.hypot(*np.diff(line.coords, axis=0).T).sum() * 2.5)


def test_reported_width_grows_with_the_line():
    widths = [lines_of(bar(ground(), 30, width=w))[0].width_m for w in (5, 10, 20)]
    assert widths[0] <= widths[1] < widths[2] and abs(widths[2] - 20) <= 5


@pytest.mark.parametrize("seed,noise", [(1, 0.01), (2, 0.05), (3, 0.08)])
def test_noise_alone_gives_nothing(seed, noise):
    assert lines_of(ground(h=500, w=700, noise=noise, seed=seed)) == []


@pytest.mark.parametrize("angle", [0, 30])
def test_wide_block_is_not_a_line(angle):
    assert lines_of(bar(ground(), angle, length=200, width=60)) == []


def test_step_between_two_covers_is_not_a_line():
    for other in (SHELL, WATER, (0.04, 0.05, 0.03, 0.2)):
        assert lines_of(half(ground(), other, 160)) == []


def test_line_shorter_than_asked_is_dropped():
    img = bar(ground(), length=80)
    assert len(lines_of(img)) == 1 and lines_of(img, min_len_m=120) == []


def test_line_not_five_times_its_width_is_dropped():
    img = bar(ground(), length=85, width=20)
    assert lines_of(img) == []


def test_curved_line_is_one_line():
    y, x = np.mgrid[0:240, 0:320]
    ring_px = np.hypot(x - 160, y - 40)
    img = paint(ground(), (abs(ring_px - 100) <= 2) & (y > 110), SHELL)
    (line,) = lines_of(img)
    half_angle = np.arccos(70 / 100)
    assert abs(line.length_m - 2 * half_angle * 250) <= 25


@pytest.mark.parametrize("angles", [(0, 90), (20, 65)])
def test_crossing_lines_are_two_whole_lines(angles):
    img = ground()
    for angle in angles:
        img = bar(img, angle, length=300)
    lines = lines_of(img)
    assert len(lines) == 2 and all(abs(line.length_m - 300) <= 30 for line in lines)


def test_dashed_line_is_one_line():
    (line,) = lines_of(bar(ground(noise=0.05), 30, length=300, gaps=(60, 12)))
    assert abs(line.length_m - 300) <= 30


def test_dark_wet_line_has_the_other_sign():
    (line,) = lines_of(bar(ground(), 30, values=WATER))
    assert line.sign == -1


def test_line_seen_only_in_ndwi_is_signed_by_dryness():
    # The same visible brightness as LAND, with less infrared: wetter.
    (line,) = lines_of(bar(ground(), 0, values=(0.08, 0.09, 0.06, 0.12)))
    assert (line.layer, line.sign) == ("ndwi", -1)


def test_higher_threshold_never_finds_more():
    img = ground(noise=0.12, seed=5)
    for angle, k in ((0, 0.1), (35, 0.3), (80, 1.0)):
        img = bar(img, angle, length=350, values=np.array(LAND) * (1 - k) + np.array(SHELL) * k)
    lengths = [total(lines_of(img, t)) for t in np.geomspace(0.02, 2, 40)]
    assert lengths[0] > 0 and lengths[-1] == 0
    assert all(b <= a + 1e-6 for a, b in zip(lengths, lengths[1:]))


def test_contrast_does_not_depend_on_the_light():
    img = bar(ground(noise=0), 30)
    a, b = lines_of(img)[0], lines_of(img * 0.8)[0]
    assert abs(a.contrast - b.contrast) < 0.1 * a.contrast


def test_mask_makes_no_line_of_its_own():
    img = half(ground(), SHELL, 160)
    img[:, 60:100, 40:280] = np.nan
    img[:, :, 200:203] = np.nan
    assert lines_of(img) == []


def test_line_stops_short_of_the_mask():
    img = bar(ground(), length=600)
    img[:, :, 180:] = np.nan
    (line,) = lines_of(img)
    assert line.coords[:, 0].max() <= 180 - sh.MASK_M / 2.5 + 1


def test_slope_running_into_the_image_border_is_not_a_line():
    slope = np.clip((np.arange(320) - 280) / 40, 0, 1)
    img = ground(noise=0.01) * (1 + 2 * slope).astype("float32")
    assert lines_of(img, 0.05) == [] and lines_of(img[:, :, ::-1], 0.05) == []


def test_rim_beside_a_line_is_not_a_second_line():
    img = bar(ground(noise=0.01), values=SHELL)
    rim = [bar(ground(noise=0.01), values=np.array(LAND) * 0.8, at=(160, y)) for y in (114, 126)]
    assert len(lines_of(rim[0], 0.1)) == 1
    (line,) = lines_of(img * (rim[0] / ground(noise=0.01)) * (rim[1] / ground(noise=0.01)), 0.1)
    assert line.sign == 1


def test_all_masked_image_has_no_lines():
    assert lines_of(np.full((4, 50, 60), np.nan, "float32")) == []


@pytest.mark.parametrize("thresh", [0, -1, float("nan"), None])
def test_threshold_must_be_a_positive_number(thresh):
    with pytest.raises(SharpenError, match="thresh"):
        lines_of(ground(), thresh)


def test_large_image_is_quick():
    img = ground(h=1500, w=1500, noise=0.1)
    start = time.process_time()
    lines_of(img)
    assert time.process_time() - start < 15


def new_of(before, after, **kwargs):
    return sh.new_lines(before, after, 2.5, THRESH, **kwargs)


def test_line_only_in_after_is_new():
    (line,) = new_of(ground(seed=1), bar(ground(), 30))
    assert abs(line.length_m - 200) <= 20
    assert new_of(bar(ground(), 30), ground(seed=1)) == []


@pytest.mark.parametrize("shift", [0, 3])
def test_line_in_both_is_not_new(shift):
    assert new_of(bar(ground(seed=1), 30), bar(ground(), 30, at=(160, 120 + shift))) == []


def test_line_further_than_the_tolerance_is_new():
    assert len(new_of(bar(ground(seed=1)), bar(ground(), at=(160, 132)))) == 1
    assert new_of(bar(ground(seed=1)), bar(ground(), at=(160, 132)), tol_m=35) == []


def test_line_just_under_the_threshold_before_is_not_new():
    faint, clear = [np.array(LAND) * (1 - k) + np.array(SHELL) * k for k in (0.12, 0.2)]
    before, after = bar(ground(noise=0.01, seed=1), values=faint), bar(ground(noise=0.01), values=clear)
    assert lines_of(before) == [] and len(lines_of(after)) == 1
    assert new_of(before, after) == []


def test_ditch_that_was_the_rim_of_a_road_is_not_new():
    ditch = bar(ground(noise=0.01), values=np.array(LAND) * 0.75, at=(160, 126))
    before = bar(ditch, at=(160, 120))
    assert [line.sign for line in lines_of(before)] == [1]
    assert [line.sign for line in lines_of(ditch)] == [-1]
    assert new_of(before, ditch) == []


def test_line_under_haze_before_is_not_new():
    clear = bar(ground(), values=np.array(LAND) * 0.75 + np.array(SHELL) * 0.25)
    hazy = clear * 0.45 + 0.09
    assert lines_of(hazy, THRESH * sh.BEFORE_SHARE) == [] and len(lines_of(clear)) == 1
    assert new_of(hazy, clear) == []


def test_line_across_an_old_one_is_new_whole():
    before = bar(ground(seed=1), 0, length=400)
    (line,) = new_of(before, bar(bar(ground(), 0, length=400), 90, length=300))
    assert abs(line.length_m - 300) <= 30


def test_extension_of_an_old_line_is_new_by_the_part_added():
    before = bar(ground(seed=1), length=300, at=(100, 120))
    (line,) = new_of(before, bar(ground(), length=500, at=(140, 120)))
    assert abs(line.length_m - 200) <= 30 and line.coords[:, 0].min() > 150


@pytest.mark.parametrize("shift", [12, -12])
def test_moved_waterline_is_not_new(shift):
    before, after = half(ground(seed=1), WATER, 160), half(ground(), WATER, 160 + shift)
    assert new_of(before, after) == []


@pytest.mark.parametrize("shift", [12, -12])
def test_moved_strip_along_the_waterline_is_not_new(shift):
    def shore(seed, column):
        return bar(half(ground(seed=seed), WATER, column), 90, length=400, width=12, at=(column, 120))
    after = shore(0, 160 + shift)
    assert lines_of(after)  # the detector does see it, so the land and water test is what drops it
    assert new_of(shore(1, 160), after) == []


def test_strip_on_a_waterline_of_the_earlier_date_is_not_new():
    before, after = half(ground(seed=1), WATER, 160), bar(ground(), 90, at=(160, 120))
    assert lines_of(after) and new_of(before, after) == []


def test_canal_cut_in_marsh_is_new():
    (line,) = new_of(ground(seed=1), bar(ground(), 30, width=20, values=WATER))
    assert line.sign == -1


@pytest.mark.parametrize("cover", [LAND, WATER])
def test_road_across_one_cover_is_new(cover):
    (line,) = new_of(ground(cover, seed=1), bar(ground(cover), 30))
    assert line.sign == 1


def strip(cover, values, width, seed=0):
    return bar(ground(cover, seed=seed), 30, length=500, width=width, values=values)


@pytest.mark.parametrize("was,now", [(100, 20), (80, 15), (60, 10)])
@pytest.mark.parametrize("cover,values", [(LAND, WATER), (WATER, LAND)], ids=["creek", "spit"])
def test_strip_that_only_narrowed_is_not_new(cover, values, was, now):
    after = strip(cover, values, now)
    assert len(lines_of(after)) == 1
    assert new_of(strip(cover, values, was, seed=1), after) == []


@pytest.mark.parametrize("was", [45, 100])
def test_creek_that_narrowed_between_mud_banks_is_not_new(was):
    marsh, mud = (0.05, 0.07, 0.04, 0.16), (0.12, 0.12, 0.10, 0.13)
    after = bar(strip(marsh, mud, was), 30, length=500, width=15, values=WATER)
    assert lines_of(after) and new_of(strip(marsh, WATER, was, seed=1), after) == []


# Water whose near infrared is nearly as bright as its green: black, evenly grey, hazy, and bright with silt.
GREY_WATERS = [(0, 0, 0, 0), (0.02, 0.02, 0.02, 0.02), (0.06, 0.065, 0.05, 0.068), (0.09, 0.10, 0.07, 0.085)]
WET_MARSH = (0.06, 0.08, 0.05, 0.12)
MUD = (0.12, 0.12, 0.10, 0.13)


@pytest.mark.parametrize("water", GREY_WATERS)
def test_moved_strip_beside_grey_water_is_not_new(water):
    def shore(seed, column):
        return bar(half(ground(seed=seed), water, column), 90, length=400, width=12, at=(column, 120))
    after = shore(0, 172)
    assert lines_of(after) and new_of(shore(1, 160), after) == []


@pytest.mark.parametrize("water", GREY_WATERS)
def test_creek_of_grey_water_that_narrowed_is_not_new(water):
    assert new_of(strip(LAND, water, 80, seed=1), strip(LAND, water, 15)) == []


@pytest.mark.parametrize("water", GREY_WATERS)
def test_canal_and_road_that_change_the_cover_are_new(water):
    (canal,) = new_of(ground(seed=1), strip(LAND, water, 15))
    (road,) = new_of(ground(water, seed=1), strip(water, (0.25, 0.25, 0.22, 0.36), 15))
    assert canal.length_m > 450 and road.length_m > 450


def test_road_between_wet_marsh_and_dry_land_is_new():
    before, after = half(ground(seed=1), WET_MARSH, 160), half(ground(), WET_MARSH, 160)
    (line,) = new_of(before, bar(after, 90, length=400))
    assert line.length_m > 350


@pytest.mark.parametrize("water", [WATER] + GREY_WATERS)
@pytest.mark.parametrize("land,was,now", [(SHELL, 45, 15), (WET_MARSH, 100, 20), ((0.28, 0.30, 0.27, 0.38), 70, 10)],
                         ids=["shell", "marsh", "sand"])
def test_spit_of_any_land_that_narrowed_is_not_new(water, land, was, now):
    before, after = strip(water, land, was, seed=1), strip(water, land, now)
    # Marsh in hazy water is too faint for the threshold used elsewhere.
    assert lines_of(after, 0.08) and sh.new_lines(before, after, 2.5, 0.08) == []


@pytest.mark.parametrize("was", [45, 70, 100])
def test_black_creek_that_narrowed_between_mud_banks_is_not_new(was):
    marsh, black = (0.05, 0.07, 0.04, 0.16), (0, 0, 0, 0)
    after = bar(strip(marsh, MUD, was), 30, length=500, width=15, values=black)
    assert lines_of(after) and new_of(strip(marsh, black, was, seed=1), after) == []


def test_silty_creek_brighter_than_its_marsh_that_narrowed_is_not_new():
    marsh, silty = (0.05, 0.07, 0.04, 0.16), (0.12, 0.14, 0.10, 0.11)
    (line,) = lines_of(strip(marsh, silty, 15))
    assert line.sign == 1 and new_of(strip(marsh, silty, 70, seed=1), strip(marsh, silty, 15)) == []


# As dry as grey water by NDWI, and told from it by their near infrared.
PADS = {"asphalt": (0.08, 0.09, 0.09, 0.10), "limestone": (0.35, 0.38, 0.38, 0.42),
        "concrete": (0.28, 0.31, 0.32, 0.35)}


@pytest.mark.parametrize("pad", PADS.values(), ids=PADS)
@pytest.mark.parametrize("gap", [0, 5])
def test_road_beside_a_pad_is_new(pad, gap):
    # Beside a pale pad only a paler road stands out from both sides.
    road_values = SHELL if pad == PADS["asphalt"] else (0.55, 0.57, 0.55, 0.65)
    before, after = half(ground(seed=1), pad, 168), half(ground(), pad, 168)
    after = bar(after, 90, length=400, at=(168 - (gap + 5) / 2.5, 120), values=road_values)
    assert max(line.length_m for line in new_of(before, after) if line.sign == 1) > 350


@pytest.mark.parametrize("pad", PADS.values(), ids=PADS)
def test_ditch_across_a_pad_is_new(pad):
    assert total(new_of(ground(pad, seed=1), strip(pad, WATER, 15))) > 450


def test_pavement_is_told_from_water_by_near_infrared_not_green():
    pad = (0.07, 0.075, 0.07, 0.085)  # green is under WET_NIR and near infrared over it
    before, after = (half(ground(seed=seed, noise=0.005), pad, 168) for seed in (1, 0))
    after = bar(after, 90, length=400, at=(166, 120))
    assert max((line.length_m for line in new_of(before, after)), default=0) > 350


def test_road_past_a_small_pond_is_new_whole():
    def scene(seed):
        return bar(ground(seed=seed), 0, length=15, width=40, at=(160, 132), values=WATER)
    (line,) = new_of(scene(1), bar(scene(0), length=400))
    assert line.length_m > 370


@pytest.mark.parametrize("corner", [60, 200])  # most of the line on the shore, and most of it inland
def test_line_partly_on_a_moved_shore_is_new_by_its_inland_part(corner):
    def scene(seed, row):
        water = np.zeros((240, 320))
        water[row:, corner:] = 1
        return paint(ground(seed=seed), water, WATER)
    after = bar(scene(0, 134), 0, length=700, at=(160, 134))
    assert total(lines_of(after)) > 650
    inland = new_of(bar(scene(1, 120), 0, length=700, at=(160, 120)), after)
    assert all(line.coords[:, 0].max() <= corner + 10 for line in inland)
    start = 160 - 140  # where the line begins, in pixels
    assert abs(total(inland) - (corner - start) * 2.5) <= 35


@pytest.mark.parametrize("which", [0, 1])
def test_line_under_the_mask_of_either_date_is_not_new(which):
    pictures = [ground(seed=1), bar(ground(), 0)]
    pictures[which][:, 100:140, 60:260] = np.nan
    assert new_of(*pictures) == []


def test_new_lines_needs_equal_sizes():
    with pytest.raises(SharpenError, match="size"):
        new_of(ground(), ground(h=200))


# narrow

def test_grow_mask_covers_the_margin_round_cloud_and_shadow_only():
    scl = np.full((60, 60), 4, "uint8")
    scl[30, 30] = 9
    scl[0, 0] = 0
    out = sh.cloud_margin(scl)
    y, x = np.mgrid[0:60, 0:60]
    np.testing.assert_array_equal(out, np.hypot(y - 30, x - 30) * 10 <= sh.CLOUD_M)


ROAD_M = (500950, 3299000)  # inside the zone


def road(east=ROAD_M[0], width=2, value=0.25, base=0.1, rows=slice(None)):
    """A 200 px tile at 10 m with a north-south road."""
    refl = np.full((4, 200, 200), base)
    refl[3] = 0.25
    col = int((east - ORIGIN[0]) / 10)
    refl[:3, rows, col:col + width] = value
    return refl


@pytest.fixture
def narrow(pair, tmp_path, monkeypatch):
    pair.leads = tmp_path / "p.geojson"

    def status(model="lite", **entry):
        monkeypatch.setitem(sh.VALIDATION, model, entry)

    def go(*extra, before="b0", after="a1", zones=None, out=None, model="lite"):
        code = sh.main(["narrow", "--zones", str(zones or pair.zones), "--before", before, "--after", after,
                        "--model", model, "--out", str(out or pair.leads), *extra])
        if code == 0 and pair.leads.exists():
            pair.doc = json.loads(pair.leads.read_text())
        return code

    status(status="passed", thresh=0.15)
    pair.status, pair.go = status, go
    return pair


def test_validation_holds_the_test_result_and_the_threshold_it_was_scored_at():
    assert sh.VALIDATION == {"lite": {"status": "failed", "thresh": 0.12}, "full": {"status": "failed", "thresh": 0.06}}
    assert set(sh.VALIDATION) == set(sh.WEIGHTS) and sh.BICUBIC_THRESH == 0.08


@pytest.mark.parametrize("model", [None, "lite", "full"])
def test_narrow_as_shipped_reports_nothing(pair, tmp_path, monkeypatch, capsys, model):
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("fetched"))
    assert sh.main(["narrow", "--zones", str(pair.zones), "--before", "b0", "--after", "a1",
                    "--out", str(tmp_path / "p.geojson"), *(["--model", model] if model else [])]) == 0
    out = capsys.readouterr().out
    assert out.startswith("UNVALIDATED: not a finding") and "failed" in out and (model or "lite") in out
    assert not pair.loaded and outputs(tmp_path) == []


@pytest.mark.parametrize("model", ["lite", "full"])
def test_pair_still_ships_with_a_model_that_failed(pair, model):
    pair.scene("b0")
    pair.scene("a1")
    assert sh.VALIDATION[model]["status"] == "failed"
    assert pair.go("--model", model) == 0
    assert pair.loaded == [(model, False)] and pair.sidecar()["model"] == model


@pytest.mark.parametrize("model", ["lite", "full"])
@pytest.mark.parametrize("entry", [{"status": "untested", "thresh": None}, {"status": "failed", "thresh": 0.2},
                                   {"status": "passed", "thresh": None}])
def test_unvalidated_model_writes_nothing_and_does_no_work(narrow, monkeypatch, capsys, model, entry):
    narrow.status(model, **entry)
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("fetched"))
    assert narrow.go(model=model) == 0
    out = capsys.readouterr().out
    assert "UNVALIDATED: not a finding" in out and model in out
    assert (entry["status"] if entry["thresh"] or entry["status"] != "passed" else "threshold") in out
    assert not narrow.loaded and outputs(narrow.leads.parent) == []


def test_new_road_is_written_as_a_lead(narrow, capsys):
    narrow.scene("b0", refl=0.1 * np.array([1, 1, 1, 2.5])[:, None, None], date="2024-03-05")
    narrow.scene("a1", refl=road(), date="2024-10-09")
    assert narrow.go() == 0
    d = narrow.doc
    assert d["type"] == "FeatureCollection" and "leads, not findings" in d["notice"]
    assert d["model"] == "lite" and d["thresh"] == 0.15
    (f,) = d["features"]
    p = f["properties"]
    assert f["geometry"]["type"] == "LineString"
    xs, ys = sh.transform("EPSG:4326", UTM, *zip(*f["geometry"]["coordinates"]))
    # The road is two 10 m pixels wide from ROAD_M, so its centreline is 10 m east of that.
    assert abs(np.array(xs) - (ROAD_M[0] + 10)).max() <= 1
    # Only the part inside the 200 m zone, though the road runs through the whole tile.
    assert 190 <= p["length_m"] <= 225 and min(ys) >= 3298890 and max(ys) <= 3299110
    assert p["sign"] == "brighter" and p["contrast"] >= 0.15 and 10 <= p["width_m"] <= 30
    assert p["before"] == {"item": "b0", "date": "2024-03-05"}
    assert p["after"] == {"item": "a1", "date": "2024-10-09"}
    assert p["zone"] == [1] and p["zone_status"] == "checked"
    assert p["model"] == "lite" and "check NAIP or a ground photo" in p["check"]
    assert "10 m series agrees or NAIP shows it" in p["counts_only_if"]
    assert "1 lead" in capsys.readouterr().out


def test_east_west_road_is_drawn_at_its_northing(narrow):
    narrow.scene("b0", refl=road(value=0.1))
    narrow.scene("a1", refl=road().transpose(0, 2, 1))
    assert narrow.go() == 0
    (f,) = narrow.doc["features"]
    xs, ys = sh.transform("EPSG:4326", UTM, *zip(*f["geometry"]["coordinates"]))
    # The same tile turned: rows 97 and 98, so the centreline is 980 m south of the origin.
    assert abs(np.array(ys) - (ORIGIN[1] - 980)).max() <= 1 and max(xs) - min(xs) >= 190


def test_road_outside_the_zones_is_no_lead(narrow, capsys):
    narrow.scene("b0", refl=road(value=0.1))
    narrow.scene("a1", refl=road(east=501200))
    assert narrow.go() == 0
    assert narrow.doc["features"] == []
    assert "does not show that nothing changed" in capsys.readouterr().out


def test_road_with_a_short_part_inside_is_no_lead(narrow):
    narrow.scene("b0", refl=road(value=0.1))
    # The zone's rows are 90 to 110; this road reaches 40 m into it.
    narrow.scene("a1", refl=road(rows=slice(60, 94)))
    assert narrow.go() == 0 and narrow.doc["features"] == []


@pytest.mark.parametrize("cloudy", ["b0", "a1"])
def test_road_beside_cloud_of_either_date_is_no_lead(narrow, capsys, cloudy):
    classes = np.full((100, 100), 4)
    classes[30:70, 45:47] = 9  # 500880 to 500920 east; the road is at 500950
    narrow.scene("b0", refl=road(value=0.1), classes=classes if cloudy == "b0" else 4)
    narrow.scene("a1", refl=road(), classes=classes if cloudy == "a1" else 4)
    assert narrow.go() == 0
    assert narrow.doc["features"] == []
    out = capsys.readouterr().out
    assert "not checked" in out and "nothing changed" not in out
    (zone,) = narrow.doc["zones"]
    assert zone["status"] == "not checked" and zone["masked_share"] > 0.5


def test_each_zone_says_whether_it_was_checked(narrow, tmp_path, capsys):
    classes = np.full((100, 100), 4)
    classes[:, 80:] = 8
    narrow.scene("b0", refl=road(value=0.1))
    narrow.scene("a1", refl=road(), classes=classes)
    zones = write_zones(tmp_path / "two.geojson", [ring(*ZONE_M)], [ring(501650, 3298900, 501750, 3299100)])
    assert narrow.go(zones=zones) == 0
    assert [z["status"] for z in narrow.doc["zones"]] == ["checked", "not checked"]
    assert len(narrow.doc["features"]) == 1
    out = capsys.readouterr().out
    assert "zone 1: 0.0% masked" in out and "zone 2: 100.0% masked" in out


def test_lead_names_its_zones_and_whether_they_were_checked(narrow, tmp_path):
    classes = np.full((100, 100), 4)
    classes[30:70, 57:62] = 9  # 501120 to 501220 east: masks most of zone 3 but not the road at 500950
    narrow.scene("b0", refl=road(value=0.1))
    narrow.scene("a1", refl=road(), classes=classes)
    zones = write_zones(tmp_path / "three.geojson", [ring(501400, 3298900, 501500, 3299100)],
                        [ring(500900, 3298700, 500980, 3298900)], [ring(500940, 3298900, 501200, 3299100)])
    assert narrow.go(zones=zones) == 0
    assert [z["status"] for z in narrow.doc["zones"]] == ["checked", "checked", "not checked"]
    (f,) = narrow.doc["features"]
    assert f["properties"]["zone"] == [2, 3] and f["properties"]["zone_status"] == "not checked"


def test_nothing_visible_in_any_zone_exits_3(narrow, capsys):
    narrow.scene("b0")
    narrow.scene("a1", classes=9)
    assert narrow.go() == 3
    assert "nothing usable" in capsys.readouterr().err and not narrow.leads.exists()


@pytest.mark.parametrize("case", ["same", "swapped", "grid", "suffix", "zones", "folder"])
def test_narrow_refuses_what_pair_refuses(narrow, tmp_path, monkeypatch, capsys, case):
    narrow.scene("b0", date="2024-10-09" if case == "swapped" else "2024-03-05")
    narrow.scene("a1")
    if case == "grid":
        real = sh.read_crop
        monkeypatch.setattr(sh, "read_crop", lambda item, *a, **k: dataclasses.replace(
            real(item, *a, **k), **({"crs": "EPSG:32616"} if item == "a1" else {})))
    zones = narrow.zones.read_text()
    kwargs = {"same": {"after": "b0"}, "suffix": {"out": tmp_path / "p.png"}, "zones": {"out": narrow.zones},
              "folder": {"out": tmp_path / "no" / "p.geojson"}}.get(case, {})
    assert narrow.go(**kwargs) == 3
    assert capsys.readouterr().err and outputs(tmp_path) == [] and narrow.zones.read_text() == zones


def test_failed_write_leaves_no_leads_file(narrow, tmp_path, monkeypatch):
    narrow.scene("b0", refl=road(value=0.1))
    narrow.scene("a1", refl=road())

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(sh.os, "replace", full)
    assert narrow.go() == 3 and outputs(tmp_path) == []


# score

ROW = {"id": "x", "kind": "line", "coords": [(120, 120), (200, 120)]}  # 200 m along the row that `bar` paints on
PATCH = {"id": "e", "kind": "empty", "coords": [(100, 60), (220, 60), (220, 180), (100, 180)]}  # 300 m square


def truth_line(length, angle=0, at=(160, 120)):
    dx, dy = np.cos(np.radians(angle)) * length / 5, np.sin(np.radians(angle)) * length / 5
    return {**ROW, "coords": [(at[0] - dx, at[1] - dy), (at[0] + dx, at[1] + dy)]}


def score(img, truth):
    return sh.score(img, truth, THRESH)


@pytest.mark.parametrize("angle", [0, 40, 90])
@pytest.mark.parametrize("offset,hit", [(0, True), (5, True), (10, False)])
def test_hit_must_lie_within_the_tolerance(angle, offset, hit):
    a = np.radians(angle)
    at = (160 - np.sin(a) * offset / 2.5, 120 + np.cos(a) * offset / 2.5)
    out = score(bar(ground(), angle, at=at), truth_line(200, angle))
    assert out["result"] == ("hit" if hit else "miss")
    assert out["covered"] > 0.9 if hit else out["covered"] < 0.1


@pytest.mark.parametrize("angle,hit", [(10, True), (20, False)])
def test_hit_must_run_the_same_way(angle, hit):
    # So short that the detected line is within the tolerance over most of it at either angle.
    out = score(bar(ground(), angle), truth_line(64))
    assert out["result"] == ("hit" if hit else "miss")


@pytest.mark.parametrize("share,hit", [(0.4, False), (0.6, True)])
def test_hit_must_cover_half(share, hit):
    out = score(bar(ground(), length=share * 250, at=(140, 120)), truth_line(250, at=(140, 120)))
    assert out["result"] == ("hit" if hit else "miss") and abs(out["covered"] - share) < 0.08


def test_two_fragments_that_reach_half_only_together_are_a_miss():
    img = bar(bar(ground(), length=80, at=(124, 120)), length=80, at=(196, 120))
    assert len(lines_of(img)) == 2
    out = score(img, truth_line(260))
    assert out["result"] == "miss" and 0.25 < out["covered"] < 0.4


def test_end_of_a_line_covers_nothing_beyond_it():
    line = np.stack([np.arange(100, 141), np.full(41, 120)], 1).astype(float)
    assert sh._covered(line, [(140.5, 120), (180, 120)], 2.5) == 0
    assert sh._covered(line, [(100, 120), (180, 120)], 2.5) == pytest.approx(0.5, abs=0.01)


def test_curved_line_is_compared_by_its_direction_at_each_place():
    t = np.radians(np.arange(0, 91, 1.5))
    arc = np.stack([100 + 60 * np.cos(t), 100 + 60 * np.sin(t)], 1)
    assert sh._covered(arc, arc[::6], 2.5) > 0.95
    chord = np.linspace(arc[0], arc[-1], 60)
    assert sh._covered(arc, chord, 2.5) < 0.2


@pytest.mark.parametrize("x,length,false", [
    (102, 200, False),  # 5 m inside the edge, all in the rim
    (98, 200, False),   # outside
    (110, 200, True),   # 25 m inside the edge
    (160, 100, True)])
def test_false_feature_ignores_the_rim(x, length, false):
    img = bar(ground(), 90, length=length, at=(x, 120))
    assert len(lines_of(img)) == 1
    assert score(img, PATCH)["result"] == ("false" if false else "clean")


@pytest.mark.parametrize("reach,false", [(20, False), (60, True)])  # metres past the patch's edge
def test_line_from_outside_is_false_by_its_length_inside(reach, false):
    img = bar(ground(), length=150, at=(100 + (reach - 75) / 2.5, 120))
    assert len(lines_of(img)) == 1
    assert score(img, PATCH)["result"] == ("false" if false else "clean")


INNER = 104  # pixels; the left and upper edge of PATCH without its rim


@pytest.mark.parametrize("start", [95.0, 95.3, 95.9])
@pytest.mark.parametrize("length,result", [(29.9, "clean"), (30.1, "false")])
def test_length_inside_is_measured_from_the_rim_itself(monkeypatch, start, length, result):
    end = INNER + length / 2.5
    x = np.append(np.arange(start, end, 1.2), end)
    line = sh.Line(np.stack([x, np.full(len(x), 120.0)], 1), 60.0, 10.0, 1.0, 1, "brightness")
    assert sh._length_inside(line.coords, PATCH["coords"], 2.5) == pytest.approx(length, abs=1e-6)
    monkeypatch.setattr(sh, "find_lines", lambda *args: [line])
    assert score(ground(), PATCH)["result"] == result


def test_step_across_a_corner_counts_though_both_its_ends_are_outside():
    step = np.array([(100.0, 70.0), (110.0, 60.0)])
    assert sh._length_inside(step, PATCH["coords"], 2.5) == pytest.approx(np.hypot(2, 2) * 2.5)


def test_stretches_inside_are_not_added_up_across_a_break():
    # In 20 m, out through the same edge, and in again 25 m.
    line = np.array([(100, 120), (112, 120), (100, 121), (100, 130), (114, 130)], float)
    assert sh._length_inside(line, PATCH["coords"], 2.5) == pytest.approx(
        (8 + np.hypot(8, 8 / 12)) * 2.5)
    assert sh._length_inside(line[2:], PATCH["coords"], 2.5) == pytest.approx(25)


def test_patch_corners_may_run_either_way_round():
    img = bar(ground(), length=100)
    for coords in (PATCH["coords"], PATCH["coords"][::-1]):
        assert score(img, {**PATCH, "coords": coords})["result"] == "false"


@pytest.mark.parametrize("truth", [ROW, PATCH])
def test_item_that_cannot_be_searched_is_missing(truth):
    img = bar(ground(), length=200)
    img[:, :, :170] = np.nan
    assert score(img, truth)["result"] == "masked"
    img[:] = np.nan
    assert score(img, truth)["result"] == "masked"


def test_item_masked_in_part_is_scored_and_says_how_much():
    img = bar(ground(), length=200)
    img[:, :, :130] = np.nan
    out = score(img, ROW)
    assert out["result"] == "hit" and 0.1 < out["masked_share"] < 0.3


def test_interval_is_clopper_pearson():
    # Published table values for 95 %.
    for (k, n), want in {(0, 10): (0, 0.3085), (10, 10): (0.6915, 1), (5, 10): (0.1871, 0.8129),
                         (8, 10): (0.4439, 0.9748), (1, 20): (0.0013, 0.2487)}.items():
        assert sh.interval(k, n) == pytest.approx(want, abs=1e-4)
    assert sh.interval(0, 0) is None


def outcome(hits, false, lines=40, patches=30, model="bicubic"):
    """A result on the whole test split, of which `lines` and `patches` items were scored and the rest masked."""
    items = [{"id": "l%d" % i, "kind": "line", "result": "masked" if i >= lines else "hit" if i < hits else "miss"}
             for i in range(sh.TEST_ITEMS["line"])]
    items += [{"id": "p%d" % i, "kind": "empty",
               "result": "masked" if i >= patches else "false" if i < false else "clean"}
              for i in range(sh.TEST_ITEMS["empty"])]
    frozen = sh.BICUBIC_THRESH if model == "bicubic" else sh.VALIDATION[model]["thresh"]
    # As read back from its file.
    return json.loads(json.dumps({
        "model": model, "thresh": frozen, "split": "test", "truth_sha256": sh.TEST_SHA256, "crops_sha256": "c",
        "versions": {"sharpen.py": "v"}, "items": items, "overall": sh.tally(items)}))


@pytest.mark.parametrize("model,bicubic,verdict", [
    ((32, 3), (31, 3), "PASS"),    # exactly 0.8, above bicubic, exactly 0.1, equal false features
    ((31, 3), (30, 3), "FAIL"),    # under 0.8
    ((32, 3), (32, 3), "FAIL"),    # hits equal to bicubic
    ((32, 4), (31, 4), "FAIL"),    # over 0.1
    ((32, 3), (31, 2), "FAIL"),    # more false features than bicubic
    ((40, 0), (39, 0), "PASS")])
def test_rule_at_its_edges(model, bicubic, verdict):
    assert sh.s1_verdict(outcome(*model, model="lite"), outcome(*bicubic)) == verdict


@pytest.mark.parametrize("lines,patches,verdict", [(30, 30, "PASS"), (29, 30, "INCOMPLETE"), (30, 29, "INCOMPLETE")])
def test_rule_needs_thirty_of_each(lines, patches, verdict):
    # 24 of 30 is 0.8 and 3 of 30 is 0.1, which floating point must not turn into a failure.
    results = [outcome(hits, 3 if patches == 30 else 2, lines, patches, model)
               for hits, model in ((24, "lite"), (23, "bicubic"))]
    assert sh.s1_verdict(*results) == verdict


def retally(result):
    result["overall"] = json.loads(json.dumps(sh.tally(result["items"])))


def drop_items(result):
    result["items"] = [item for item in result["items"] if item["id"] not in ("l0", "p0")]
    retally(result)


def repeat_item(result):
    result["items"][1] = dict(result["items"][0])
    retally(result)


def swap_kinds(result):
    result["items"][0]["result"], result["items"][-1]["result"] = "clean", "hit"
    retally(result)


def unread(result):
    result["items"][-1]["result"] = "unreadable"


REFUSED = {
    "truth": (lambda r: r.update(truth_sha256="u"), "truth"),
    "split": (lambda r: r.update(split="tune"), "split"),
    "threshold": (lambda r: r.update(thresh=0.99), "threshold"),
    "tally": (lambda r: r["overall"].update(hits=r["overall"]["hits"] + 1), "overall"),
    "without": (drop_items, "items"),
    "repeated": (repeat_item, "items"),
    "kinds": (swap_kinds, "items"),
    "unreadable": (unread, "read"),
    "no crops": (lambda r: r.update(crops_sha256=None), "crop"),
    "no version": (lambda r: r.update(versions={"sharpen.py": None}), "sharpen.py"),
    "nothing": (lambda r: r.clear(), "result")}


@pytest.mark.parametrize("which", [(0,), (1,), (0, 1)], ids=["model", "bicubic", "both"])
@pytest.mark.parametrize("name", REFUSED)
def test_rule_refuses_what_is_not_the_registered_test(name, which):
    change, word = REFUSED[name]
    results = [outcome(32, 3, model="lite"), outcome(31, 3)]
    for i in which:
        change(results[i])
    with pytest.raises(SharpenError, match=word):
        sh.s1_verdict(*results)


@pytest.mark.parametrize("key,value,word", [("crops_sha256", "d", "crop"),
                                            ("versions", {"sharpen.py": "w"}, "sharpen.py")])
def test_rule_refuses_two_results_made_differently(key, value, word):
    with pytest.raises(SharpenError, match=word):
        sh.s1_verdict(outcome(32, 3, model="lite"), {**outcome(31, 3), key: value})


def test_rule_refuses_two_results_of_one_kind():
    for pair_of in (("lite", "lite"), ("bicubic", "bicubic"), ("bicubic", "lite")):
        with pytest.raises(SharpenError, match="bicubic"):
            sh.s1_verdict(*(outcome(32, 3, model=m) for m in pair_of))


def test_rule_refuses_results_with_other_items_masked():
    with pytest.raises(SharpenError, match="items"):
        sh.s1_verdict(outcome(32, 3, model="lite"), outcome(31, 3, patches=31))


def test_threshold_is_the_lowest_from_which_the_rate_stays_low():
    curve = [{"thresh": t, "false_rate": r} for t, r in
             [(0.02, 0.5), (0.03, 0.04), (0.04, 0.06), (0.05, 0.05), (0.06, 0.0)]]
    assert sh.choose_threshold(curve) == 0.05
    with pytest.raises(SharpenError):
        sh.choose_threshold(curve[:3])


# validate

@pytest.fixture
def check(pair, tmp_path):
    """Run `validate` on two scenes: one with a road, one with nothing."""
    ground_m = (500700, 3298850, 501000, 3299150)

    def feature(name, kind, item, geometry, area="marsh", split="tune"):
        return {"type": "Feature", "geometry": geometry,
                "properties": {"id": name, "kind": kind, "area": area, "split": split, "s2_item": item}}

    def line(east):
        w, s, e, n = lonlat(east, 3298900, east + 0.001, 3299100)
        return {"type": "LineString", "coordinates": [[w, s], [w, n]]}

    patch = {"type": "Polygon", "coordinates": [ring(*ground_m)]}
    pair.scene("road", road())
    pair.scene("bare", 0.1)
    pair.scene("cloudy", 0.1, classes=9)
    middle = ROAD_M[0] + 10  # of its two columns
    pair.features = [
        feature("on", "line", "road", line(middle)), feature("off", "line", "road", line(middle - 100)),
        feature("dark", "line", "cloudy", line(middle), "fields"),
        feature("bad", "empty", "road", {"type": "Polygon", "coordinates": [ring(500850, 3298850, 501150, 3299150)]}),
        feature("good", "empty", "bare", patch, "fields")]
    pair.truth, pair.out = tmp_path / "truth.geojson", tmp_path / "r.json"

    def go(*extra, model="lite"):
        pair.truth.write_text(json.dumps({"type": "FeatureCollection", "features": pair.features}))
        code = sh.main(["validate", "--truth", str(pair.truth), "--model", model, "--out", str(pair.out), *extra])
        if code == 0:
            pair.doc = json.loads(pair.out.read_text())
        return code

    def fresh(*extra, **kwargs):
        pair.out.unlink(missing_ok=True)
        return go(*extra, **kwargs)

    def save(path):
        pair.truth.write_text(json.dumps({"type": "FeatureCollection", "features": pair.features}))
        return sh.main(["validate", "--truth", str(pair.truth), "--save-crops", str(path)])

    pair.far = feature("far", "line", "a", line(505000), "fields")  # outside its scene
    pair.go, pair.fresh, pair.save, pair.crops = go, fresh, save, tmp_path / "crops.npz"
    return pair


@pytest.mark.parametrize("model", ["lite", "bicubic"])
def test_validate_scores_each_item_and_names_what_is_missing(check, capsys, model):
    before = json.dumps(sh.VALIDATION)
    assert check.go("--thresh", "0.15", model=model) == 0
    assert {i["id"]: i["result"] for i in check.doc["items"]} == {
        "on": "hit", "off": "miss", "dark": "masked", "bad": "false", "good": "clean"}
    overall = check.doc["overall"]
    assert [overall[k] for k in ("hits", "lines", "false", "patches")] == [1, 2, 1, 2]
    assert overall["missing"] == ["dark"] and overall["hit_rate"] == 0.5
    assert check.doc["areas"]["fields"]["lines"] == 0 and check.doc["areas"]["fields"]["hit_rate"] is None
    assert check.doc["truth_sha256"] == hashlib.sha256(check.truth.read_bytes()).hexdigest()
    assert check.doc["thresh"] == 0.15 and check.doc["model"] == model
    assert (check.doc["weights_sha256"] is None) == (model == "bicubic") == (check.loaded == [])
    assert "sharpen.py" in check.doc["versions"] and str(check.truth.parent) not in check.out.read_text()
    out = capsys.readouterr().out
    assert "INCOMPLETE" in out and "dark" in out and "95 %" in out
    assert "PASS" not in out and json.dumps(sh.VALIDATION) == before


def test_validate_uses_the_threshold_kept_for_the_image_type(check):
    for model, want in (("lite", sh.VALIDATION["lite"]["thresh"]), ("bicubic", sh.BICUBIC_THRESH)):
        assert check.fresh(model=model) == 0 and check.doc["thresh"] == want


def test_validate_also_scores_without_named_items(check, capsys):
    assert check.go("--thresh", "0.15", "--without", "off,bad") == 0
    without = check.doc["without"]
    assert without["ids"] == ["off", "bad"]
    assert [without[k] for k in ("hits", "lines", "false", "patches")] == [1, 1, 0, 1]
    assert check.doc["overall"]["lines"] == 2 and "without off, bad" in capsys.readouterr().out
    assert check.fresh("--without", "nobody") == 3


def test_tune_prints_and_keeps_the_whole_curve(check, capsys):
    check.features = [f for f in check.features if f["properties"]["id"] in ("on", "good")]
    assert check.go("--tune") == 0
    curve = check.doc["curve"]
    assert [p["thresh"] for p in curve] == [round(0.02 + 0.01 * i, 2) for i in range(59)]
    assert check.doc["thresh"] == 0.02 and curve[0]["hits"] == 1
    assert capsys.readouterr().out.count("\n") >= 59


def test_each_image_type_has_a_threshold_from_the_grid():
    assert {entry["thresh"] for entry in sh.VALIDATION.values()} | {sh.BICUBIC_THRESH} <= set(sh.GRID)


def test_tune_refuses_the_test_split_before_reading_anything(check, monkeypatch, capsys):
    check.features[0]["properties"]["split"] = "test"
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("fetched"))
    assert check.go("--tune") == 3 and "tune" in capsys.readouterr().err


@pytest.mark.parametrize("break_it", [
    lambda f: f[0]["properties"].pop("s2_item"), lambda f: f[0]["properties"].update(kind="blob"),
    lambda f: f[0]["properties"].update(id="off"), lambda f: f[0].update(geometry=f[4]["geometry"]),
    lambda f: f.clear()])
def test_unusable_truth_file_exits_3(check, break_it, capsys):
    break_it(check.features)
    assert check.go() == 3 and "truth file" in capsys.readouterr().err


def no_network(monkeypatch):
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("fetched"))


def test_item_that_cannot_be_read_stops_the_score_and_is_named(check, capsys):
    check.features += [check.far]
    assert check.go("--thresh", "0.15") == 3
    out, err = capsys.readouterr()
    assert "far" in err and "dark" not in err and "hits" not in out and not check.out.exists()


def test_scoring_from_saved_crops_needs_no_network_and_changes_nothing(check, monkeypatch):
    assert check.go("--thresh", "0.15") == 0
    direct = check.doc
    assert check.save(check.crops) == 0 and check.loaded == [("lite", False)]
    no_network(monkeypatch)
    assert check.fresh("--thresh", "0.15", "--crops", str(check.crops)) == 0
    assert check.doc["items"] == direct["items"] and check.doc["overall"] == direct["overall"]
    assert direct["crops_sha256"] is None
    assert check.doc["crops_sha256"] == hashlib.sha256(check.crops.read_bytes()).hexdigest()


def test_crops_are_saved_all_or_none(check, capsys):
    check.features += [check.far]
    before = set(check.crops.parent.iterdir())
    assert check.save(check.crops) == 3 and "far" in capsys.readouterr().err
    assert set(check.crops.parent.iterdir()) - before <= {check.truth}


def test_failed_write_leaves_no_crop_file(check, monkeypatch):
    def broken(f, **arrays):
        f.write(b"half")
        raise OSError("disk full")
    check.truth.write_text("")
    before = set(check.crops.parent.iterdir())
    monkeypatch.setattr(sh.np, "savez_compressed", broken)
    assert check.save(check.crops) == 3 and set(check.crops.parent.iterdir()) == before


def test_crop_file_holds_nothing_that_runs_when_loaded(check):
    assert check.save(check.crops) == 0
    with np.load(check.crops, allow_pickle=False) as f:
        assert not any(f[name].dtype.hasobject for name in f.files)


def test_crops_of_another_truth_file_are_refused(check, capsys):
    assert check.save(check.crops) == 0
    check.features.pop()
    assert check.go("--crops", str(check.crops)) == 3 and "truth file" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["text", "pickle", "empty"])
def test_unusable_crop_file_is_refused(check, capsys, content):
    if content == "pickle":
        np.savez(check.crops, about=np.array([{"a": 1}], dtype=object))
    else:
        check.crops.write_text("not crops" if content == "text" else "")
    assert check.go("--crops", str(check.crops)) == 3 and "crop file" in capsys.readouterr().err


def test_results_and_crops_are_never_replaced(check, monkeypatch, capsys):
    no_network(monkeypatch)
    for path, run in ((check.out, check.go), (check.crops, lambda: check.save(check.crops))):
        path.write_text("kept")
        assert run() == 3 and "exists" in capsys.readouterr().err and path.read_text() == "kept"


def test_threshold_cannot_be_given_for_the_test_split(check, monkeypatch, capsys):
    for f in check.features:
        f["properties"]["split"] = "test"
    no_network(monkeypatch)
    assert check.go("--thresh", "0.15") == 3 and "--thresh" in capsys.readouterr().err and check.loaded == []


@pytest.mark.parametrize("extra", [["--model", "lite"], ["--crops", "c.npz"], ["--out", "r.json"], ["--tune"],
                                   ["--thresh", "0.1"], ["--without", "on"]])
def test_saving_crops_takes_no_scoring_option(check, monkeypatch, capsys, extra):
    check.go()
    no_network(monkeypatch)
    assert sh.main(["validate", "--truth", str(check.truth), "--save-crops", str(check.crops), *extra]) == 3
    assert "--save-crops" in capsys.readouterr().err and not check.crops.exists()


def test_scoring_needs_a_model(check, capsys):
    check.go()
    assert sh.main(["validate", "--truth", str(check.truth)]) == 3 and "--model" in capsys.readouterr().err


def test_output_over_the_truth_file_is_refused_by_its_name(check, tmp_path, capsys):
    check.go()
    truth = tmp_path / "truth.json"
    truth.write_bytes(check.truth.read_bytes())
    assert sh.main(["validate", "--truth", str(truth), "--model", "bicubic", "--out", str(truth)]) == 3
    assert "truth file" in capsys.readouterr().err


def test_reads_give_up_on_a_host_that_does_not_answer(tiles, monkeypatch):
    seen, real = [], rasterio.open

    def spy(*args, **kwargs):
        seen.append(rasterio.env.getenv())
        return real(*args, **kwargs)
    monkeypatch.setattr(sh.rasterio, "open", spy)
    read_crop("a", INSIDE)
    assert len(seen) == 5
    for env in seen:
        assert 0 < int(env["GDAL_HTTP_CONNECTTIMEOUT"]) <= 30 and 0 < int(env["GDAL_HTTP_TIMEOUT"]) <= 120


@pytest.mark.parametrize("given", [[], ["--crops"], ["--out"]])
def test_test_split_is_scored_only_from_saved_crops_into_a_file(check, monkeypatch, capsys, given):
    for f in check.features:
        f["properties"]["split"] = "test"
    assert check.save(check.crops) == 0  # which scores nothing, and so needs neither
    no_network(monkeypatch)
    paths = {"--crops": check.crops, "--out": check.out}
    extra = [str(part) for option in given for part in (option, paths[option])]
    assert sh.main(["validate", "--truth", str(check.truth), "--model", "bicubic", *extra]) == 3
    out, err = capsys.readouterr()
    assert "--crops and --out" in err and "hits" not in out and not check.out.exists()
    both = [str(part) for option in paths for part in (option, paths[option])]
    assert sh.main(["validate", "--truth", str(check.truth), "--model", "bicubic", *both]) == 0
