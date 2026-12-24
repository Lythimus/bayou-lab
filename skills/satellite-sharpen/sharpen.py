#!/usr/bin/env python3
"""Sharpen Sentinel-2 L2A crops from 10 m to 2.5 m.

    sharpen.py pair --zones Z.geojson --before ITEM --after ITEM --out P.png
    sharpen.py narrow --zones Z.geojson --before ITEM --after ITEM --out leads.geojson
    sharpen.py validate --truth T.geojson --save-crops C.npz
    sharpen.py validate --truth T.geojson --model lite|full|bicubic --crops C.npz --out R.json

Bands come from Microsoft Planetary Computer (keyless) as windows of the tile's own UTM grid, so two scenes of one
area line up pixel for pixel without resampling.

torch, sen2sr and safetensors are imported only where a model is loaded, so everything else runs without them.
"""
import argparse
import hashlib
import http.client
import io
import json
import math
import os
import platform
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from fractions import Fraction
from importlib import metadata
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, median_filter
from scipy.spatial import cKDTree
from scipy.special import betaincinv

PC = "https://planetarycomputer.microsoft.com/api"
COLLECTION = "sentinel-2-l2a"
UA = {"User-Agent": "bayou-satellite-sharpen"}
BANDS = ("B04", "B03", "B02", "B08")  # the channel order the model takes and returns
RES = 10
# Scene classes that are not ground: no data, saturated or defective, cloud shadow, cloud (medium, high), cirrus.
SCL_HIDDEN = (0, 1, 3, 8, 9, 10)

SCALE = 4
TILE = 128  # input pixels; both networks and their frequency mask are fixed to this size
MARGIN = 16  # input pixels mirrored around the crop, so no crop border is an unblended tile border
BATCH = 4   # tiles held in the network at once, so memory does not grow with the crop
CACHE = Path.home() / ".cache" / "bayou-lab" / "satellite-sharpen"
GATE_BYTES = 50_000_000
PINS = "--with sen2sr==0.8.5 --with torch==2.15.0 --with safetensors"
REVISION = "469e9b3a049f9320ba66b3a39b9655dbd31480b3"


def _pinned(folder, size, sha256):
    url = "https://huggingface.co/tacofoundation/SEN2SR/resolve/%s/%s/NonReference_RGBN_x4/" % (REVISION, folder)
    return {"revision": REVISION, "files": {
        "model.safetensor": {"url": url + "model.safetensor", "bytes": size, "sha256": sha256},
        "hard_constraint.safetensor": {
            "url": url + "hard_constraint.safetensor", "bytes": 1048656,
            "sha256": "fbad981519066387c413ead1d6af7ef3e0d2947c34147ba90163fc79ae539239"},
    }}


WEIGHTS = {
    "lite": _pinned("SEN2SRLite", 2308216, "479aa796d5068d0b1206118ccbca27bd3223df0214db1a9b31a1e18349ed1c7e"),
    "full": _pinned("SEN2SR", 55189944, "11e551b03663e873c5dcd4f02ec3fc8cdfa41ef46677540295ee4c6686ddc854"),
}


class SharpenError(Exception):
    pass


@dataclass
class Crop:
    refl: np.ndarray    # (4, H, W) reflectance in BANDS order, NaN where there is no data
    scl: np.ndarray     # (H, W) scene classification on the same 10 m grid, 0 where there is no data
    transform: Affine
    crs: str
    item: str
    date: str
    baseline: str


def offset_dn(baseline):
    """The digital number to subtract before scaling: processing baseline 04.00 added 1000 to every L2A value."""
    try:
        version = float(baseline)
    except (TypeError, ValueError):
        # Guessing would shift reflectance by 0.1, which reads as change between two dates.
        raise SharpenError("scene has no readable processing baseline: %r" % (baseline,))
    return 1000 if version >= 4.0 else 0


def to_reflectance(dn, baseline):
    out = (dn.astype("float32") - offset_dn(baseline)) / np.float32(10000)
    out = np.clip(out, 0, None)
    out[dn == 0] = np.nan
    return out


def masked(crop):
    """The crop's reflectance with cloud, shadow and bad pixels blanked, so none of them is sharpened into shapes."""
    out = crop.refl.copy()
    out[:, np.isin(crop.scl, SCL_HIDDEN)] = np.nan
    return out


def same_ground(a, b):
    """Raise unless the two crops cover the same pixels of the same grid."""
    if a.crs != b.crs:
        raise SharpenError("CRS differ: %s is %s, %s is %s; the scenes are in different UTM zones, so choose two "
                           "from the same tile" % (a.item, a.crs, b.item, b.crs))
    if not a.transform.almost_equals(b.transform, precision=1e-6):
        raise SharpenError("grid offset: %s starts at (%.1f, %.1f) with %g m pixels, %s at (%.1f, %.1f) with %g m"
                           % (a.item, a.transform.c, a.transform.f, a.transform.a,
                              b.item, b.transform.c, b.transform.f, b.transform.a))
    if a.refl.shape != b.refl.shape or a.scl.shape != b.scl.shape:
        raise SharpenError("size differs: %s is %dx%d pixels, %s is %dx%d"
                           % ((a.item,) + a.scl.shape[::-1] + (b.item,) + b.scl.shape[::-1]))


def _get_json(url, tries=3):
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = "HTTP %s" % e.code
            if e.code < 500 and e.code != 429:
                break
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
            last = str(e)
        if attempt + 1 < tries:
            time.sleep(2 ** attempt)
    raise SharpenError("%s: %s" % (url, last))


def _field(doc, *keys):
    """A nested value of a catalogue reply, which is outside input and may lack it."""
    try:
        for key in keys:
            doc = doc[key]
    except (KeyError, TypeError):
        raise SharpenError("catalogue reply has no %s" % ".".join(keys)) from None
    return doc


def _check_grid(src, name, res, crs, origin_x, origin_y):
    """Window offsets are computed once from B04, so an asset on any other grid would be read from other ground."""
    want = Affine(res, 0, origin_x, 0, -res, origin_y)
    if src.crs != crs or not src.transform.almost_equals(want, precision=1e-6):
        raise SharpenError("%s is off the expected grid: %g m pixels from (%.1f, %.1f) in %s, expected %g m from "
                           "(%.1f, %.1f) in %s" % (name, src.transform.a, src.transform.c, src.transform.f, src.crs,
                                                   res, origin_x, origin_y, crs))


def _read_window(src, row, col, height, width):
    """A window of band 1, zero (no data) wherever it runs past the tile."""
    out = np.zeros((height, width), dtype=src.dtypes[0])
    r0, r1 = max(row, 0), min(row + height, src.height)
    c0, c1 = max(col, 0), min(col + width, src.width)
    if r0 < r1 and c0 < c1:
        out[r0 - row:r1 - row, c0 - col:c1 - col] = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    return out


def read_crop(item_id, bbox, pad_m=200):
    """Read the four 10 m bands and the scene classification over a lon/lat (west, south, east, north) box.

    The window is snapped outward to whole multiples of 10 m in UTM coordinates, not to the box's own corner, so any
    two scenes in one UTM zone return identical grids. Where it runs past the tile the pixels are no data: trimming
    the window instead would give the two dates different ground.
    """
    west, south, east, north = bbox
    if not (west < east and south < north):
        raise SharpenError("bbox must be (west, south, east, north) in degrees, got %r" % (tuple(bbox),))
    item = _get_json("%s/stac/v1/collections/%s/items/%s" % (PC, COLLECTION, item_id))
    baseline = _field(item, "properties").get("s2:processing_baseline", "")
    offset_dn(baseline)
    date = _field(item, "properties", "datetime")[:10]
    hrefs = {asset: _field(item, "assets", asset, "href") for asset in BANDS + ("SCL",)}
    token = _field(_get_json("%s/sas/v1/token/%s" % (PC, COLLECTION)), "token")

    def href(asset):
        return hrefs[asset] + "?" + token if token else hrefs[asset]

    try:
        # GDAL waits without end by default, which on a network that blocks the image host looks like slow work.
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=3, GDAL_HTTP_RETRY_DELAY=1,
                          GDAL_HTTP_CONNECTTIMEOUT=15, GDAL_HTTP_TIMEOUT=60):
            bands = []
            for i, band in enumerate(BANDS):
                with rasterio.open(href(band)) as src:
                    if i == 0:
                        crs, origin_x, origin_y = src.crs, src.transform.c, src.transform.f
                        if origin_x % RES or origin_y % RES:
                            raise SharpenError("%s is off the %d m grid: origin (%.1f, %.1f)"
                                               % (band, RES, origin_x, origin_y))
                        left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox)
                        left = math.floor((left - pad_m) / RES) * RES
                        bottom = math.floor((bottom - pad_m) / RES) * RES
                        right = math.ceil((right + pad_m) / RES) * RES
                        top = math.ceil((top + pad_m) / RES) * RES
                        col, row = round((left - origin_x) / RES), round((origin_y - top) / RES)
                        width, height = round((right - left) / RES), round((top - bottom) / RES)
                        if col >= src.width or row >= src.height or col + width <= 0 or row + height <= 0:
                            raise SharpenError("bbox does not overlap the tile of %s" % item_id)
                    _check_grid(src, band, RES, crs, origin_x, origin_y)
                    bands.append(_read_window(src, row, col, height, width))
            with rasterio.open(href("SCL")) as src:
                _check_grid(src, "SCL", 2 * RES, crs, origin_x, origin_y)
                # Each 20 m class pixel holds exactly four 10 m pixels, so nearest is an integer halving.
                rows = np.arange(row, row + height) // 2
                cols = np.arange(col, col + width) // 2
                coarse = _read_window(src, rows[0], cols[0], rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1)
                scl = coarse[np.ix_(rows - rows[0], cols - cols[0])]
    except rasterio.errors.RasterioError as e:
        # GDAL quotes the signed URL in its messages.
        msg = str(e).replace(token, "<token>") if token else str(e)
        raise SharpenError("could not read %s: %s" % (item_id, msg)) from None

    return Crop(refl=to_reflectance(np.stack(bands), baseline), scl=scl,
                transform=Affine(RES, 0, left, 0, -RES, top), crs=str(crs), item=item_id,
                date=date, baseline=baseline)


def _exit(code, message):
    print(message, file=sys.stderr)
    sys.exit(code)


def check_hash(path, sha256):
    with open(path, "rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != sha256:
        raise SharpenError("%s: sha256 is %s, expected %s" % (Path(path).name, got, sha256))


def _spec(model):
    if model not in WEIGHTS:
        raise SharpenError("no model %r; choose from %s" % (model, ", ".join(WEIGHTS)))
    return WEIGHTS[model]


def _folder(model):
    return CACHE / model / _spec(model)["revision"]


def _download(spec, dest, tries=3):
    """Fetch one weight file. It takes its real name only once its hash passes, so a file in place is a whole file."""
    part = dest.with_name("%s.%d.part" % (dest.name, os.getpid()))
    try:
        for attempt in range(tries):
            body = None
            try:
                with urllib.request.urlopen(urllib.request.Request(spec["url"], headers=UA), timeout=60) as r:
                    # One byte past the pinned size is enough to know the file is wrong.
                    body = r.read(spec["bytes"] + 1)
                last = "connection closed after %d of %d bytes" % (len(body), spec["bytes"])
            except urllib.error.HTTPError as e:
                last = "HTTP %s" % e.code
                if e.code < 500 and e.code != 429:
                    break
            except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                last = str(e) or type(e).__name__
            if body is not None and len(body) >= spec["bytes"]:
                try:
                    part.write_bytes(body)
                    check_hash(part, spec["sha256"])
                    os.replace(part, dest)
                except OSError as e:
                    raise SharpenError("could not write %s: %s" % (dest, e)) from None
                return
            if attempt + 1 < tries:
                time.sleep(2 ** attempt)
        raise SharpenError("could not download %s: %s" % (spec["url"], last))
    finally:
        part.unlink(missing_ok=True)


def ensure_weights(model, yes):
    """The folder holding the model's weight files, each checked against its pinned hash, downloaded if absent.

    Exits 2 when the download is over the size gate and `yes` is not set, 3 when a file is wrong or unreachable.
    """
    files, folder = _spec(model)["files"], _folder(model)
    missing = [name for name in files if not (folder / name).exists()]
    size = sum(files[name]["bytes"] for name in missing)
    if size > GATE_BYTES and not yes:
        _exit(2, "The %s model is a %.1f MB download to %s. Rerun with --yes to agree to it."
              % (model, size / 1e6, folder))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name in missing:
            _download(files[name], folder / name)
        for name in files:
            try:
                check_hash(folder / name, files[name]["sha256"])
            except SharpenError as e:
                (folder / name).unlink()
                raise SharpenError("%s; the file was removed, rerun to download it again" % e) from None
    except (SharpenError, OSError) as e:
        _exit(3, str(e))
    return folder


def _architecture(model):
    """The network with untrained weights, built with the settings its authors published beside the weights."""
    if model == "lite":
        from sen2sr.models.opensr_baseline.cnn import CNNSR
        return CNNSR(4, 4, 24, 4, True, False, 6)
    from sen2sr.models.opensr_baseline.mamba import MambaSR
    return MambaSR(img_size=(TILE, TILE), in_channels=4, out_channels=4, embed_dim=96, depths=[8] * 6,
                   num_heads=[8] * 6, mlp_ratio=4, upscale=SCALE, attention_type="sigmoid_02",
                   upsampler="pixelshuffle", resi_connection="1conv", operation_attention="sum")


def load_model(model, yes=False):
    """A function from (N, 4, 128, 128) reflectance to (N, 4, 512, 512), both float32 arrays in BANDS order.

    What the full model needs is checked before its weights are fetched, so nobody downloads 55 MB to be refused.
    """
    _spec(model)
    try:
        import safetensors.torch
        import torch
        from sen2sr.models.tricks import HardConstraint
        from sen2sr.nonreference import srmodel
    except ImportError as e:
        raise SharpenError("the models need packages that are not installed (%s); run with %s" % (e, PINS)) from None
    if model == "full" and not torch.cuda.is_available():
        _exit(3, "The full model needs a CUDA machine and none is available here. Use --model lite.")
    try:
        network = _architecture(model)
    except ImportError as e:
        if model != "full":
            raise SharpenError("could not build the %s network (%s); run with %s" % (model, e, PINS)) from None
        _exit(3, "The full model needs mamba-ssm, built for this machine's CUDA (%s). Install it, or use "
                 "--model lite." % e)
    folder = ensure_weights(model, yes)
    device = "cuda" if model == "full" else "cpu"
    network.load_state_dict(safetensors.torch.load_file(folder / "model.safetensor"))
    mask = safetensors.torch.load_file(folder / "hard_constraint.safetensor")["weights"]
    wrapped = srmodel(network, HardConstraint(low_pass_mask=mask, device=device), device).eval()

    def net(batch):
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype="float32")).to(device)
            return wrapped(x).cpu().numpy()
    return net


def _fill(refl):
    """Reflectance with every incomplete pixel replaced, and the (H, W) mask of those pixels.

    A pixel missing one band is replaced in all four, because the network mixes bands. The replacement is the nearest
    complete pixel: zero would put a hard edge beside the mask, which the network would sharpen into a false one.
    """
    refl = np.asarray(refl, dtype="float32")
    if refl.ndim != 3 or refl.shape[0] != len(BANDS) or 0 in refl.shape:
        raise SharpenError("expected an array of shape (4, H, W), got %r" % (refl.shape,))
    missing = ~np.isfinite(refl).all(0)
    if missing.any() and not missing.all():
        rows, cols = distance_transform_edt(missing, return_distances=False, return_indices=True)
        refl = refl[:, rows, cols]
    return refl, missing


def _blank(out, missing):
    out[:, missing.repeat(SCALE, 0).repeat(SCALE, 1)] = np.nan
    return out


def _reflect(n, before, total):
    """Indices that extend an axis of n pixels to `total` by mirroring, as often as needed and for n of 1 too."""
    period = max(2 * (n - 1), 1)
    k = (np.arange(total) - before) % period
    return np.minimum(k, period - k) if n > 1 else np.zeros(total, int)


def _layout(n, overlap):
    """Tile starts along an axis of n >= TILE input pixels, and each tile's blend weights at output resolution.

    Weights fall linearly to the tile's edge, where the network has least context, and are divided by their sum, so
    they add to 1 also where three tiles meet and at the outer border, which only one tile reaches.
    """
    count = math.ceil((n - TILE) / (TILE - overlap)) + 1
    starts = np.linspace(0, n - TILE, count).round().astype(int)
    size = TILE * SCALE
    to_edge = np.minimum(np.arange(size), np.arange(size)[::-1]) + 0.5
    ramp = np.minimum(to_edge / (overlap * SCALE), 1) if overlap else np.ones(size)
    total = np.zeros(n * SCALE)
    for s in starts * SCALE:
        total[s:s + size] += ramp
    return starts, [(ramp / total[s:s + size]).astype("float32") for s in starts * SCALE]


def sharpen(refl, net, overlap=32):
    """(4, H, W) reflectance to (4, 4H, 4W) through `net`, tile by tile. Missing pixels stay missing."""
    if not 0 <= overlap < TILE:
        raise SharpenError("overlap must be from 0 to %d pixels, got %r" % (TILE - 1, overlap))
    filled, missing = _fill(refl)
    h, w = missing.shape
    if missing.all():
        return np.full((len(BANDS), h * SCALE, w * SCALE), np.nan, "float32")
    # At its tile's border a network sees no context and draws lines that are not in the scene. Every axis is mirrored
    # outward so that those lines fall outside the crop; a short axis is mirrored further, to fill a tile.
    full_h, full_w = max(h + 2 * MARGIN, TILE), max(w + 2 * MARGIN, TILE)
    top, left = (full_h - h) // 2, (full_w - w) // 2
    padded = filled[:, _reflect(h, top, full_h)][:, :, _reflect(w, left, full_w)]

    rows, row_weights = _layout(full_h, overlap)
    cols, col_weights = _layout(full_w, overlap)
    tiles = [(i, j) for i in range(len(rows)) for j in range(len(cols))]
    size = TILE * SCALE
    out = np.zeros((len(BANDS), full_h * SCALE, full_w * SCALE), "float32")
    for at in range(0, len(tiles), BATCH):
        group = tiles[at:at + BATCH]
        result = net(np.stack([padded[:, rows[i]:rows[i] + TILE, cols[j]:cols[j] + TILE] for i, j in group]))
        if result.shape != (len(group), len(BANDS), size, size):
            raise SharpenError("the network returned shape %r" % (result.shape,))
        if not np.isfinite(result).all():
            raise SharpenError("the network returned values that are not finite")
        for (i, j), tile in zip(group, result):
            r, c = rows[i] * SCALE, cols[j] * SCALE
            out[:, r:r + size, c:c + size] += tile * row_weights[i][:, None] * col_weights[j]
    out = out[:, top * SCALE:(top + h) * SCALE, left * SCALE:(left + w) * SCALE].copy()
    return _blank(out, missing)


def bicubic(refl):
    """The same enlargement by plain interpolation, which adds no detail: the image to compare a model against."""
    filled, missing = _fill(refl)
    h, w = missing.shape
    out = np.stack([np.asarray(Image.fromarray(band).resize((w * SCALE, h * SCALE), Image.Resampling.BICUBIC))
                    for band in filled])
    return _blank(out, missing)


# ---------------------------------------------------------------- lines

WIDTHS_M = (5, 10, 20)
FLOOR = 0.02        # added to reflectance before a ratio is taken, so noise over dark water is not a contrast
BASE = 0.006        # contrast below which no ridge is traced; far under any usable threshold
SLOPE = 0.5         # slope across, as a share of curvature, that cancels a ridge; a step edge has more out to 2 sigma
GAP_M = 35          # a gap this long, in a straight line, is bridged; two 10 m lines crossing at 45 degrees leave 30
OVERLAP = 4         # pixels; on a slanted line one crest can end a little after the next has begun beside it
SMOOTH_M = 40       # a line's strength is the median over this length, so one bright roof is not a line
MASK_M = 15         # nothing is traced this near a masked pixel or the image border, where one side is made up
TWIN_M = 10         # two traces of one line, from two widths or two layers, lie this near each other
RIM_M = 20          # reach of the opposite-signed rims that interpolation and the models draw beside a line
MIN_LEN_M, MIN_ASPECT = 60, 5
MIN_BEFORE_M = 30   # a shorter trace is enough to show that something was already there
BEFORE_SHARE = 0.6  # of the threshold is enough on the earlier date, so a line that only got clearer is not new
# Open water is mostly under -0.05 dryness, which pavement hardly ever is. Black, hazy and silty water reaches up to
# about 0.06, and so do asphalt, concrete and gravel, but those reflect more than 0.08 in the near infrared.
SURELY_WET, WET, WET_NIR = -0.05, 0.06, 0.08
COVER_STEP = 0.15   # least difference in dryness between water and land beside each other
ANGLE_COS = math.cos(math.radians(15))
LAYERS = ("brightness", "ndwi")


@dataclass
class Line:
    coords: np.ndarray  # (N, 2) positions as (x, y) in pixels; (0, 0) is the centre of the top left pixel
    length_m: float
    width_m: float      # at half height in the image, so blur is included
    contrast: float     # in the units of `thresh`, the median along the line
    sign: int           # brightness: 1 is brighter than both sides, -1 darker. ndwi: 1 is drier, -1 wetter
    layer: str          # which of LAYERS shows it best


def _layers(refl):
    """Log visible brightness and dryness (negative NDWI), each a ratio, so a change of light cancels.

    Dryness, not wetness, so that a road is positive in both and a canal negative in both.
    """
    refl = np.maximum(refl, 0)
    green, nir = refl[1], refl[3]
    return np.stack([np.log(refl[:3].mean(0) + FLOOR), (nir - green) / (nir + green + FLOOR)])


def _ridges(layers, valid, px_m):
    """Per pixel, the strongest ridge over layers and widths: its contrast, direction (x, y), sign and layer.

    Contrast is the second derivative across the ridge, scaled so that a bar of the matching width gives its own
    height. Slope across it reduces that: the crest of a ridge has none, the shoulder of a step edge has.
    """
    best = np.zeros(valid.shape, "float32")
    dx, dy = np.zeros_like(best), np.zeros_like(best)
    sign, layer = np.zeros(best.shape, "int8"), np.zeros(best.shape, "int8")
    for k, values in enumerate(layers):
        for width in WIDTHS_M:
            sigma = max(width / math.sqrt(12) / px_m, 1.0)  # of a bar this wide; under a pixel cannot be sampled
            p = np.pad(gaussian_filter(values, sigma, mode="nearest"), 1, mode="edge")
            mid = p[1:-1, 1:-1]
            gx, gy = (p[1:-1, 2:] - p[1:-1, :-2]) / 2, (p[2:, 1:-1] - p[:-2, 1:-1]) / 2
            xx, yy = p[1:-1, 2:] - 2 * mid + p[1:-1, :-2], p[2:, 1:-1] - 2 * mid + p[:-2, 1:-1]
            xy = (p[2:, 2:] + p[:-2, :-2] - p[2:, :-2] - p[:-2, 2:]) / 4
            mean, spread = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
            up = mean >= 0
            angle = 0.5 * np.arctan2(2 * xy, xx - yy) + np.where(up, 0, np.float32(np.pi / 2))
            nx, ny = np.cos(angle), np.sin(angle)
            # The larger curvature less the smaller, so that a round spot, curved both ways, is not a ridge.
            across = np.abs(mean) + spread - np.abs(np.abs(mean) - spread)
            slope = np.abs(gx * nx + gy * ny)
            peak = 2 * math.sqrt(3) * math.exp(-1.5) / math.sqrt(2 * math.pi)  # of a bar sqrt(12) sigma wide
            share = slope / np.maximum(across * sigma, 1e-12)
            contrast = across * sigma ** 2 / peak * np.maximum(1 - (share / SLOPE) ** 2, 0)
            u = contrast > best
            best[u], dx[u], dy[u] = contrast[u], -ny[u], nx[u]
            sign[u], layer[u] = np.where(up[u], -1, 1), k
    best[~valid] = 0
    return best, dx, dy, sign, layer


def _trace(strength, dx, dy, sign):
    """Ridge crests linked into chains, as (points, sign) with points (x, y) to a fraction of a pixel.

    Each crest pixel is linked to at most one neighbour ahead and one behind, and only where both choose each other,
    so every chain is a plain path: a crossing or a fork needs no pruning.
    """
    r, c = np.nonzero(strength >= BASE)
    nx, ny = -dy[r, c], dx[r, c]
    longest = np.maximum(np.abs(nx), np.abs(ny))
    nx, ny = nx / longest, ny / longest
    here = strength[r, c]
    a = map_coordinates(strength, [r + ny, c + nx], order=1)
    b = map_coordinates(strength, [r - ny, c - nx], order=1)
    crest = (here >= a) & (here > b)
    r, c, nx, ny, here, a, b = (v[crest] for v in (r, c, nx, ny, here, a, b))
    shift = np.clip((a - b) / np.maximum(2 * (2 * here - a - b), 1e-9), -0.5, 0.5)
    points = np.stack([c + shift * nx, r + shift * ny], 1)
    direction, signs, n = np.stack([dx[r, c], dy[r, c]], 1), sign[r, c], len(r)

    index = np.full((strength.shape[0] + 4, strength.shape[1] + 4), -1)
    index[r + 2, c + 2] = np.arange(n)
    cost, link = np.full((n, 2), np.inf), np.full((n, 2), -1)
    for oy in range(-2, 3):
        for ox in range(-2, 3):
            j = index[r + 2 + oy, c + 2 + ox]
            i = np.nonzero((j >= 0) & bool(ox or oy))[0]
            j = j[i]
            step = points[j] - points[i]
            along = (step * direction[i]).sum(1)
            aside = np.abs(step[:, 0] * direction[i, 1] - step[:, 1] * direction[i, 0])
            agree = np.abs((direction[i] * direction[j]).sum(1))
            ok = (signs[i] == signs[j]) & (agree >= 0.8) & (np.abs(along) > 0.3) & (aside <= 0.6 * np.abs(along) + 0.2)
            price = np.hypot(*step.T) + aside + 3 * (1 - agree)
            i, j, side, price = i[ok], j[ok], (along[ok] > 0).astype(int), price[ok]
            cheaper = price < cost[i, side]
            i, j, side = i[cheaper], j[cheaper], side[cheaper]
            cost[i, side], link[i, side] = price[cheaper], j
    mutual = (link >= 0) & (link[link] == np.arange(n)[:, None, None]).any(2)
    link[~mutual] = -1

    chains, seen, links = [], np.zeros(n, bool), link.tolist()
    # From the ends first; what is left after them is closed rings.
    for start in np.argsort((link >= 0).sum(1), kind="stable").tolist():
        if seen[start]:
            continue
        path, at = [], start
        while at is not None:
            seen[at] = True
            path.append(at)
            at = next((j for j in links[at] if j >= 0 and not seen[j]), None)
        if len(path) >= 4:
            chains.append((points[path], int(signs[start])))
    return chains


def _join(chains, px_m):
    """Chains whose ends face each other across a short gap made into one, the gap filled with straight points."""
    def outward(p):
        v = p[0] - p[min(len(p) - 1, 8)]
        return v / (np.hypot(*v) + 1e-9)

    while len(chains) > 1:
        # End 2k is the start of chain k and end 2k + 1 its finish.
        ends = np.array([q for p, _ in chains for q in (p[0], p[-1])])
        out = np.array([q for p, _ in chains for q in (outward(p), outward(p[::-1]))])
        signs = np.repeat([s for _, s in chains], 2)
        i, j = cKDTree(ends).query_pairs(GAP_M / px_m, output_type="ndarray").reshape(-1, 2).T
        gap = ends[j] - ends[i]
        size = np.hypot(*gap.T)
        aside = [np.abs(gap[:, 0] * out[k][:, 1] - gap[:, 1] * out[k][:, 0]) for k in (i, j)]
        ahead = np.minimum((gap * out[i]).sum(1), -(gap * out[j]).sum(1))
        ok = ((i // 2 != j // 2) & (signs[i] == signs[j]) & ((out[i] * out[j]).sum(1) <= -0.85)
              & (np.maximum(*aside) <= 1.5 + 0.35 * size) & (ahead >= -OVERLAP))
        order = np.argsort((size + sum(aside))[ok], kind="stable")
        mate = {}
        for a, b in zip(i[ok][order].tolist(), j[ok][order].tolist()):
            if a not in mate and b not in mate:
                mate[a], mate[b] = b, a
        if not mate:
            break
        done, joined = set(), []
        free = [e for e in range(len(ends)) if e not in mate]
        for enter in free + list(range(0, len(ends), 2)):  # the second part reaches chains joined into a ring
            if enter // 2 in done:
                continue
            sign, parts = chains[enter // 2][1], []
            while enter is not None and enter // 2 not in done:
                done.add(enter // 2)
                p = chains[enter // 2][0]
                p = p[::-1] if enter % 2 else p
                if parts:
                    a = parts[-1][-1]
                    beyond = ((p[:2 * OVERLAP] - a) * -outward(p)).sum(1) > 0
                    p = p[beyond.argmax() if beyond.any() else 0:]
                    v = p[0] - a
                    n = max(int(np.hypot(*v)), 1)
                    parts.append(a + v * (np.arange(1, n) / n)[:, None])
                parts.append(p)
                enter = mate.get(enter ^ 1)
            joined.append((np.concatenate(parts), sign))
        chains = joined
    return chains


def _smooth(points, reach=3):
    """A running mean whose window shrinks towards the ends, which therefore stay where they are."""
    n = len(points)
    total = np.vstack([np.zeros(2), np.cumsum(points, 0)])
    i = np.arange(n)
    h = np.minimum(np.minimum(i, n - 1 - i), reach)
    return (total[i + h + 1] - total[i - h]) / (2 * h + 1)[:, None]


def _tangents(points, reach=6):
    i = np.arange(len(points))
    v = points[np.minimum(i + reach, len(points) - 1)] - points[np.maximum(i - reach, 0)]
    return v / (np.hypot(*v.T)[:, None] + 1e-9)


def _arc(points, px_m):
    """Metres along the line at each point."""
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))]) * px_m


def _runs(keep):
    """The (start, stop) of each unbroken run of True."""
    return np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(keep, "int8"), [0]]))).reshape(-1, 2)


def _suppress(paths, scores, signs, px_m):
    """Zero the scores of points that repeat a stronger line beside them, or are the rim of one."""
    owner = np.repeat(np.arange(len(paths)), [len(p) for p in paths])
    points, score = np.concatenate(paths), np.concatenate(scores)
    tangent, sign = np.concatenate([_tangents(p) for p in paths]), np.array(signs)[owner]
    weight = np.array([s.sum() for s in scores])[owner]
    drop = np.zeros(len(points), bool)
    live = np.flatnonzero(score >= BASE)
    pairs = live[cKDTree(points[live]).query_pairs(RIM_M / px_m, output_type="ndarray").reshape(-1, 2)]
    pairs = pairs[owner[pairs[:, 0]] != owner[pairs[:, 1]]]
    pairs = pairs[np.abs((tangent[pairs[:, 0]] * tangent[pairs[:, 1]]).sum(1)) >= ANGLE_COS]
    near = np.hypot(*(points[pairs[:, 0]] - points[pairs[:, 1]]).T) * px_m <= TWIN_M
    for a, b in (pairs.T, pairs.T[::-1]):
        same = sign[a] == sign[b]
        stronger = (weight[b] > weight[a]) | ((weight[b] == weight[a]) & (owner[b] < owner[a]))
        drop[a[(same & near & stronger) | (~same & (score[b] > 2 * score[a]))]] = True
    score[drop] = 0
    return np.split(score, np.cumsum([len(p) for p in paths])[:-1])


def _width(values, points, sign, px_m):
    """Full width at half height of the line's median cross-section, in metres."""
    reach = np.arange(0, 41, px_m / 2) / px_m
    tangent = _tangents(points)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    sides = []
    for side in (1, -1):
        at = points[:, None] + side * reach[None, :, None] * normal[:, None]
        sides.append(np.median(map_coordinates(values, [at[..., 1], at[..., 0]], order=1, mode="nearest"), 0) * sign)
    top = sides[0][0]
    foot = max(side.min() for side in sides)  # of the shallower side, which is what the ridge stands above
    below = [side <= (top + foot) / 2 for side in sides]
    return float(sum(reach[b.argmax()] if b.any() else reach[-1] for b in below) * px_m)


def find_lines(img, px_m, thresh, min_len_m=MIN_LEN_M):
    """Narrow lines in a (4, H, W) reflectance image in BANDS order, NaN where masked, with pixels of `px_m` metres.

    `thresh` is the least contrast of a line with both its sides, as the matching flat bar would have it: 0.1 is about
    a tenth brighter or darker (a difference of 0.1 in log brightness), or 0.1 of NDWI. Below BASE it has no
    further effect.

    Lines are traced, joined and freed of repeats before `thresh` is looked at, and it then only selects stretches of
    those traces. A higher value can therefore never find more length than a lower one.
    """
    return _search(img, px_m, thresh, min_len_m)


def _search(img, px_m, thresh, min_len_m, everything=False):
    """find_lines, or with `everything` also the repeats, rims and wide strips it leaves out."""
    if not (isinstance(thresh, (int, float, np.number)) and math.isfinite(thresh) and thresh > 0):
        raise SharpenError("thresh must be a positive number, got %r" % (thresh,))
    filled, missing = _fill(img)
    if missing.all():
        return []
    valid = distance_transform_edt(np.pad(~missing, 1))[1:-1, 1:-1] * px_m > MASK_M
    layers = _layers(filled)
    strength, dx, dy, sign, layer = _ridges(layers, valid, px_m)
    paths, raws, scores, signs = [], [], [], []
    window = int(SMOOTH_M / px_m) | 1
    for points, s in _join(_trace(strength, dx, dy, sign), px_m):
        points = _smooth(points)
        if _arc(points, px_m)[-1] < min(min_len_m, MIN_BEFORE_M):
            continue
        raw = map_coordinates(strength, points.T[::-1], order=1)
        paths.append(points)
        raws.append(raw)
        scores.append(median_filter(raw, window, mode="nearest"))
        signs.append(s)
    if not paths:
        return []
    lines = []
    if not everything:
        scores = _suppress(paths, scores, signs, px_m)
    for points, raw, score, s in zip(paths, raws, scores, signs):
        arc, width = _arc(points, px_m), None
        for a, b in _runs(score >= max(thresh, BASE)):
            strong = np.flatnonzero(raw[a:b] >= thresh)  # the median reaches past the end of the line itself
            if not len(strong):
                continue
            a, b = a + strong[0], a + strong[-1] + 1
            length = arc[b - 1] - arc[a]
            if length < min_len_m:
                continue
            if width is None:
                # Of the whole trace, so that a stretch of it is not judged by another width at another threshold.
                x, y = points.round().astype(int).T
                k = int(np.average(layer[y, x], weights=raw + 1e-9) > 0.5)
                width = _width(layers[k], points, s, px_m)
            if everything or length >= MIN_ASPECT * width:
                lines.append(Line(points[a:b], float(length), width, float(np.median(raw[a:b])), s, LAYERS[k]))
    return lines


def _parts(line, keep, px_m):
    """The stretches of a line where `keep` holds that are still long enough to be lines."""
    arc = _arc(line.coords, px_m)
    return [replace(line, coords=line.coords[a:b], length_m=float(arc[b - 1] - arc[a])) for a, b in _runs(keep)
            if arc[b - 1] - arc[a] >= max(MIN_LEN_M, MIN_ASPECT * line.width_m)]


def _known(line, tree, tangents, px_m, tol_m):
    """Which points of a line have a point of an earlier line within the tolerance, running the same way."""
    distance, at = tree.query(line.coords, k=min(32, tree.n), distance_upper_bound=tol_m / px_m)
    distance, at = distance.reshape(len(line.coords), -1), at.reshape(len(line.coords), -1)
    found = np.isfinite(distance)
    agree = np.abs((tangents[np.where(found, at, 0)] * _tangents(line.coords)[:, None]).sum(2))
    known = (found & (agree >= ANGLE_COS)).any(1)
    # A short break between two known stretches is a break in the earlier trace.
    arc = _arc(line.coords, px_m)
    for a, b in _runs(~known):
        if a > 0 and b < len(known) and arc[b] - arc[a - 1] <= GAP_M:
            known[a:b] = True
    return known


def _across(line, values, px_m):
    """Values along the line's centre and on its two sides, (3, N), each a median over a few metres."""
    tangent = _tangents(line.coords)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    beside = line.width_m / 2 + np.array([7.5, 12.5, 17.5])
    out = []
    for away in (np.array([-2.5, 0, 2.5]), beside, -beside):
        at = line.coords[:, None] + away[None, :, None] / px_m * normal[:, None]
        out.append(np.median(map_coordinates(values, [at[..., 1], at[..., 0]], order=1, mode="nearest"), 1))
    return np.array(out)


def _tidal(line, before, after, px_m):
    """Which points of a line of the later date a change of water level explains.

    `before` and `after` are each the (dryness, near infrared) of one date. Three cases: a shore, land on one side and
    water on the other on either date; a channel in what was water already; a strip of land between water in what was
    land already. A canal or a road over water changes the cover under it.

    What looks like both water and pavement is taken for pavement, so that a road or ditch at a pad is not lost.
    Water that is silty or glinting enough to pass for pavement is therefore missed, and a shore, creek or spit in it
    that moved is reported as new. So is a bar of mud, which is as dry as pavement, that narrowed between water.
    A new road on wet marsh with water on both sides is missed, since it cannot be told from a spit that narrowed.

    The median over SMOOTH_M keeps a road whole where it meets a shore only briefly.
    """
    (then, then_wet), (now, now_wet) = (
        (dry, (dry <= SURELY_WET) | ((dry <= WET) & (_across(line, nir, px_m) <= WET_NIR)))
        for dry, nir in ((_across(line, dryness, px_m), nir) for dryness, nir in (before, after)))
    shore = np.zeros(len(line.coords), bool)
    for (_, a, b), (_, a_wet, b_wet) in ((then, then_wet), (now, now_wet)):
        shore |= (a_wet != b_wet) & (np.abs(a - b) >= COVER_STEP)
    centre, low, high = now[0], now[1:].min(0), now[1:].max(0)
    # Black water adds nothing to a mixed pixel, whose dryness is then that of the land; there the sign has to tell.
    wetter = (centre <= low - COVER_STEP) | ((line.sign < 0) & ~now_wet[1:].any(0))
    drier = (centre >= high + COVER_STEP) | (line.sign > 0)
    channel = wetter & then_wet[0]
    spit = drier & now_wet[1:].all(0) & (then[0] > WET)
    tidal = (shore | channel | spit).astype("uint8")
    return median_filter(tidal, int(SMOOTH_M / px_m) | 1, mode="nearest") > 0


def _detail(brightness, missing):
    """The typical size of local variation, which haze reduces along with every line's contrast."""
    return float(np.median(np.abs(brightness - gaussian_filter(brightness, 4, mode="nearest"))[~missing]))


def new_lines(before, after, px_m, thresh, tol_m=10):
    """Lines of `after` that `before` does not have, from two reflectance images of the same pixels.

    A line is compared point by point: a point is known if an earlier line passes within `tol_m` in the same direction
    (15 degrees). Only the unknown stretches are returned, if long enough, so a line crossing an old one is new whole
    and an extended line is new by the part added. Whether the old line was dark or bright does not matter.

    The earlier date is searched at BEFORE_SHARE of the threshold, and lower still if that image is hazier. Repeats and
    rims count there too: a ditch that was the rim of a road then and stands alone now is not new.
    Stretches that a change of water level explains are left out too: see _tidal.

    More thresh does not always mean fewer new lines. It thins the lines of both dates, and an old line that is no
    longer found on the earlier date turns its counterpart on the later one into a new line.
    """
    if before.shape != after.shape:
        raise SharpenError("size differs: before is %r, after is %r" % (before.shape, after.shape))
    hidden = ~(np.isfinite(before) & np.isfinite(after)).all(0)
    if hidden.all():
        return []
    before, after = (np.where(hidden, np.float32(np.nan), img) for img in (before, after))
    lines = find_lines(after, px_m, thresh)
    if not lines:
        return []
    filled = [_fill(img)[0] for img in (before, after)]
    layers = [_layers(img) for img in filled]
    covers = [(dryness, img[3]) for (_, dryness), img in zip(layers, filled)]
    was, now = (_detail(brightness, hidden) for brightness, _ in layers)
    haze = min(max(was / now, 0.3), 1) if now > 0 else 1
    old = _search(before, px_m, thresh * BEFORE_SHARE * haze, MIN_BEFORE_M, everything=True)
    if old:
        tree = cKDTree(np.concatenate([line.coords for line in old]))
        tangents = np.concatenate([_tangents(line.coords) for line in old])
    new = []
    for line in lines:
        explained = _tidal(line, *covers, px_m)
        if old:
            explained |= _known(line, tree, tangents, px_m, tol_m)
        new += _parts(line, ~explained, px_m)
    return new


# ---------------------------------------------------------------- score against known lines

HIT_M = 7.5         # a detected line this near the true one, and within ANGLE_COS of its direction, lies on it
HIT_SHARE = 0.5     # of the true line's length that one detected line must lie on
# Real lines run just outside some empty patches. A blurred or slightly displaced detection of one reaches into the
# patch, and is not an invention of the model.
PATCH_RIM_M = 10
# Half the shortest line find_lines returns. Less than this is the overshoot of a line outside, whose strength is a
# median over SMOOTH_M. More is a line where there is none, whether it ends in the patch, crosses it or lies in it.
FALSE_M = MIN_LEN_M / 2
AROUND_M = 100      # searched around each item, since nothing is traced near an image border
MIN_ITEMS = 30      # of lines and of patches, for a verdict
# The registered test. A verdict is given on this truth file and all of its items, and on nothing else.
TEST_SHA256 = "06d562db2e7c2facc33567110d80626c68059bd896ebc2f172ffce990c16a480"
TEST_ITEMS = {"line": 43, "empty": 37}
GRID = [round(0.02 + 0.01 * i, 2) for i in range(59)]
TUNE_RATE = 0.05    # highest share of tune patches with a false feature at a usable threshold


def _covered(line, truth, px_m):
    """The share of the true line's length that lies beside a detected line, near it and running the same way.

    Both are (N, 2) positions in pixels. Directions are compared place by place, so a curve is not judged by its ends,
    and ground past the end of the detected line is not beside it, however near.
    """
    line, truth = np.asarray(line, float), np.asarray(truth, float)
    sides = np.diff(truth, axis=0)
    lengths = np.hypot(*sides.T)
    counts = np.maximum(np.ceil(lengths * px_m).astype(int), 1)  # places a metre apart, each in the middle of its metre
    owner = np.repeat(np.arange(len(sides)), counts)
    share = np.concatenate([(np.arange(n) + 0.5) / n for n in counts])
    places = truth[owner] + share[:, None] * sides[owner]

    steps, tangents = np.diff(line, axis=0), _tangents(line)
    size = np.maximum((steps ** 2).sum(1), 1e-12)
    along = ((places[:, None] - line[:-1]) * steps).sum(2) / size
    first, last = along[:, 0] < 0, along[:, -1] > 1
    along = np.clip(along, 0, 1)[..., None]
    away = np.hypot(*np.moveaxis(places[:, None] - line[:-1] - along * steps, 2, 0)) * px_m
    course = tangents[:-1] * (1 - along) + tangents[1:] * along
    course /= np.hypot(*np.moveaxis(course, 2, 0))[..., None] + 1e-9
    agree = np.abs((course * (sides / lengths[:, None])[owner][:, None]).sum(2)) >= ANGLE_COS
    nearest = away.argmin(1)
    past_end = (first & (nearest == 0)) | (last & (nearest == len(steps) - 1))
    on = ((away <= HIT_M) & agree).any(1) & ~past_end
    return float((on * (lengths / counts)[owner]).sum() / lengths.sum())


def _depths(points, patch, px_m):
    """How far each point is inside each side of a convex patch, in metres; negative outside that side."""
    patch, points = np.asarray(patch, float), np.asarray(points, float)
    sides = np.roll(patch, -1, axis=0) - patch
    turn = np.sign((patch[:, 0] * np.roll(patch[:, 1], -1) - patch[:, 1] * np.roll(patch[:, 0], -1)).sum())
    away = points[..., None, :] - patch
    return turn * (sides[:, 0] * away[..., 1] - sides[:, 1] * away[..., 0]) / np.hypot(*sides.T) * px_m


def _length_inside(line, patch, px_m):
    """Metres of the longest unbroken stretch of a detected line inside the patch without its rim.

    Each step is cut where it crosses the rim. Points are up to about 3 m apart, which would otherwise be missing at
    either end of a stretch, and a step can cross a corner with both its ends outside.
    """
    depth = _depths(line, patch, px_m) - PATCH_RIM_M
    longest = stretch = 0.0
    for step, a, b in zip(np.diff(_arc(line, px_m)), depth[:-1], depth[1:]):
        if ((a < 0) & (b < 0)).any():
            continue
        cross = a / np.where(a == b, 1, a - b)
        enter, leave = max(cross[a < 0], default=0.0), min(cross[b < 0], default=1.0)
        if enter > 0:  # every stretch but one that begins with the line itself begins at a crossing
            stretch = 0.0
        stretch += max(leave - enter, 0) * step
        longest = max(longest, stretch)
    return float(longest)


def score(img, truth, thresh):
    """Score find_lines on one 2.5 m image that shows one item of known ground.

    `truth` has a `kind`, line or empty, and `coords`, the line's points or the patch's corners in pixels of `img`.
    The `result` of a line is hit or miss, and of an empty patch false or clean. A hit needs one detected line that
    does it alone: pieces that reach half only together do not show a line. An item of which under half can be searched
    is masked instead, because a line there could not be hit and a patch would look clean unseen.
    """
    px, coords = RES / SCALE, np.asarray(truth["coords"], float)
    hidden = ~np.isfinite(img).all(0)
    searched = distance_transform_edt(np.pad(~hidden, 1))[1:-1, 1:-1] * px > MASK_M
    if truth["kind"] == "line":
        n = np.linspace(0, len(coords) - 1, 200)
        x, y = (np.interp(n, np.arange(len(coords)), c).round().astype(int) for c in coords.T)
    else:
        y, x = np.nonzero(_depths(np.moveaxis(np.indices(hidden.shape)[::-1], 0, 2), coords, px).min(-1) >= PATCH_RIM_M)
    inside = (x >= 0) & (y >= 0) & (x < hidden.shape[1]) & (y < hidden.shape[0])
    seen = np.zeros(len(x), bool)
    seen[inside] = searched[y[inside], x[inside]]
    share = float(seen.mean()) if len(seen) else 0.0
    out = {"masked_share": round(1 - share, 3)}
    if share < 0.5:
        return {**out, "result": "masked", "reason": "under half of it can be searched"}
    lines = find_lines(img, px, thresh)
    if truth["kind"] == "line":
        covered = max((_covered(line.coords, coords, px) for line in lines), default=0.0)
        return {**out, "result": "hit" if covered >= HIT_SHARE else "miss", "covered": round(covered, 3)}
    reach = max((_length_inside(line.coords, coords, px) for line in lines), default=0.0)
    return {**out, "result": "false" if reach >= FALSE_M else "clean", "inside_m": round(reach, 1)}


def interval(k, n, level=0.95):
    """The exact (Clopper-Pearson) confidence interval of a rate of k in n, or None without any trial."""
    if not n:
        return None
    tail = (1 - level) / 2
    return (float(betaincinv(k, n - k + 1, tail)) if k else 0.0,
            float(betaincinv(k + 1, n - k, 1 - tail)) if k < n else 1.0)


def tally(items):
    """Counts and rates of scored items. Masked ones are named as missing and count neither way."""
    n = {word: sum(item["result"] == word for item in items) for word in ("hit", "miss", "false", "clean")}
    lines, patches = n["hit"] + n["miss"], n["false"] + n["clean"]
    return {"hits": n["hit"], "lines": lines, "hit_rate": n["hit"] / lines if lines else None,
            "hit_interval": interval(n["hit"], lines),
            "false": n["false"], "patches": patches, "false_rate": n["false"] / patches if patches else None,
            "false_interval": interval(n["false"], patches),
            "missing": [item["id"] for item in items if item["result"] == "masked"]}


def _check_registered(result):
    """Raise unless a result of `validate` is of the whole registered test, at the threshold set beforehand."""
    name = result["model"]
    if result["truth_sha256"] != TEST_SHA256:
        raise SharpenError("%s: the result is not of the registered truth file" % name)
    if result["split"] != "test":
        raise SharpenError("%s: the result is of the %s split, not the test split" % (name, result["split"]))
    if result["thresh"] != (BICUBIC_THRESH if name == "bicubic" else VALIDATION[name]["thresh"]):
        raise SharpenError("%s: the result is not at the threshold set beforehand" % name)
    if not result["crops_sha256"]:
        raise SharpenError("%s: the result was not made from a saved crop file" % name)
    if not result["versions"].get("sharpen.py"):
        raise SharpenError("%s: the result does not say which sharpen.py made it" % name)
    items = result["items"]
    unread = [item["id"] for item in items if item["result"] == "unreadable"]
    if unread:
        raise SharpenError("%s: items that could not be read: %s" % (name, ", ".join(unread)))
    allowed = {"line": ("hit", "miss", "masked"), "empty": ("false", "clean", "masked")}
    kinds = [item["kind"] for item in items]
    if ({kind: kinds.count(kind) for kind in allowed} != TEST_ITEMS or len({item["id"] for item in items}) < len(items)
            or any(item["result"] not in allowed[item["kind"]] for item in items)):
        raise SharpenError("%s: the items are not the %d lines and %d empty patches of the registered test"
                           % ((name,) + tuple(TEST_ITEMS.values())))
    counts = tally(items)
    if any(result["overall"][key] != counts[key] for key in ("hits", "lines", "false", "patches", "missing")):
        raise SharpenError("%s: the overall score does not follow from the items" % name)


def s1_verdict(model, bicubic):
    """PASS, FAIL or INCOMPLETE for a model, from its and bicubic's results of `validate` on the registered test.

    A model passes if, on at least 30 features and 30 empty patches, its hit rate is at least 0.8 and above bicubic's,
    and its false-feature rate is at most 0.1 and no higher than bicubic's. Under 30 of either is INCOMPLETE.
    Anything but two results of the whole test, made alike, is refused.
    """
    try:
        if model["model"] not in VALIDATION or bicubic["model"] != "bicubic":
            raise SharpenError("the rule compares a model's result with bicubic's")
        for result in (model, bicubic):
            _check_registered(result)
        if model["crops_sha256"] != bicubic["crops_sha256"]:
            raise SharpenError("the two results are not from the same crop file")
        if model["versions"]["sharpen.py"] != bicubic["versions"]["sharpen.py"]:
            raise SharpenError("the two results were made by different versions of sharpen.py")
        scored = [{(item["id"], item["kind"]) for item in r["items"] if item["result"] != "masked"}
                  for r in (model, bicubic)]
    except (KeyError, TypeError, AttributeError) as e:
        raise SharpenError("not a result of validate: %s: %s" % (type(e).__name__, e)) from None
    if scored[0] != scored[1]:
        raise SharpenError("the two results did not score the same items")
    m, b = tally(model["items"]), tally(bicubic["items"])
    if min(m["lines"], m["patches"]) < MIN_ITEMS:
        return "INCOMPLETE"
    # Exact fractions, because a result can fall on a limit.
    hits, false = ([Fraction(r[k], r[n]) for r in (m, b)] for k, n in (("hits", "lines"), ("false", "patches")))
    passed = (hits[0] >= Fraction(8, 10) and hits[0] > hits[1]
              and false[0] <= Fraction(1, 10) and false[0] <= false[1])
    return "PASS" if passed else "FAIL"


def choose_threshold(curve):
    """The lowest threshold from which the false-feature rate is at most TUNE_RATE there and at every higher step."""
    chosen = None
    for point in sorted(curve, key=lambda p: p["thresh"], reverse=True):
        if point["false_rate"] is None or point["false_rate"] > TUNE_RATE:
            break
        chosen = point["thresh"]
    if chosen is None:
        raise SharpenError("no threshold up to %g keeps the false-feature rate at %g" % (GRID[-1], TUNE_RATE))
    return chosen


def load_truth(path):
    """The items of a truth file, each with its id, kind, area, split, scene and (lon, lat) points, and its sha256."""
    try:
        raw = Path(path).read_bytes()
        items = []
        for feature in json.loads(raw)["features"]:
            p, geom = feature["properties"], feature["geometry"]
            item = {"id": p["id"], "kind": p["kind"], "area": p["area"], "split": p["split"], "scene": p["s2_item"]}
            if not all(isinstance(v, str) and v for v in item.values()):
                raise ValueError("an item's id, kind, area, split and s2_item must be text")
            if (item["kind"], geom["type"]) not in (("line", "LineString"), ("empty", "Polygon")):
                raise ValueError("%s: a line must be a LineString and an empty patch a Polygon" % item["id"])
            points = geom["coordinates"] if item["kind"] == "line" else geom["coordinates"][0][:-1]
            item["points"] = [(float(q[0]), float(q[1])) for q in points]
            if any(a == b for a, b in zip(item["points"], item["points"][1:])):
                raise ValueError("%s: a point is repeated" % item["id"])
            if len(item["points"]) < 2 or item["kind"] == "empty" and len(item["points"]) != 4:
                raise ValueError("%s: a line needs two points and a patch four corners" % item["id"])
            items.append(item)
        if not items or len({item["id"] for item in items}) < len(items):
            raise ValueError("no items, or one id used twice")
        if len({item["split"] for item in items}) > 1:
            raise ValueError("items of more than one split")
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        raise SharpenError("truth file %s: %s: %s" % (path, type(e).__name__, e)) from None
    return items, hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------- zones

def load_zones(path):
    """Every polygon in a GeoJSON file of Polygons and MultiPolygons, as a list of rings of (lon, lat).

    The first ring of a polygon is its outline and the rest are holes.
    """
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        features = doc["features"] if doc.get("type") == "FeatureCollection" else [doc]
        polygons = []
        for feature in features:
            geom = feature["geometry"] if feature.get("type") == "Feature" else feature
            if geom["type"] == "Polygon":
                parts = [geom["coordinates"]]
            elif geom["type"] == "MultiPolygon":
                parts = geom["coordinates"]
            else:
                raise ValueError("geometry must be Polygon or MultiPolygon, not %s" % geom["type"])
            for part in parts:
                rings = [[(float(p[0]), float(p[1])) for p in ring] for ring in part]
                if not rings or any(len(ring) < 3 for ring in rings):
                    raise ValueError("a ring needs at least three points")
                if not all(abs(x) <= 180 and abs(y) <= 90 for ring in rings for x, y in ring):
                    raise ValueError("coordinates must be longitude and latitude in degrees")
                polygons.append(rings)
        if not polygons:
            raise ValueError("no polygons")
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
        raise SharpenError("zones file %s: %s: %s" % (path, type(e).__name__, e)) from None
    return polygons


# ---------------------------------------------------------------- panel

STAMP = "SHARPENED: model output, not a photograph"
MARK = "SHARPENED: model output"  # inside the picture, so that cropping the band off does not remove it
MARK_PX = 12
STAMP_BG, STAMP_FG = (150, 0, 0), (255, 255, 255)
LABEL_BG, LABEL_FG = (225, 225, 225), (0, 0, 0)
MASK_RGB = (255, 0, 255)  # no land or water has this colour
OUTLINE = (255, 230, 0)
MIN_CELL = 360  # pixels; wide enough for the stamp's first line, however small the crop
PAD_PX, LINE_PX, FONT_PX, GAP = 6, 19, 15, 12
HIDDEN_M = MARGIN * RES  # read and sharpened around what is shown, then cut off: the model is worst at a border


def _font():
    return ImageFont.load_default(size=FONT_PX)


def _wrap(lines, width):
    """Lines broken to fit `width` pixels, at a space or underscore where there is one. Nothing is dropped."""
    font, room, out = _font(), width - 2 * PAD_PX, []
    for line in lines:
        while font.getlength(line) > room:
            fit = max(i for i in range(1, len(line)) if i == 1 or font.getlength(line[:i]) <= room)
            cut = max(line.rfind(" ", 0, fit + 1), line.rfind("_", 0, fit) + 1)
            cut = cut if cut > 0 else fit
            out.append(line[:cut])
            line = line[cut:].lstrip(" ")
        out.append(line)
    return out


def _banner(img, lines, foreground, background):
    """A new image with the lines in a band of their own above the picture, so no ground is written over."""
    width = max(img.width, MIN_CELL)
    lines = _wrap(lines, width)
    band = len(lines) * LINE_PX + 2 * PAD_PX
    out = Image.new("RGB", (width, band + img.height), "white")
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, width - 1, band - 1), fill=background)
    for i, line in enumerate(lines):
        draw.text((PAD_PX, PAD_PX + i * LINE_PX), line, font=_font(), fill=foreground)
    out.paste(img, ((width - img.width) // 2, band))
    return out


def _mark(img):
    """A copy of the picture with a short mark in its top left corner, on its own ground so it reads on any other.

    A picture too small to hold every word of it is refused: a cut mark would not say what the picture is.
    """
    font = ImageFont.load_default(size=MARK_PX)
    for lines in ([MARK], MARK.split(" ", 1)):
        width = math.ceil(max(font.getlength(line) for line in lines)) + 2 * PAD_PX
        height = len(lines) * (MARK_PX + 2) + PAD_PX
        if width <= img.width and height <= img.height:
            out = img.copy()
            draw = ImageDraw.Draw(out)
            draw.rectangle((0, 0, width - 1, height - 1), fill=STAMP_BG)
            for i, line in enumerate(lines):
                draw.text((PAD_PX, PAD_PX // 2 + i * (MARK_PX + 2)), line, font=font, fill=STAMP_FG)
            return out
    raise SharpenError("a %dx%d pixel picture is too small to be marked as model output; use a larger --pad"
                       % img.size)


def stamp(img, item, date, model):
    """The picture marked as model output, under a band saying the same and from which scene and date."""
    return _banner(_mark(img), [STAMP, "%s  %s" % (date, model), item], STAMP_FG, STAMP_BG)


def compose(pictures, scenes, model, legend):
    """Lay out the 2x2 panel: before above after, native 10 m left of sharpened.

    `pictures` is [[native, sharp], [native, sharp]] and `scenes` the (item, date) of each row. Returns the canvas
    and, in the same 2x2 order, the (left, top, right, bottom) box each picture occupies on it.
    """
    cells = []
    for when, (native, sharp), (item, date) in zip(("before", "after"), pictures, scenes):
        cells.append([_banner(native, ["%s: native %d m" % (when, RES), date, item], LABEL_FG, LABEL_BG),
                      stamp(sharp, item, date, model)])
    cell_w = cells[0][0].width
    heights = [max(c.height for c in row) for row in cells]
    width = 2 * cell_w + GAP
    lines = _wrap([legend], width)
    canvas = Image.new("RGB", (width, sum(heights) + GAP * 2 + len(lines) * LINE_PX + PAD_PX), "white")
    boxes, top = [], 0
    for row, height, shown in zip(cells, heights, pictures):
        boxes.append([])
        for col, (cell, picture) in enumerate(zip(row, shown)):
            left = col * (cell_w + GAP)
            # Aligned at the bottom, so the two pictures of a row are level however tall their bands are.
            canvas.paste(cell, (left, top + height - cell.height))
            x = left + (cell_w - picture.width) // 2
            boxes[-1].append((x, top + height - picture.height, x + picture.width, top + height))
        top += height + GAP
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((PAD_PX, top + i * LINE_PX), line, font=_font(), fill=LABEL_FG)
    return canvas, boxes


def _picture(refl, low, high, outlines):
    """(4, H, W) reflectance as true colour, masked pixels flat, with the zone rings drawn over."""
    rgb = refl[:3].transpose(1, 2, 0)
    missing = ~np.isfinite(refl).all(0)
    out = np.clip((np.nan_to_num(rgb) - low) / (high - low) * 255 + 0.5, 0, 255).astype("uint8")
    out[missing] = MASK_RGB
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    for points in outlines:
        draw.line(points + points[:1], fill=OUTLINE, width=1)
    return img


def _project(polygons, crs):
    """The polygons with their longitudes and latitudes turned into positions in `crs`."""
    return [[list(zip(*transform("EPSG:4326", crs, [p[0] for p in ring], [p[1] for p in ring]))) for ring in rings]
            for rings in polygons]


def _outlines(polygons, left, top):
    """Every ring as positions on the sharpened picture whose top left corner is at (left, top)."""
    return [[(math.floor((x - left) * SCALE / RES), math.floor((top - y) * SCALE / RES)) for x, y in ring]
            for rings in polygons for ring in rings]


def _inside(polygons, left, top, shape, res=RES):
    """The pixels of a grid with that corner, (H, W) shape and pixel size which a zone touches."""
    shapes = [{"type": "Polygon", "coordinates": rings} for rings in polygons]
    return geometry_mask(shapes, shape, Affine(res, 0, left, 0, -res, top), all_touched=True, invert=True)


# ---------------------------------------------------------------- commands

def _write_pair(canvas, record, out, sidecar):
    """Write the panel and its record, or neither: a panel whose origin is not recorded must not be left about.

    Both are written under other names first, so that a failure there leaves any earlier pair as it was.
    """
    parts = [path.with_name("%s.%d.part" % (path.name, os.getpid())) for path in (out, sidecar)]
    try:
        canvas.save(parts[0], "PNG")
        parts[1].write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        os.replace(parts[0], out)
        try:
            os.replace(parts[1], sidecar)
        except OSError:
            out.unlink()
            sidecar.unlink(missing_ok=True)
            raise
    finally:
        for part in parts:
            part.unlink(missing_ok=True)


def _check_out(out, source, suffixes, *beside, option="--out", kind="zones"):
    """The path to write and those `beside` it, which differ from it by suffix.

    They are refused now if writing them would fail after the work or destroy the source, the zones or truth file.
    """
    out = Path(out)
    if out.suffix.lower() not in suffixes:
        raise SharpenError("%s must name a %s file, got %s" % (option, " or ".join(suffixes), out))
    paths = [out] + [out.with_suffix(suffix) for suffix in beside]
    for path in paths:
        if path.is_dir():
            raise SharpenError("%s: %s is a folder" % (option, path))
        if path.exists() and Path(source).exists() and path.samefile(source):
            raise SharpenError("%s: writing %s would overwrite the %s file" % (option, path, kind))
    try:
        with tempfile.TemporaryFile(dir=out.parent):
            pass
    except OSError as e:
        raise SharpenError("%s: cannot write in %s: %s" % (option, out.parent, e.strerror)) from None
    return paths


def _check_new(path, truth, suffix, option):
    """The path of a file that must not exist yet: a result or a crop file is the record of one run."""
    path, = _check_out(path, truth, (suffix,), option=option, kind="truth")
    if path.exists():
        raise SharpenError("%s: %s exists already; name a new file" % (option, path))
    return path


def _check_size(bbox, pad, yes):
    """Exit 2 when the two scenes' windows are over the download gate and `yes` is not set."""
    west, south, east, north = bbox
    around = 2 * (pad + HIDDEN_M)
    wide = (east - west) * 111320 * math.cos(math.radians((south + north) / 2)) + around
    high = (north - south) * 110574 + around
    # Two scenes of four 16-bit bands and a quarter as many one-byte classes, before compression.
    size = 2 * (wide / RES) * (high / RES) * (len(BANDS) * 2 + 0.25)
    if size > GATE_BYTES and not yes:
        _exit(2, "Reading %.1f x %.1f km from two scenes is up to %.0f MB. Rerun with --yes to agree to it, or "
                 "use smaller zones." % (wide / 1000, high / 1000, size / 1e6))


def _open_scenes(a, pad):
    """The zones, the loaded model and the two scenes over the zones, read `pad` metres and the hidden margin wider."""
    if a.before == a.after:
        raise SharpenError("--before and --after are the same scene, %s" % a.before)
    polygons = load_zones(a.zones)
    lons = [x for rings in polygons for x, _ in rings[0]]
    lats = [y for rings in polygons for _, y in rings[0]]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    _check_size(bbox, pad, a.yes)
    net = load_model(a.model, yes=a.yes)
    before, after = (read_crop(item, bbox, pad_m=pad + HIDDEN_M) for item in (a.before, a.after))
    same_ground(before, after)
    if before.date > after.date:
        raise SharpenError("--before %s is dated %s, later than --after %s, dated %s; swap them"
                           % (before.item, before.date, after.item, after.date))
    return polygons, net, before, after


def cmd_pair(a):
    if not (math.isfinite(a.pad) and a.pad >= 0):
        raise SharpenError("--pad must be zero or a positive number of metres, got %r" % a.pad)
    out, sidecar = _check_out(a.out, a.zones, (".png",), ".json")
    polygons, net, before, after = _open_scenes(a, a.pad)
    cut = slice(MARGIN, -MARGIN)
    left, top = before.transform.c + MARGIN * RES, before.transform.f - MARGIN * RES  # of what is shown
    zones = _project(polygons, before.crs)
    inside = _inside(zones, left, top, before.scl[cut, cut].shape)
    native = []
    for crop in (before, after):
        refl = masked(crop)[:, cut, cut]
        hidden = np.isnan(refl).any(0)
        print("%s (%s): %.1f%% masked inside the zones, %.1f%% in the area shown"
              % (crop.item, crop.date, 100 * hidden[inside].mean(), 100 * hidden.mean()))
        if hidden[inside].all():
            raise SharpenError("nothing usable over the zones in %s: it is all cloud, shadow or no data; choose "
                               "another scene" % crop.item)
        native.append(refl)

    # One stretch for all four pictures, so a difference between them is a difference in the data.
    values = np.concatenate([refl[:3][np.isfinite(refl[:3])] for refl in native])
    low, high = (float(v) for v in np.percentile(values, (1, 99)))
    high = max(high, low + 0.05)  # a flat scene is not stretched until its noise looks like detail

    outlines = _outlines(zones, left, top)
    pictures = []
    for crop, refl in zip((before, after), native):
        sharp = sharpen(masked(crop), net)[:, MARGIN * SCALE:-MARGIN * SCALE, MARGIN * SCALE:-MARGIN * SCALE]
        enlarged = refl.repeat(SCALE, 1).repeat(SCALE, 2)
        pictures.append([_picture(enlarged, low, high, outlines), _picture(sharp, low, high, outlines)])

    canvas, _ = compose(pictures, [(c.item, c.date) for c in (before, after)], a.model,
                        "Yellow line: zone. Magenta: cloud, shadow or no data, not sharpened. One colour stretch "
                        "for all four. Left: %d m pixels enlarged %dx. Right: %g m model output."
                        % (RES, SCALE, RES / SCALE))

    height, width = native[0].shape[1:]
    record = {
        "items": {"before": before.item, "after": after.item},
        "dates": {"before": before.date, "after": after.date},
        "baselines": {"before": before.baseline, "after": after.baseline},
        "model": a.model,
        "weights_sha256": {name: f["sha256"] for name, f in WEIGHTS[a.model]["files"].items()},
        "bbox": {"crs": "EPSG:4326",
                 "lonlat": list(transform_bounds(before.crs, "EPSG:4326", left, top - height * RES,
                                                  left + width * RES, top))},
        "stretch": {"low": low, "high": high},
    }
    _write_pair(canvas, record, out, sidecar)
    print("wrote %s and %s" % (out, sidecar))


CLOUD = (3, 8, 9, 10)  # scene classes for cloud shadow, cloud and cirrus
# Bands of one scene are taken up to about a second apart, which displaces a high cloud's colours by up to about 90 m
# on the ground. That and thin edges lie outside the classified cloud and look like streaks.
CLOUD_M = 100
CONTEXT_M = 200  # searched around the zones, so a line that crosses a zone's border is seen whole
UNCHECKED = 0.5  # masked share from which a zone is reported as not checked

# Whether each model passed the test on known lines, and its threshold, which choose_threshold set on the tune split.
VALIDATION = {
    "lite": {"status": "failed", "thresh": 0.12},
    "full": {"status": "failed", "thresh": 0.06},
}
BICUBIC_THRESH = 0.08  # plain interpolation is blurrier, so it is compared at a threshold of its own


def cloud_margin(scl):
    """The pixels that are cloud or shadow, or within CLOUD_M of one."""
    cloud = np.isin(scl, CLOUD)
    return distance_transform_edt(~cloud) * RES <= CLOUD_M if cloud.any() else cloud


def _unvalidated(model):
    """Why this model's lines may not be reported, or None if they may."""
    status, thresh = VALIDATION[model]["status"], VALIDATION[model]["thresh"]
    if status == "untested":
        return "the %s model is untested against known lines" % model
    if status != "passed":
        return "the %s model's test against known lines ended as: %s" % (model, status)
    return None if thresh else "the %s model has no threshold from its test" % model


def cmd_narrow(a):
    reason = _unvalidated(a.model)
    if reason:
        print("UNVALIDATED: not a finding (%s). No file was written." % reason)
        return
    thresh = VALIDATION[a.model]["thresh"]
    out, = _check_out(a.out, a.zones, (".geojson", ".json"))
    polygons, net, before, after = _open_scenes(a, CONTEXT_M)
    hidden = cloud_margin(before.scl) | cloud_margin(after.scl)
    hidden |= np.isnan(masked(before)).any(0) | np.isnan(masked(after)).any(0)

    cut, fine = slice(MARGIN, -MARGIN), slice(MARGIN * SCALE, -MARGIN * SCALE)
    left, top = before.transform.c + MARGIN * RES, before.transform.f - MARGIN * RES
    zones = _project(polygons, before.crs)
    seen = hidden[cut, cut]
    shares = [float(seen[_inside([zone], left, top, seen.shape)].mean()) for zone in zones]
    status = ["not checked" if share >= UNCHECKED else "checked" for share in shares]
    for i, (share, word) in enumerate(zip(shares, status), 1):
        print("zone %d: %.1f%% masked on either date (cloud, shadow, no data, and %d m around cloud): %s"
              % (i, 100 * share, CLOUD_M, word))
    if min(shares) == 1:
        raise SharpenError("nothing usable over the zones in %s and %s together: it is all cloud, shadow or no data; "
                           "choose another scene" % (before.item, after.item))

    px = RES / SCALE
    sharp = [sharpen(np.where(hidden, np.float32(np.nan), crop.refl), net)[:, fine, fine] for crop in (before, after)]
    inside = np.stack([_inside([zone], left, top, sharp[0].shape[1:], px) for zone in zones])

    def within(line):
        x, y = line.coords.round().astype(int).T
        return inside[:, y, x]

    leads = [part for line in new_lines(*sharp, px, thresh) for part in _parts(line, within(line).any(0), px)]

    sources = {when: {"item": crop.item, "date": crop.date} for when, crop in (("before", before), ("after", after))}
    words = {"brightness": {1: "brighter", -1: "darker"}, "ndwi": {1: "drier", -1: "wetter"}}
    features = []
    for line in leads:
        crossed = np.flatnonzero(within(line).any(1))
        lon, lat = transform(before.crs, "EPSG:4326", left + (line.coords[:, 0] + 0.5) * px,
                             top - (line.coords[:, 1] + 0.5) * px)
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[round(p, 6) for p in q] for q in zip(lon, lat)]},
            "properties": {
                "length_m": round(line.length_m, 1), "width_m": round(line.width_m, 1),
                "contrast": round(line.contrast, 3), "contrast_in": line.layer,
                "sign": words[line.layer][line.sign], **sources, "model": a.model,
                "zone": [int(i) + 1 for i in crossed],
                "zone_status": "checked" if all(status[i] == "checked" for i in crossed) else "not checked",
                "check": "Lead only: check NAIP or a ground photo.",
                "counts_only_if": "It counts only if the 10 m series agrees or NAIP shows it."}})
    record = {
        "type": "FeatureCollection",
        "notice": "These are leads, not findings: lines drawn by a model that sharpens 10 m pixels.",
        **sources, "model": a.model, "thresh": thresh,
        "weights_sha256": {name: f["sha256"] for name, f in WEIGHTS[a.model]["files"].items()},
        "zones": [{"zone": i, "status": word, "masked_share": round(share, 3)}
                  for i, (share, word) in enumerate(zip(shares, status), 1)],
        "features": features,
    }
    part = out.with_name("%s.%d.part" % (out.name, os.getpid()))
    try:
        part.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    print("%d lead%s, not findings: check NAIP or a ground photo. Wrote %s"
          % (len(leads), "" if len(leads) == 1 else "s", out))
    if not leads and "checked" in status:
        print("No lead in the zones that were checked. That does not show that nothing changed there.")


def _item_window(item):
    """The scene, box and padding that read_crop is given for an item."""
    lons, lats = zip(*item["points"])
    # A line due north or east has a box without width, which read_crop refuses.
    bbox = (min(lons) - 1e-6, min(lats) - 1e-6, max(lons) + 1e-6, max(lats) + 1e-6)
    return item["scene"], bbox, AROUND_M + HIDDEN_M


def _read_items(items):
    """The crop of every item. One that cannot be read may show anything, so without it there is no score at all."""
    crops, failed = [], []
    for item in items:
        scene, bbox, pad = _item_window(item)
        try:
            crops.append(read_crop(scene, bbox, pad_m=pad))
        except SharpenError as e:
            failed.append("  %s unreadable: %s" % (item["id"], e))
    if failed:
        raise SharpenError("%d of %d items could not be read, so nothing was scored or saved; run it again\n%s"
                           % (len(failed), len(items), "\n".join(failed)))
    return crops


def _save_crops(path, items, truth_sha256, crops):
    """Write the crops as arrays and JSON text, neither of which can run code when it is loaded."""
    about = {"truth_sha256": truth_sha256, "crops": [
        {"id": item["id"], "window": _item_window(item), "transform": list(crop.transform)[:6], "crs": crop.crs,
         "item": crop.item, "date": crop.date, "baseline": crop.baseline} for item, crop in zip(items, crops)]}
    arrays = {"%s_%d" % (name, i): getattr(crop, name) for i, crop in enumerate(crops) for name in ("refl", "scl")}
    part = path.with_name("%s.%d.part" % (path.name, os.getpid()))
    try:
        with open(part, "wb") as f:
            np.savez_compressed(f, about=np.array(json.dumps(about)), **arrays)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _load_crops(path, items, truth_sha256):
    """The crops saved for exactly these items, and the sha256 of their file."""
    try:
        raw = Path(path).read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            about = json.loads(str(f["about"]))
            if about["truth_sha256"] != truth_sha256:
                raise SharpenError("crop file %s was made from another truth file" % path)
            windows = [(item["id"], _item_window(item)) for item in items]
            if [(c["id"], (c["window"][0], tuple(c["window"][1]), c["window"][2])) for c in about["crops"]] != windows:
                raise SharpenError("crop file %s holds other ground than is scored now; save it again" % path)
            crops = [Crop(refl=f["refl_%d" % i], scl=f["scl_%d" % i], transform=Affine(*c["transform"]), crs=c["crs"],
                          item=c["item"], date=c["date"], baseline=c["baseline"])
                     for i, c in enumerate(about["crops"])]
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile) as e:
        raise SharpenError("crop file %s: %s: %s" % (path, type(e).__name__, e)) from None
    return crops, hashlib.sha256(raw).hexdigest()


def _item_image(item, crop, net):
    """One item's 2.5 m image and its points in pixels of that image."""
    fine = slice(MARGIN * SCALE, -MARGIN * SCALE)
    img = (sharpen(masked(crop), net) if net else bicubic(masked(crop)))[:, fine, fine]
    px, left, top = RES / SCALE, crop.transform.c + HIDDEN_M, crop.transform.f - HIDDEN_M
    x, y = transform("EPSG:4326", crop.crs, *zip(*item["points"]))
    return img, [((e - left) / px - 0.5, (top - n) / px - 0.5) for e, n in zip(x, y)]


def _versions():
    """What made a result: this file by its hash, and the packages that are installed."""
    out = {"sharpen.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "python": platform.python_version()}
    for name in ("numpy", "scipy", "rasterio", "pillow", "torch", "sen2sr", "mamba-ssm"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def _print_tally(name, t):
    def rate(k, n, bounds):
        return "%d of %d" % (k, n) + (" = %.3f (95 %% interval %.3f to %.3f)" % ((k / n,) + bounds) if n else "")
    print("%s: hits %s; false features %s%s" % (
        name, rate(t["hits"], t["lines"], t["hit_interval"]), rate(t["false"], t["patches"], t["false_interval"]),
        "; missing: " + ", ".join(t["missing"]) if t["missing"] else ""))


def cmd_validate(a):
    if a.save_crops:
        if a.model or a.crops or a.out or a.tune or a.thresh is not None or a.without:
            raise SharpenError("--save-crops only reads and saves; give it no option but --truth")
        path = _check_new(a.save_crops, a.truth, ".npz", "--save-crops")
        items, sha256 = load_truth(a.truth)
        _save_crops(path, items, sha256, _read_items(items))
        print("wrote the crops of %d items to %s" % (len(items), path))
        return
    if not a.model:
        raise SharpenError("--model is needed to score")
    items, sha256 = load_truth(a.truth)
    split = items[0]["split"]
    without = [name.strip() for name in a.without.split(",") if name.strip()]
    unknown = set(without) - {item["id"] for item in items}
    if unknown:
        raise SharpenError("--without: not in the truth file: %s" % ", ".join(sorted(unknown)))
    if a.tune and split != "tune":
        raise SharpenError("--tune: thresholds are set on the tune split only, and this file holds the %s split"
                           % split)
    if a.thresh is not None and split == "test":
        raise SharpenError("--thresh: the test split is scored only at the threshold set beforehand")
    if split == "test" and not (a.crops and a.out):
        raise SharpenError("the test split is scored only with both --crops and --out, or its result would be seen "
                           "without a record that s1_verdict accepts")
    thresh = a.thresh
    if thresh is None and not a.tune:
        thresh = BICUBIC_THRESH if a.model == "bicubic" else VALIDATION[a.model]["thresh"]
        if thresh is None:
            raise SharpenError("the %s image has no threshold yet; give --thresh or --tune" % a.model)
    out = _check_new(a.out, a.truth, ".json", "--out") if a.out else None
    crops, crops_sha256 = _load_crops(a.crops, items, sha256) if a.crops else (_read_items(items), None)
    net = None if a.model == "bicubic" else load_model(a.model, yes=a.yes)

    steps = GRID if a.tune else [thresh]
    scored = {step: [] for step in steps}
    for item, crop in zip(items, crops):
        about = {**{key: item[key] for key in ("id", "kind", "area", "scene")},
                 "date": crop.date, "baseline": crop.baseline}
        img, coords = _item_image(item, crop, net)
        for step in steps:
            scored[step].append({**about, **score(img, {"kind": item["kind"], "coords": coords}, step)})

    record = {"truth_file": Path(a.truth).name, "truth_sha256": sha256, "crops_sha256": crops_sha256,
              "split": split, "model": a.model}
    if a.tune:
        curve = [{"thresh": step, **tally(scored[step])} for step in steps]
        print("%s, %s split\nthresh  hits  of  false  of  false rate" % (a.model, split))
        for p in curve:
            print("%6.2f %5d %3d %6d %3d  %s" % (p["thresh"], p["hits"], p["lines"], p["false"], p["patches"],
                                              "none scored" if p["false_rate"] is None else "%.3f" % p["false_rate"]))
        thresh = choose_threshold(curve)
        print("chosen: %.2f, the lowest from which the false-feature rate is at most %g there and at every higher step"
              % (thresh, TUNE_RATE))
        record["curve"] = curve
    results = scored[thresh]
    areas = sorted({item["area"] for item in items})
    record.update(
        thresh=thresh, overall=tally(results),
        areas={area: tally([r for r in results if r["area"] == area]) for area in areas},
        without={"ids": without, **tally([r for r in results if r["id"] not in without])} if without else None,
        weights_sha256=None if net is None else {n: f["sha256"] for n, f in WEIGHTS[a.model]["files"].items()},
        versions=_versions(), items=results)

    print("%s at threshold %g, %s split" % (a.model, thresh, split))
    _print_tally("overall", record["overall"])
    for area in areas:
        _print_tally(area, record["areas"][area])
    if without:
        _print_tally("without " + ", ".join(without), record["without"])
    for r in results:
        if r["result"] in ("miss", "false", "masked"):
            print("  %s %s%s" % (r["id"], r["result"], ": " + r["reason"] if "reason" in r else ""))
    if min(record["overall"]["lines"], record["overall"]["patches"]) < MIN_ITEMS:
        print("INCOMPLETE: a verdict needs at least %d lines and %d empty patches, and this split has %d and %d scored"
              % (MIN_ITEMS, MIN_ITEMS, record["overall"]["lines"], record["overall"]["patches"]))
    if out:
        part = out.with_name("%s.%d.part" % (out.name, os.getpid()))
        try:
            part.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
        print("wrote %s" % out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("pair", help="before and after, native 10 m beside sharpened 2.5 m")
    failed = "failed its test on known lines (S1): prints UNVALIDATED and writes nothing"
    narrow = commands.add_parser("narrow", help=failed,
                                 description="List new narrow lines between two dates. It " + failed + ".")
    for command, run in ((pair, cmd_pair), (narrow, cmd_narrow)):
        command.set_defaults(run=run)
        command.add_argument("--zones", required=True, help="GeoJSON polygons in longitude and latitude")
        command.add_argument("--before", required=True, help="Sentinel-2 L2A item ID")
        command.add_argument("--after", required=True, help="Sentinel-2 L2A item ID")
        command.add_argument("--model", choices=sorted(WEIGHTS), default="lite")
        command.add_argument("--yes", action="store_true", help="agree to a download over 50 MB")
    pair.add_argument("--out", required=True, help="the .png to write; a .json record goes beside it")
    pair.add_argument("--pad", type=float, default=200, help="metres shown around the zones (default 200)")
    narrow.add_argument("--out", required=True, help="a .geojson, which is not written: see above")
    validate = commands.add_parser("validate", help="score the lines found in an image type against known lines")
    validate.set_defaults(run=cmd_validate)
    validate.add_argument("--truth", required=True, help="GeoJSON of known lines and empty patches of one split")
    validate.add_argument("--model", choices=sorted(WEIGHTS) + ["bicubic"])
    validate.add_argument("--save-crops", help="a new .npz to write with every item's crop, instead of scoring")
    validate.add_argument("--crops", help="score from such a file, without the network")
    level = validate.add_mutually_exclusive_group()
    level.add_argument("--thresh", type=float, help="in place of the threshold kept for this image type")
    level.add_argument("--tune", action="store_true", help="find the threshold, on the tune split only")
    validate.add_argument("--without", default="", help="ids, with commas, to leave out of a second score")
    validate.add_argument("--yes", action="store_true", help="agree to a download over 50 MB")
    validate.add_argument("--out", help="a new .json to write with the result of every item")
    a = parser.parse_args(argv)
    try:
        a.run(a)
    except (SharpenError, OSError) as e:
        print(e, file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
