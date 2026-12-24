"""Models, tiling and the bicubic comparison. Needs torch, sen2sr and safetensors; makes no network calls."""
import hashlib
import http.client
import io
import json
import struct
import sys
import types
import urllib.error

import numpy as np
import pytest
import torch

import sharpen as sh
from sharpen import SharpenError, bicubic, check_hash, ensure_weights, load_model, sharpen


def repeat4(batch):
    return batch.repeat(4, 2).repeat(4, 3)


def no_net(batch):
    raise AssertionError("the network was run")


def noise(h, w, seed=0):
    return np.random.default_rng(seed).random((4, h, w), dtype="float32")


SHAPES = [(128, 128), (90, 300), (300, 90), (257, 129), (1, 1), (1, 200), (20, 20), (20, 131), (2, 3)]


# Tiling

@pytest.mark.parametrize("h,w", SHAPES)
def test_tiling_shape_and_no_seams(h, w):
    x = noise(h, w)
    y = sharpen(x, repeat4)
    assert y.shape == (4, 4 * h, 4 * w) and y.dtype == np.float32
    np.testing.assert_allclose(y, x.repeat(4, 1).repeat(4, 2), atol=1e-5)


@pytest.mark.parametrize("overlap", [0, 1, 32, 64, 100])
def test_any_overlap_covers_the_crop(overlap):
    x = noise(150, 301)
    np.testing.assert_allclose(sharpen(x, repeat4, overlap), x.repeat(4, 1).repeat(4, 2), atol=1e-5)


@pytest.mark.parametrize("overlap", [-1, 128])
def test_impossible_overlap_is_an_error(overlap):
    with pytest.raises(SharpenError, match="overlap"):
        sharpen(noise(8, 8), repeat4, overlap)


@pytest.mark.parametrize("h,w", SHAPES + [(1000, 7)])
def test_blend_weights_sum_to_one_up_to_the_borders(h, w):
    ones = sharpen(noise(h, w), lambda b: np.ones((len(b), 4, 512, 512), "float32"))
    np.testing.assert_allclose(ones, 1, atol=1e-6)


def numbered():
    """A net whose output is the running number of the tile, so the blend itself shows in the result."""
    count = [0]

    def net(batch):
        first = count[0]
        count[0] += len(batch)
        values = np.arange(first, count[0], dtype="float32")[:, None, None, None]
        return np.broadcast_to(values, (len(batch), 4, 512, 512))
    return net


# With its margin a 96 px axis fills one tile and a 192 px axis two, at 0 and 96. The two share padded columns 96 to
# 127, which are output columns 384 to 511 before the margin's 64 are trimmed from each side.
TWO_TILES = np.concatenate([np.zeros(384), (np.arange(128) + 0.5) / 128, np.ones(384)])[64:-64]


def test_overlap_is_a_linear_ramp_between_tiles():
    y = sharpen(noise(96, 192), numbered())
    np.testing.assert_allclose(y, np.broadcast_to(TWO_TILES, (4, 384, 768)), atol=1e-6)


def test_ramp_runs_down_rows_as_well():
    y = sharpen(noise(192, 96), numbered())
    np.testing.assert_allclose(y, np.broadcast_to(TWO_TILES[:, None], (4, 768, 384)), atol=1e-6)


@pytest.mark.parametrize("h,w", SHAPES + [(300, 411), (96, 97)])
def test_tile_edge_artefacts_do_not_reach_the_crop(h, w):
    def bad_edges(batch):
        out = np.zeros((len(batch), 4, 512, 512), "float32")
        out[:, :, 0], out[:, :, -1], out[:, :, :, 0], out[:, :, :, -1] = 1, 1, 1, 1
        return out
    assert sharpen(noise(h, w), bad_edges).max() < 0.01  # borders of the crop included


def test_margin_mirrors_the_crop():
    seen = []

    def net(batch):
        seen.append(batch.copy())
        return repeat4(batch)
    x = noise(96, 96)
    sharpen(x, net)
    np.testing.assert_array_equal(seen[0][0], np.pad(x, ((0, 0), (16, 16), (16, 16)), "reflect"))


def test_batches_are_bounded():
    sizes = []

    def net(batch):
        assert batch.shape[1:] == (4, 128, 128) and batch.dtype == np.float32
        sizes.append(len(batch))
        return repeat4(batch)
    sharpen(noise(500, 500), net)
    assert sum(sizes) == 36 and max(sizes) <= sh.BATCH <= 8


@pytest.mark.parametrize("shape", [(3, 20, 20), (20, 20), (4, 0, 20)])
@pytest.mark.parametrize("run", [bicubic, lambda x: sharpen(x, repeat4)])
def test_wrong_input_shape_is_an_error(run, shape):
    with pytest.raises(SharpenError, match="4, H, W"):
        run(np.zeros(shape, "float32"))


def test_wrong_or_broken_net_output_is_an_error():
    with pytest.raises(SharpenError, match="shape"):
        sharpen(noise(20, 20), lambda b: b)
    # Passed on, it would be indistinguishable from missing data.
    with pytest.raises(SharpenError, match="finite"):
        sharpen(noise(20, 20), lambda b: repeat4(b) * np.nan)


# Missing data

BOTH = pytest.mark.parametrize("run", [bicubic, lambda x: sharpen(x, repeat4)], ids=["bicubic", "sharpen"])


def test_nan_stays_nan():
    x = np.ones((4, 128, 128), "float32")
    x[:, 10, 10] = np.nan
    assert np.isnan(sharpen(x, repeat4)[:, 40:44, 40:44]).all()


@BOTH
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_one_missing_band_blanks_all_bands_of_that_pixel_only(run, bad):
    x = noise(60, 150)
    x[2, 10, 20] = bad
    x[0, 59, 149] = bad
    want = np.zeros((240, 600), bool)
    want[40:44, 80:84] = want[236:, 596:] = True
    y = run(x)
    assert (np.isnan(y) == want).all() and np.isfinite(y[:, ~want]).all()
    assert (~np.isfinite(x)).sum() == 2  # the input is left alone


@BOTH
def test_missing_data_makes_no_edge_beside_the_mask(run):
    x = np.full((4, 40, 40), 0.3, "float32")
    x[:, 12:25, 7:19] = np.nan
    y = run(x)
    np.testing.assert_allclose(y[np.isfinite(y)], 0.3, atol=1e-6)


def test_net_is_given_local_values_for_missing_pixels():
    seen = []

    def net(batch):
        seen.append(batch.copy())
        return repeat4(batch)
    col = np.arange(128, dtype="float32")
    x = np.broadcast_to(col, (4, 128, 128)).copy()
    x[1, 50, 60:63] = np.nan
    sharpen(x, net)
    m = sh.MARGIN
    got = seen[0][0][:, m + 50, m + 60:m + 63]
    assert np.isfinite(seen[0]).all() and (abs(got - col[60:63]) <= 1).all()


@BOTH
def test_bands_of_one_pixel_are_filled_from_the_same_place(run):
    x = noise(30, 30)
    x[1, 5, 5] = np.nan
    y = run(x)
    x[3, 5, 5] = 1e6  # hidden with the rest of its pixel, so it must not reach the neighbours
    np.testing.assert_array_equal(run(x), y)


@BOTH
def test_all_missing_returns_all_missing(run):
    y = run(np.full((4, 9, 200), np.nan, "float32"))
    assert y.shape == (4, 36, 800) and np.isnan(y).all()


def test_all_missing_does_not_run_the_net():
    assert np.isnan(sharpen(np.full((4, 9, 9), np.nan, "float32"), no_net)).all()


# Bicubic

@pytest.mark.parametrize("h,w", SHAPES)
def test_bicubic_shape(h, w):
    y = bicubic(noise(h, w))
    assert y.shape == (4, 4 * h, 4 * w) and y.dtype == np.float32 and np.isfinite(y).all()


def test_bicubic_keeps_pixel_positions():
    x = np.broadcast_to(np.arange(50, dtype="float32"), (4, 30, 50)).copy()
    where = (np.arange(200) + 0.5) / 4 - 0.5
    np.testing.assert_allclose(bicubic(x)[:, :, 12:-12], np.broadcast_to(where[12:-12], (4, 120, 176)), atol=1e-4)


def test_bicubic_fill_reaches_no_further_than_the_kernel():
    x = noise(40, 40)
    clean = bicubic(x)
    x[:, 20, 20] = np.nan
    changed = np.isnan(bicubic(x)) | (bicubic(x) != clean)
    rows, cols = np.nonzero(changed.any(0))
    assert rows.min() >= 72 and rows.max() < 92 and cols.min() >= 72 and cols.max() < 92


# Weights

def test_bad_hash_refused(tmp_path):
    f = tmp_path / "m"
    f.write_bytes(b"x")
    with pytest.raises(SharpenError, match="sha256"):
        check_hash(f, "0" * 64)
    check_hash(f, hashlib.sha256(b"x").hexdigest())


def test_every_weight_file_is_pinned():
    assert set(sh.WEIGHTS) == {"lite", "full"}
    for spec in sh.WEIGHTS.values():
        assert set(spec["files"]) == {"model.safetensor", "hard_constraint.safetensor"}
        for f in spec["files"].values():
            assert spec["revision"] in f["url"] and f["url"].startswith("https://")
            assert len(f["sha256"]) == 64 and f["bytes"] > 0


GOOD = {"model.safetensor": b"m" * 3000, "hard_constraint.safetensor": b"h" * 100}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Tiny weights served in place of the hub. `hub.body` can be changed; `hub.calls` lists the URLs asked for."""
    hub = types.SimpleNamespace(body=dict(GOOD), calls=[], cache=tmp_path / "cache")
    files = {n: {"url": "https://x/r1/" + n, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
             for n, b in GOOD.items()}
    monkeypatch.setattr(sh, "WEIGHTS", {"lite": {"revision": "r1", "files": files}})
    monkeypatch.setattr(sh, "CACHE", hub.cache)
    monkeypatch.setattr(sh.time, "sleep", lambda s: None)

    def urlopen(req, timeout):
        hub.calls.append(req.full_url)
        body = hub.body[req.full_url.rsplit("/", 1)[1]]
        if isinstance(body, list):
            body = body.pop(0)
        if isinstance(body, Exception):
            raise body
        return io.BytesIO(body) if isinstance(body, bytes) else body
    monkeypatch.setattr(sh.urllib.request, "urlopen", urlopen)
    hub.files = lambda: sorted(p.name for p in hub.cache.rglob("*") if p.is_file())
    return hub


def test_weights_are_downloaded_once(hub):
    folder = ensure_weights("lite", False)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == GOOD
    assert ensure_weights("lite", False) == folder and len(hub.calls) == 2


def test_cached_weights_are_checked_every_time(hub, capsys):
    folder = ensure_weights("lite", False)
    (folder / "model.safetensor").write_bytes(b"z" * 3000)
    with pytest.raises(SystemExit) as e:
        ensure_weights("lite", False)
    assert e.value.code == 3 and "sha256" in capsys.readouterr().err
    assert hub.files() == ["hard_constraint.safetensor"]


def test_download_with_wrong_hash_is_removed(hub, capsys):
    hub.body["model.safetensor"] = b"z" * 3000
    with pytest.raises(SystemExit) as e:
        ensure_weights("lite", False)
    assert e.value.code == 3 and "sha256" in capsys.readouterr().err
    assert "model.safetensor" not in hub.files() and not any("part" in n for n in hub.files())


class Dropped(io.BytesIO):
    def read(self, n=-1):
        raise http.client.IncompleteRead(super().read(1000))


def test_interrupted_download_leaves_nothing_and_is_retried(hub):
    hub.body["model.safetensor"] = [Dropped(b"m" * 2000), b"m" * 1500, GOOD["model.safetensor"]]
    folder = ensure_weights("lite", False)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == GOOD


@pytest.mark.parametrize("fault", [urllib.error.URLError("down"), urllib.error.HTTPError("u", 404, "x", {}, None)])
def test_unreachable_hub_exits_3(hub, capsys, fault):
    hub.body["model.safetensor"] = fault
    with pytest.raises(SystemExit) as e:
        ensure_weights("lite", False)
    assert e.value.code == 3 and "model.safetensor" in capsys.readouterr().err
    assert not any("part" in n for n in hub.files())


def test_full_disk_is_not_called_a_download_failure(hub, monkeypatch, capsys):
    def full(self, data):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(sh.Path, "write_bytes", full)
    with pytest.raises(SystemExit) as e:
        ensure_weights("lite", False)
    err = capsys.readouterr().err
    assert e.value.code == 3 and "No space left" in err and "write" in err and "download" not in err
    assert len(hub.calls) == 1


def test_keyboard_interrupt_leaves_no_partial_file(hub):
    class Interrupted(io.BytesIO):
        def read(self, n=-1):
            raise KeyboardInterrupt
    hub.body["model.safetensor"] = Interrupted()
    with pytest.raises(KeyboardInterrupt):
        ensure_weights("lite", False)
    assert "model.safetensor" not in hub.files() and not any("part" in n for n in hub.files())


def test_large_download_needs_yes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sh, "CACHE", tmp_path)
    monkeypatch.setattr(sh.urllib.request, "urlopen", lambda *a, **k: pytest.fail("downloaded"))
    with pytest.raises(SystemExit) as e:
        ensure_weights("full", False)
    err = capsys.readouterr().err
    assert e.value.code == 2 and "56" in err and "MB" in err and "--yes" in err


def test_yes_opens_the_gate(hub, monkeypatch):
    monkeypatch.setattr(sh, "GATE_BYTES", 10)
    with pytest.raises(SystemExit) as e:
        ensure_weights("lite", False)
    assert e.value.code == 2 and not hub.calls
    folder = ensure_weights("lite", True)
    assert ensure_weights("lite", False) == folder  # nothing left to download, so nothing to agree to


def test_unknown_model_is_an_error():
    with pytest.raises(SharpenError, match="lite"):
        ensure_weights("tiny", False)
    with pytest.raises(SharpenError, match="lite"):
        load_model("tiny")


# Models

def test_full_without_cuda_exits_3(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sh, "ensure_weights", lambda *a: pytest.fail("downloaded weights that cannot be used"))
    with pytest.raises(SystemExit) as e:
        load_model("full")
    assert e.value.code == 3 and "--model lite" in capsys.readouterr().err


def test_full_without_mamba_exits_3(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    monkeypatch.delitem(sys.modules, "sen2sr.models.opensr_baseline.mamba", raising=False)
    monkeypatch.setattr(sh, "ensure_weights", lambda *a: pytest.fail("downloaded weights that cannot be used"))
    with pytest.raises(SystemExit) as e:
        load_model("full")
    err = capsys.readouterr().err
    assert e.value.code == 3 and "mamba-ssm" in err and "--model lite" in err


@pytest.mark.parametrize("package", ["torch", "sen2sr", "safetensors"])
@pytest.mark.parametrize("model", ["lite", "full"])
def test_missing_package_names_the_pins(monkeypatch, model, package):
    for name in [n for n in sys.modules if n == package or n.startswith(package + ".")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(SharpenError, match="--with sen2sr==.*--with torch==.*--with safetensors"):
        load_model(model)


def test_lite_that_cannot_be_built_is_not_reported_as_the_full_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "sen2sr.models.opensr_baseline.cnn", None)
    with pytest.raises(SharpenError, match="lite") as e:
        load_model("lite")
    assert "mamba" not in str(e.value) and "--with sen2sr" in str(e.value)


@pytest.mark.parametrize("yes", [False, True])
def test_load_model_passes_yes_on(monkeypatch, yes):
    seen = []

    def stop(model, yes):
        seen.append((model, yes))
        raise SystemExit(2)
    monkeypatch.setattr(sh, "ensure_weights", stop)
    with pytest.raises(SystemExit):
        load_model("lite", yes=yes)
    assert seen == [("lite", yes)]


def save_safetensors(path, tensors):
    from safetensors.torch import save_file
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, path)


def test_lite_runs_end_to_end_on_made_up_weights(tmp_path, monkeypatch):
    torch.manual_seed(0)
    save_safetensors(tmp_path / "model.safetensor", sh._architecture("lite").state_dict())
    save_safetensors(tmp_path / "hard_constraint.safetensor", {"weights": torch.ones(512, 512)})
    monkeypatch.setattr(sh, "ensure_weights", lambda model, yes: tmp_path)
    net = load_model("lite")
    x = noise(128, 128)
    y = net(x[None])
    assert isinstance(y, np.ndarray) and y.shape == (1, 4, 512, 512) and y.dtype == np.float32
    # A constraint that passes every frequency returns the upsampled input, whatever the network's weights are.
    np.testing.assert_allclose(y[0], bicubic(x), atol=1e-4)
    assert sharpen(noise(30, 140), net).shape == (4, 120, 560)


def cached(model):
    folder = sh._folder(model)
    if not all((folder / name).exists() for name in sh.WEIGHTS[model]["files"]):
        pytest.skip("%s weights are not in the cache" % model)
    return folder


def test_real_lite_keeps_the_scene_it_was_given():
    cached("lite")
    net = load_model("lite")
    x = bicubic(noise(10, 45) * 0.3 + 0.05)
    y = sharpen(x, net)
    np.testing.assert_array_equal(y, sharpen(x, net))
    back = y.reshape(4, 40, 4, 180, 4).mean((2, 4))
    assert abs(back - x).mean() <= 0.005


@pytest.mark.parametrize("h,w", [(200, 300), (128, 128), (40, 500)])
def test_real_lite_draws_nothing_on_a_flat_scene(h, w):
    cached("lite")
    y = sharpen(np.full((4, h, w), 0.2, "float32"), load_model("lite"))
    assert abs(y - 0.2).max() <= 0.002  # 1 % of the signal, crop borders included


def test_real_full_weights_fit_the_network(monkeypatch):
    path = cached("full") / "model.safetensor"
    try:
        import mamba_ssm  # noqa: F401
    except ImportError:
        # Only the forward pass needs the compiled scan; the layers and their sizes do not.
        scan = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
        scan.selective_scan_fn = None
        for name in ("mamba_ssm", "mamba_ssm.ops"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, scan.__name__, scan)
        monkeypatch.delitem(sys.modules, "sen2sr.models.opensr_baseline.mamba", raising=False)
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    header.pop("__metadata__", None)
    want = {k: tuple(v.shape) for k, v in sh._architecture("full").state_dict().items()}
    sys.modules.pop("sen2sr.models.opensr_baseline.mamba", None)
    assert {k: tuple(v["shape"]) for k, v in header.items()} == want


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_real_full_keeps_the_scene_it_was_given():
    cached("full")
    pytest.importorskip("mamba_ssm")
    x = bicubic(noise(10, 45) * 0.3 + 0.05)
    y = sharpen(x, load_model("full"))
    back = y.reshape(4, 40, 4, 180, 4).mean((2, 4))
    assert abs(back - x).mean() <= 0.005


def test_pair_full_without_cuda_stops_before_reading_scenes(tmp_path, monkeypatch, capsys):
    zones = tmp_path / "z.geojson"
    zones.write_text(json.dumps({"type": "Polygon", "coordinates": [[[-91, 30], [-90.999, 30], [-90.999, 30.001]]]}))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sh, "_get_json", lambda url: pytest.fail("read scenes"))
    with pytest.raises(SystemExit) as e:
        sh.main(["pair", "--zones", str(zones), "--before", "a", "--after", "b", "--model", "full",
                 "--out", str(tmp_path / "p.png")])
    assert e.value.code == 3 and "--model lite" in capsys.readouterr().err
