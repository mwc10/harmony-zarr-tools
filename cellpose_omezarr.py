#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["cellpose[gui]>=4.2", "numpy", "tifffile", "zarr>=3.1", "zarrs"]
# ///
"""OME-Zarr 0.5 (HCS plate or image) -> Cellpose: export slices for GUI training, segment into labels/<name>."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate, islice
from pathlib import Path

import numpy as np
import tifffile
import zarr

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})

CANON = "tzyxc"
MIN_ORTHO = 32  # px along z (after anisotropy) for xz/yz training slices


# ---------- OME-Zarr access ----------

def ome(node) -> dict:
    return node.attrs.get("ome", {})


def images(path: str, mode: str) -> list[tuple[str, zarr.Group]]:
    root = zarr.open_group(path, mode=mode)
    stem = Path(path.rstrip("/")).name.removesuffix(".ome.zarr")
    plate = ome(root).get("plate")
    if plate is None:
        return [(stem, root)]
    return [
        (f"{stem}/{w['path']}/{im['path']}", root[f"{w['path']}/{im['path']}"])
        for w in plate["wells"]
        for im in ome(root[w["path"]])["well"]["images"]
    ]


def multiscale(g) -> dict:
    return ome(g)["multiscales"][0]


def axes(g) -> list[str]:
    return [a["name"] for a in multiscale(g)["axes"]]


def array(g, level: int):
    return g[multiscale(g)["datasets"][level]["path"]]


def dims(g, level: int) -> dict:
    return dict(zip(axes(g), array(g, level).shape))


def anisotropy(g, level: int) -> float:
    ct = multiscale(g)["datasets"][level]["coordinateTransformations"]
    s = dict(zip(axes(g), next(t["scale"] for t in ct if t["type"] == "scale")))
    return s.get("z", 1.0) / s.get("y", 1.0)


def channel_index(g, keys: list[str]) -> list[int]:
    names = [c.get("label") for c in ome(g).get("omero", {}).get("channels", [])]
    bad = [k for k in keys if k not in names and not k.isdigit()]
    if bad:
        raise SystemExit(f"{g.path}: no channel {bad}; available {names}")
    return [names.index(k) if k in names else int(k) for k in keys]


def label_names(g) -> list[str]:
    return ome(g["labels"]).get("labels", []) if "labels" in g else []


# ---------- axis plumbing ----------

def canonical(a: np.ndarray, ax: list[str]) -> np.ndarray:
    missing = [k for k in CANON if k not in ax]
    order = [*ax, *missing]
    return a.reshape(a.shape + (1,) * len(missing)).transpose([order.index(k) for k in CANON])


def restore(m: np.ndarray, ax: list[str]) -> np.ndarray:
    """tzyx -> image axes with c=1"""
    m = m[..., None]
    order = [CANON.index(k) for k in ax] + [CANON.index(k) for k in CANON if k not in ax]
    return m.transpose(order).reshape([m.shape[CANON.index(k)] for k in ax])


def read(g, level: int, chans: list[int], **sel: slice) -> np.ndarray:
    ax = axes(g)
    idx = tuple(chans if k == "c" else sel.get(k, slice(None)) for k in ax)
    return canonical(array(g, level).oindex[idx], ax)


def downsample(a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    f = [max(1, round(n / s)) for n, s in zip(a.shape, shape)]
    return a[tuple(slice(0, s * k, k) for s, k in zip(shape, f))]


def pad3(a: np.ndarray) -> np.ndarray:
    """...C -> ...3; cellpose 4 truncates >3 channels but does not pad <3"""
    return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, 3 - a.shape[-1])])


def unique_planes(m: np.ndarray) -> np.ndarray:
    off = np.cumsum([0, *m.max(axis=(1, 2))[:-1]]).astype(m.dtype)
    return np.where(m > 0, m + off[:, None, None], 0)


def stretch(a: np.ndarray, f: float) -> np.ndarray:
    p = np.linspace(0, a.shape[0] - 1, max(1, round(a.shape[0] * f)))
    i = p.astype(int)
    w = (p - i).reshape(-1, *[1] * (a.ndim - 1))
    return ((1 - w) * a[i] + w * a[np.minimum(i + 1, a.shape[0] - 1)]).round().astype(a.dtype)


def prefetch(fn, items, depth: int = 1):
    it = iter(items)
    with ThreadPoolExecutor(depth) as ex:
        q = deque(ex.submit(fn, x) for x in islice(it, depth))
        while q:
            r = q.popleft().result()
            q.extend(ex.submit(fn, x) for x in islice(it, 1))
            yield r


# ---------- export for GUI ----------

def window(rng, n: int, size: int) -> slice:
    size = min(size or n, n)
    s = int(rng.integers(n - size + 1))
    return slice(s, s + size)


def at(rng, n: int) -> slice:
    i = int(rng.integers(n))
    return slice(i, i + 1)


def sample(rng, name: str, g, a) -> Path:
    n = dims(g, a.level)
    d = lambda k: n.get(k, 1)
    aniso = anisotropy(g, a.level)
    planes = a.planes if d("z") * aniso >= MIN_ORTHO else ["xy"]
    plane = str(rng.choice(planes))
    sel = {
        "t": at(rng, d("t")),
        "z": at(rng, d("z")) if plane == "xy" else slice(None),
        "y": at(rng, d("y")) if plane == "xz" else window(rng, d("y"), a.crop),
        "x": at(rng, d("x")) if plane == "yz" else window(rng, d("x"), a.crop),
    }
    v = read(g, a.level, channel_index(g, a.channels), **sel)[0]
    img = {"xy": v[0], "xz": v[:, 0], "yz": v[:, :, 0]}[plane]
    img = pad3(img if plane == "xy" else stretch(img, aniso))
    tag = "_".join(f"{k}{s.start}" for k, s in sel.items() if s.start is not None)
    f = a.out / f"{name.replace('/', '_')}_{plane}_{tag}.tif"
    tifffile.imwrite(f, img, photometric="rgb")
    return f


def launch(path: Path):
    from cellpose.gui import gui
    gui.run(image=str(path))


def cmd_export(a):
    rng = np.random.default_rng(a.seed)
    imgs = [x for p in a.zarr for x in images(p, "r")]
    a.out.mkdir(parents=True, exist_ok=True)
    files = [sample(rng, *imgs[i], a) for i in rng.choice(len(imgs), a.n, replace=a.n > len(imgs))]
    print(f"{len(files)} images -> {a.out}")
    if a.gui:
        launch(files[0])


# ---------- segmentation ----------

def segmenter(a):
    from cellpose import models
    # CellposeModel silently falls back to cpsam_v2 for unknown names/paths
    if not (Path(a.model).exists() or a.model in [*models.MODEL_NAMES, *models.get_user_models()]):
        raise SystemExit(f"model not found: {a.model}; builtin: {models.MODEL_NAMES}")
    model = models.CellposeModel(gpu=not a.cpu, pretrained_model=a.model)
    volume = a.do_3d or a.stitch_threshold > 0
    kw = dict(diameter=a.diameter, flow_threshold=a.flow_threshold, cellprob_threshold=a.cellprob_threshold,
              batch_size=a.batch_size, channel_axis=-1)

    def run(v: np.ndarray, aniso: float) -> np.ndarray:  # zyxc -> zyx
        x = pad3(v)
        # dict copy: a bool normalize mutates cellpose's module-level defaults
        norm = {"normalize": True}
        if x.shape[0] == 1:
            m = model.eval(x[0], normalize=norm, **kw)[0]
        elif volume:
            m = model.eval(x, normalize=norm, z_axis=0, do_3D=a.do_3d, stitch_threshold=a.stitch_threshold,
                           anisotropy=aniso, **kw)[0]
        else:  # batch of planes: z_axis must be None without do_3D/stitch
            m = unique_planes(np.asarray(model.eval(x, normalize=norm, **kw)[0], np.uint32).reshape(v.shape[:3]))
        return np.asarray(m, np.uint32).reshape(v.shape[:3])

    return run


def write_labels(g, level: int, m: np.ndarray, name: str):
    ms, ax = multiscale(g), axes(g)
    levels = range(level, len(ms["datasets"]))
    srcs = [array(g, l) for l in levels]
    c1 = lambda shape: tuple(1 if k == "c" else s for k, s in zip(ax, shape))
    root = g.require_group("labels")
    node = root.create_group(name, overwrite=True)
    for i, (src, data) in enumerate(zip(srcs, accumulate((c1(s.shape) for s in srcs[1:]), downsample, initial=m))):
        node.create_array(
            str(i), shape=data.shape, dtype=data.dtype, chunks=c1(src.chunks),
            shards=src.shards and c1(src.shards), fill_value=0, dimension_names=ax,
        )[...] = data
    version = ome(g).get("version", "0.5")
    node.attrs["ome"] = {
        "version": version,
        "multiscales": [{
            "name": name,
            **{k: ms[k] for k in ("axes", "coordinateTransformations") if k in ms},
            "datasets": [{**ms["datasets"][l], "path": str(i)} for i, l in enumerate(levels)],
        }],
        "image-label": {"source": {"image": "../../"}},
    }
    root.attrs["ome"] = {"version": version, "labels": [*dict.fromkeys([*label_names(g), name])]}


def cmd_segment(a):
    run = segmenter(a)
    todo = [(n, g) for p in a.zarr for n, g in images(p, "r+") if a.overwrite or a.name not in label_names(g)]
    load = lambda ng: (*ng, read(ng[1], a.level, channel_index(ng[1], a.channels)))
    for name, g, x in prefetch(load, todo):
        m = np.stack([run(v, anisotropy(g, a.level)) for v in x])
        write_labels(g, a.level, restore(m, axes(g)), a.name)
        print(name, int(m.max()))


# ---------- CLI ----------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("zarr", nargs="+", help="plate or image .ome.zarr paths")
    common.add_argument("--cell", help="channel to segment (label or index); fed to cellpose as channel 0")
    common.add_argument("--nuclear", help="nuclear channel (label or index); channel 1, or channel 0 if no --cell")
    common.add_argument("--level", type=int, default=0, help="pyramid level (same for export and segment)")

    e = sub.add_parser("export", parents=[common], help="random slices -> TIFFs for GUI annotation/training")
    e.add_argument("-o", "--out", type=Path, required=True)
    e.add_argument("-n", type=int, default=20)
    e.add_argument("--crop", type=int, default=512, help="y/x size, 0 = full")
    e.add_argument("--planes", nargs="+", choices=["xy", "xz", "yz"], default=["xy", "xz", "yz"], help="z-stacks only")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--gui", action="store_true")
    e.set_defaults(fn=cmd_export)

    s = sub.add_parser("segment", parents=[common], help="every image/field -> labels/<name>")
    s.add_argument("-m", "--model", default="cpsam_v2",
                   help="cpsam_v2 | cpsam | cpdino | cpdino-vitb (dino needs dinov3 installed) | path to trained model")
    s.add_argument("--name", help="default: cells, or nuclei with --nuclear only")
    s.add_argument("--diameter", type=float)
    s.add_argument("--flow-threshold", type=float, default=0.4)
    s.add_argument("--cellprob-threshold", type=float, default=0.0)
    s.add_argument("--do-3d", action="store_true")
    s.add_argument("--stitch-threshold", type=float, default=0.0)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--cpu", action="store_true")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_segment)

    gp = sub.add_parser("gui", help="open the cellpose GUI on an export folder or file")
    gp.add_argument("path", type=Path)
    gp.set_defaults(fn=lambda a: launch(min(a.path.glob("*.tif")) if a.path.is_dir() else a.path))

    a = p.parse_args()
    if a.cmd != "gui":
        a.channels = [k for k in (a.cell, a.nuclear) if k]
        if not a.channels:
            p.error("give --cell and/or --nuclear")
        a.name = getattr(a, "name", None) or ("cells" if a.cell else "nuclei")
    a.fn(a)


if __name__ == "__main__":
    main()
    