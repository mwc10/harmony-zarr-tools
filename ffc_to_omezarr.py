#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "tifffile", "imagecodecs", "zarr>=3.1", "zarrs", "pywavelets"]
# ///
"""BIOP Export_Flatfielded_Images output (flex/index.xml) -> 5D OME-Zarr 0.5 (HCS plate or per-image)."""

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache, partial, reduce
from itertools import accumulate, groupby, islice, product, takewhile
from math import isqrt, prod
from operator import attrgetter, itemgetter
from pathlib import Path
from statistics import median
from typing import Callable, Iterable, Iterator, NamedTuple

import numpy as np
import pywt
import tifffile
import zarr
from zarr.codecs import BloscCodec

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})

NGFF = "0.5"
AXES = ("t", "c", "z", "y", "x")
WAVELET = "db2"
# upper emission bound (nm) per class: Hoechst/DAPI, CFP, GFP/AF488, Cy3-AF594, Cy5/AF647, NIR
EMISSION_BOUNDS = (480, 500, 560, 650, 750, np.inf)
PALETTES = {
    "harmony": ("0066FF", "00C0FF", "3EFF00", "FFC100", "D64545", "D645D6"),
    "standard": ("0000FF", "00FFFF", "00FF00", "FF0000", "FF00FF", "FFFFFF"),
}
TRANSMITTED = ("bright", "transmi", "phase")

Sel = tuple[slice, ...]


class Channel(NamedTuple):
    id: int
    name: str
    transmitted: bool
    emission: float
    res: tuple[float, float] | None  # (y, x) µm / px
    orient: "Orientation | None"


class Orientation(NamedTuple):
    axes: tuple[int, int]  # pixel direction of stage +Y, +X (row sign, column sign)
    scale: tuple[float, float, float]  # calibrated / nominal size along z, y, x


class Plane(NamedTuple):
    row: int
    col: int
    field: int
    plane: int
    time: int
    channel: int
    x: float
    y: float
    z: float
    path: Path


class Meta(NamedTuple):
    plate: str
    measurement: str
    start: str
    plate_shape: tuple[int, int]
    channels: tuple[Channel, ...]
    planes: tuple[Plane, ...]


class Source(NamedTuple):
    paths: dict[tuple[int, ...], Path]  # (row, col, field, t, c, z) -> tiff
    channels: tuple[Channel, ...]
    nt: int
    nz: int
    project: bool
    tile: tuple[int, int]
    dtype: np.dtype
    res: tuple[float, float]
    axes: tuple[int, int]
    dz: float
    scale: tuple[float, float, float]
    z0: float


class Region(NamedTuple):
    well: tuple[int, int]
    name: str
    offsets: tuple[tuple[int, int, int], ...]  # (field, y px, x px) on the canvas
    shape: tuple[int, int]
    origin: tuple[float, float]  # µm from well centre


class Level(NamedTuple):
    shape: tuple[int, ...]
    scale: tuple[float, float, float]
    offset: tuple[float, float, float]
    factor: tuple[int, int, int]


class Store(NamedTuple):
    array: zarr.Array
    shards: tuple[int, ...]
    level: Level


class Task(NamedTuple):
    dst: zarr.Array
    sel: Sel
    make: Callable[[], np.ndarray]


def group_by(key: Callable, items: Iterable) -> dict:
    return {k: list(g) for k, g in groupby(sorted(items, key=key), key=key)}


def row_name(r: int) -> str:
    return chr(64 + r) if r <= 26 else "A" + chr(64 + r - 26)


def well_name(row: int, col: int) -> str:
    return f"{row_name(row)}{col:02d}"


def is_transmitted(*texts: str | None) -> bool:
    return any(k in (t or "").lower() for t in texts for k in TRANSMITTED)


def orientation(matrix: str | None) -> Orientation | None:
    """Harmony OrientationMatrix maps nominal image/stage coordinates to sample space: its diagonal signs give the
    axis directions, its magnitudes the magnification calibration (x, y) and the immersion focal shift (z)."""
    try:
        d = np.diag(np.asarray(json.loads(matrix), float)[:, :3])
    except (TypeError, ValueError, IndexError):
        return None
    axes = int(np.sign(d[1])), int(np.sign(d[0]))
    return Orientation(axes, tuple(float(abs(v)) for v in (d[2] if len(d) > 2 else 1.0, d[1], d[0]))) if 0 not in axes else None


def parse_index(index: Path) -> Meta:
    root = ET.parse(index).getroot()
    txt = lambda el, tag, default=None: el.findtext(f"{{*}}{tag}", default)
    um = lambda el, tag: float(txt(el, tag)) * 1e6
    res = lambda e: (um(e, "ImageResolutionY" if txt(e, "ImageResolutionY") else "ImageResolutionX"), um(e, "ImageResolutionX")) if txt(e, "ImageResolutionX") else None
    described = {
        int(e.get("ChannelID") or txt(e, "ChannelID")): e
        for e in (*root.iterfind("{*}Images/{*}Image"), *root.iterfind("{*}Maps/{*}Map/{*}Entry"))
        if e.find("{*}ChannelName") is not None
    }
    plate = root.find("{*}Plates/{*}Plate")
    planes = tuple(
        Plane(
            *(int(txt(im, t)) for t in ("Row", "Col", "FieldID", "PlaneID", "TimepointID", "ChannelID")),
            um(im, "PositionX"),
            um(im, "PositionY"),
            um(im, "PositionZ"),
            p,
        )
        for im in root.iterfind("{*}Images/{*}Image")
        if (p := index.parent / txt(im, "URL", "").replace("\\", "/")).is_file()
    )
    if not planes:
        raise SystemExit(f"no images referenced by {index} were found")
    return Meta(
        plate=txt(plate, "Name") or txt(plate, "PlateID"),
        measurement=txt(plate, "MeasurementID", ""),
        start=txt(plate, "MeasurementStartTime", ""),
        plate_shape=(int(txt(plate, "PlateRows")), int(txt(plate, "PlateColumns"))),
        channels=tuple(
            Channel(
                cid,
                txt(e, "ChannelName"),
                is_transmitted(txt(e, "ChannelType"), txt(e, "IlluminationType"), txt(e, "ChannelName")),
                float(txt(e, "MainEmissionWavelength") or "nan"),
                res(e),
                orientation(txt(e, "OrientationMatrix")),
            )
            for cid, e in sorted(described.items())
        ),
        planes=planes,
    )


def make_source(meta: Meta, project: bool, flip: tuple[bool, bool]) -> Source:
    times = sorted({p.time for p in meta.planes})
    cids = sorted({p.channel for p in meta.planes})
    by_plane = group_by(attrgetter("plane"), meta.planes)
    depth = {pid: median(p.z for p in ps) for pid, ps in by_plane.items()}
    plane_ids = sorted(depth, key=depth.get)
    zs = [depth[i] for i in plane_ids]
    spread = max(np.ptp([p.z for p in ps]) for ps in by_plane.values())
    if len(zs) > 1 and spread > 0.25 * np.median(np.diff(zs)):
        print(f"warning: PositionZ of one PlaneID differs by up to {spread:.2f} um between fields; planes are stacked by PlaneID", file=sys.stderr)
    pos = lambda seq: {v: i for i, v in enumerate(seq)}
    ti, ci, zi = pos(times), pos(cids), pos(plane_ids)
    described = {c.id: c for c in meta.channels}
    channels = tuple(described.get(c, Channel(c, f"Channel {c}", False, np.nan, None, None)) for c in cids)
    geometry = {(c.res, c.orient) for c in channels if c.res}
    if len(geometry) != 1:
        raise SystemExit(f"exported channels need one pixel size and orientation, found: {sorted(geometry, key=str) or 'none'}")
    ((nominal, orient),) = geometry
    orient = orient or Orientation((-1, 1), (1.0, 1.0, 1.0))
    axes = tuple(a * (-1 if f else 1) for a, f in zip(orient.axes, flip))
    res = (nominal[0] * orient.scale[1], nominal[1] * orient.scale[2])
    zs = [z * orient.scale[0] for z in zs]
    with tifffile.TiffFile(meta.planes[0].path) as tf:
        tile, dtype = tuple(tf.pages[0].shape[-2:]), tf.pages[0].dtype
    return Source(
        paths={(p.row, p.col, p.field, ti[p.time], ci[p.channel], zi[p.plane]): p.path for p in meta.planes},
        channels=channels,
        nt=len(times),
        nz=len(zs),
        project=project,
        tile=tile,
        dtype=dtype,
        res=res,
        axes=axes,
        dz=float(np.median(np.diff(zs))) if len(zs) > 1 else res[1],
        scale=orient.scale,
        z0=zs[0],
    )


def touching(corners: np.ndarray, tile: tuple[int, int], gap: float) -> np.ndarray:
    return np.all(np.abs(corners[:, None] - corners[None]) <= np.add(tile, gap), axis=-1)


def closure(reach: np.ndarray) -> np.ndarray:
    nxt = reach @ reach
    return reach if np.array_equal(nxt, reach) else closure(nxt)


def field_groups(fields: tuple[int, ...], corners: np.ndarray, tile: tuple[int, int], how: str, gap: float) -> list[tuple[int, ...]]:
    match how:
        case "none":
            return [(f,) for f in fields]
        case "all":
            return [fields]
    return sorted({tuple(f for f, keep in zip(fields, row) if keep) for row in closure(touching(corners, tile, gap))})


def make_regions(meta: Meta, src: Source, how: str, gap: float) -> list[Region]:
    (h, w), (ry, rx), (sy, sx) = src.tile, src.res, src.axes
    centres = {(p.row, p.col, p.field): (p.y, p.x) for p in meta.planes}
    corner = lambda k: (sy * centres[k][0] / ry - h / 2, sx * centres[k][1] / rx - w / 2)

    def region(well: tuple[int, int], fields: tuple[int, ...]) -> Region:
        c = np.array([corner((*well, f)) for f in fields])
        o = c.min(axis=0)
        off = np.rint(c - o).astype(int)
        return Region(
            well,
            well_name(*well) + ("" if how == "all" else f"_F{fields[0]:02d}"),
            tuple((f, int(y), int(x)) for f, (y, x) in zip(fields, off)),
            tuple(int(n) for n in off.max(axis=0) + (h, w)),
            (float(o[0] * ry), float(o[1] * rx)),
        )

    def well_regions(well: tuple[int, int], keys: list[tuple[int, int, int]]) -> list[Region]:
        corners = np.array([corner(k) for k in keys])
        return [region(well, g) for g in field_groups(tuple(k[2] for k in keys), corners, src.tile, how, gap)]

    return [r for well, keys in group_by(itemgetter(0, 1), centres).items() for r in well_regions(well, keys)]


def cast(a: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(a), info.min, info.max).astype(dtype)
    return a.astype(dtype)


def wavelet_edf(stack: np.ndarray) -> np.ndarray:
    """Fuse layers: per-pixel sharpest detail coefficients, mean approximation."""
    h, w = stack.shape[1:]
    if pywt.dwt_max_level(min(h, w), WAVELET) < 1:
        return cast(stack.mean(axis=0), stack.dtype)
    approx, *details = pywt.wavedec2(stack.astype(np.float32), WAVELET, axes=(1, 2))

    def sharpest(bands: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        idx = sum(np.abs(b) for b in bands).argmax(axis=0)[None]
        return tuple(np.take_along_axis(b, idx, axis=0)[0] for b in bands)

    return cast(pywt.waverec2([approx.mean(axis=0), *map(sharpest, details)], WAVELET)[:h, :w], stack.dtype)


def combine(stack: np.ndarray, transmitted: bool) -> np.ndarray:
    """Merge rule for both z projection and overlapping fields: max for fluorescence, wavelet fusion otherwise."""
    return wavelet_edf(stack) if transmitted else stack.max(axis=0)


read_plane = lru_cache(maxsize=64)(tifffile.imread)


@lru_cache(maxsize=16)
def project(paths: tuple[Path, ...], transmitted: bool) -> np.ndarray:
    return combine(np.stack([tifffile.imread(p) for p in paths]), transmitted)


Layer = Path | tuple[tuple[Path, ...], bool]  # one plane, or the planes of a z projection


def layer(src: Source, well: tuple[int, int], field: int, t: int, c: int, z: int) -> Layer | None:
    key = lambda zz: src.paths.get((*well, field, t, c, zz))
    if not src.project:
        return key(z)
    paths = tuple(p for zz in range(src.nz) if (p := key(zz)))
    return (paths, src.channels[c].transmitted) if paths else None


def load(lay: Layer) -> np.ndarray:
    return read_plane(lay) if isinstance(lay, Path) else project(*lay)


Box = tuple[int, int, int, int]  # y0, y1, x0, x1 on the canvas


def intersect(boxes: Iterable[Box]) -> Box:
    y0, y1, x0, x1 = zip(*boxes)
    return max(y0), min(y1), max(x0), min(x1)


@lru_cache(maxsize=64)
def overlap_sets(boxes: tuple[Box, ...]) -> tuple[tuple[int, ...], ...]:
    """Sets of fields that exactly cover some pixel (two or more), smallest first."""
    ys, xs = sorted({v for b in boxes for v in b[:2]}), sorted({v for b in boxes for v in b[2:]})
    cover = {
        tuple(i for i, (y0, y1, x0, x1) in enumerate(boxes) if y0 <= y < y1 and x0 <= x < x1)
        for y in ys[:-1]
        for x in xs[:-1]
    }
    return tuple(sorted((c for c in cover if len(c) > 1), key=len))


@lru_cache(maxsize=256)
def fused(layers: tuple[tuple[Layer, int, int], ...], rect: Box) -> np.ndarray:
    y0, y1, x0, x1 = rect
    return wavelet_edf(np.stack([load(lay)[y0 - oy : y1 - oy, x0 - ox : x1 - ox] for lay, oy, ox in layers]))


def window(box: Box, ys: slice, xs: slice) -> tuple[Sel, Sel] | None:
    """Part of `box` inside the block: (block slices, box-relative slices)."""
    y0, y1, x0, x1 = max(box[0], ys.start), min(box[1], ys.stop), max(box[2], xs.start), min(box[3], xs.stop)
    if y0 >= y1 or x0 >= x1:
        return None
    return (slice(y0 - ys.start, y1 - ys.start), slice(x0 - xs.start, x1 - xs.start)), (
        slice(y0 - box[0], y1 - box[0]),
        slice(x0 - box[2], x1 - box[2]),
    )


def tile_block(src: Source, reg: Region, sel: Sel) -> np.ndarray:
    ts, cs, zs, ys, xs = sel
    h, w = src.tile
    out = np.zeros(tuple(s.stop - s.start for s in sel), src.dtype)
    boxes = tuple((oy, oy + h, ox, ox + w) for _, oy, ox in reg.offsets)
    for t, c, z in product(range(ts.start, ts.stop), range(cs.start, cs.stop), range(zs.start, zs.stop)):
        plane = out[t - ts.start, c - cs.start, z - zs.start]
        transmitted = src.channels[c].transmitted
        layers = [layer(src, reg.well, f, t, c, z) for f, _, _ in reg.offsets]
        for lay, box in zip(layers, boxes):
            if lay is not None and (win := window(box, ys, xs)):
                dst, part = win
                plane[dst] = load(lay)[part] if transmitted else np.maximum(plane[dst], load(lay)[part])
        # transmitted overlaps: fuse over each whole overlap so the result does not depend on shard edges;
        # smallest sets first, so every pixel ends with the fusion of exactly the fields covering it
        for fields in overlap_sets(boxes) if transmitted else ():
            present = tuple((layers[i], boxes[i][0], boxes[i][2]) for i in fields if layers[i] is not None)
            rect = intersect(boxes[i] for i in fields)
            if len(present) > 1 and (win := window(rect, ys, xs)):
                dst, part = win
                plane[dst] = fused(present, rect)[part]
    return out


def downsample_block(src: zarr.Array, factor: tuple[int, int, int], sel: Sel) -> np.ndarray:
    f = (1, 1, *factor)
    a = src[tuple(slice(s.start * k, s.stop * k) for s, k in zip(sel, f))]
    split = [n for s, k in zip(sel, f) for n in (s.stop - s.start, k)]
    return cast(a.reshape(split).mean(axis=tuple(range(1, 2 * len(f), 2)), dtype=np.float32), a.dtype)


def next_level(lv: Level, _, z_downsample: bool) -> Level:
    """Halve y/x; halve z too (if allowed) while it is finer than the next level's y/x pixel."""
    f = (2 if z_downsample and lv.shape[2] > 1 and lv.scale[0] < 2 * lv.scale[1] else 1, 2, 2)
    return Level(
        (*lv.shape[:2], *(n // k for n, k in zip(lv.shape[2:], f))),
        tuple(s * k for s, k in zip(lv.scale, f)),
        tuple(o + (k - 1) * s / 2 for o, s, k in zip(lv.offset, lv.scale, f)),
        f,
    )


def pyramid(src: Source, reg: Region, levels: int, z_downsample: bool) -> list[Level]:
    base = Level(
        (src.nt, len(src.channels), 1 if src.project else src.nz, *reg.shape),
        (src.dz, *src.res),
        (src.z0, *reg.origin),
        (1, 1, 1),
    )
    return list(takewhile(lambda lv: min(lv.shape[2:]) > 0, accumulate(range(levels - 1), partial(next_level, z_downsample=z_downsample), initial=base)))


def shard_shape(shape: tuple[int, ...], chunks: tuple[int, ...], itemsize: int, target: int) -> tuple[int, ...]:
    """Whole-chunk shard under `target` bytes, filled y/x first, then z, then t, then c."""
    nt, nc, nz, ny, nx = (-(-n // c) for n, c in zip(shape, chunks))
    budget = max(1, target // (prod(chunks) * itemsize))
    even = lambda n, k: -(-n // -(-n // max(1, k)))  # equal parts of at most k
    kx = even(nx, budget // even(ny, isqrt(budget)))
    ky = even(ny, budget // kx)
    kz = even(nz, budget // (ky * kx))
    kt = even(nt, budget // (ky * kx * kz))
    kc = even(nc, budget // (ky * kx * kz * kt))
    return tuple(k * c for k, c in zip((kt, kc, kz, ky, kx), chunks))


def blocks(shape: tuple[int, ...], shards: tuple[int, ...]) -> Iterator[Sel]:
    return (
        tuple(slice(o, min(o + s, n)) for o, s, n in zip(origin, shards, shape))
        for origin in product(*(range(0, n, s) for n, s in zip(shape, shards)))
    )


def ome(**attrs) -> dict:
    return {"ome": {"version": NGFF, **attrs}}


def harmony(meta: Meta, **extra) -> dict:
    return {"harmony": {"plate": meta.plate, "measurement": meta.measurement, "start": meta.start, **extra}}


def multiscales(name: str, levels: list[Level]) -> dict:
    space = lambda n: {"name": n, "type": "space", "unit": "micrometer"}
    return {
        "name": name,
        "axes": [{"name": "t", "type": "time"}, {"name": "c", "type": "channel"}, *map(space, "zyx")],
        "datasets": [
            {
                "path": str(i),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, 1.0, *lv.scale]},
                    {"type": "translation", "translation": [0.0, 0.0, *lv.offset]},
                ],
            }
            for i, lv in enumerate(levels)
        ],
    }


def color(c: Channel, palette: tuple[str, ...], overrides: dict[str, str]) -> str:
    if c.name in overrides:
        return overrides[c.name]
    if c.transmitted:
        return "FFFFFF"
    return next((col for nm, col in zip(EMISSION_BOUNDS, palette) if c.emission < nm), "FFFFFF")


def omero(channels: tuple[Channel, ...], colors: tuple[str, ...], dtype: np.dtype, windows: np.ndarray | None) -> dict:
    lim = np.iinfo(dtype) if np.issubdtype(dtype, np.integer) else np.finfo(dtype)
    win = windows if windows is not None else [(lim.min, lim.max)] * len(channels)
    return {
        "channels": [
            {
                "label": c.name,
                "color": col,
                "active": True,
                "window": {"min": float(lim.min), "max": float(lim.max), "start": float(lo), "end": float(hi)},
            }
            for c, col, (lo, hi) in zip(channels, colors, win)
        ],
        "rdefs": {"model": "color"},
    }


def windows(a: zarr.Array) -> np.ndarray:
    return np.percentile(a[:], (0.1, 99.9), axis=(0, 2, 3, 4)).T


def plate_attrs(meta: Meta, by_well: dict[tuple[int, int], list[Region]]) -> dict:
    nr, nc = np.max([meta.plate_shape, *by_well], axis=0)
    start = {"starttime": int(datetime.fromisoformat(meta.start).timestamp() * 1000)} if meta.start else {}
    return ome(
        plate={
            "name": meta.plate,
            "rows": [{"name": row_name(r)} for r in range(1, nr + 1)],
            "columns": [{"name": str(c)} for c in range(1, nc + 1)],
            "wells": [{"path": f"{row_name(r)}/{c}", "rowIndex": r - 1, "columnIndex": c - 1} for r, c in by_well],
            "field_count": max(map(len, by_well.values())),
            "acquisitions": [{"id": 0, "name": meta.plate, **start}],
        }
    ) | harmony(meta)


def plate_groups(out: Path, meta: Meta, regs: list[Region], attrs: Callable) -> dict[Region, zarr.Group]:
    by_well = group_by(attrgetter("well"), regs)
    root = zarr.open_group(out / f"{meta.plate}.ome.zarr", mode="w", zarr_format=3, attributes=plate_attrs(meta, by_well))
    rows = {r: root.create_group(row_name(r)) for r in sorted({r for r, _ in by_well})}
    wells = {
        (r, c): rows[r].create_group(str(c), attributes=ome(well={"images": [{"path": str(i), "acquisition": 0} for i in range(len(rs))]}))
        for (r, c), rs in by_well.items()
    }
    return {reg: wells[well].create_group(str(i), attributes=attrs(reg)) for well, rs in by_well.items() for i, reg in enumerate(rs)}


def image_groups(out: Path, meta: Meta, regs: list[Region], attrs: Callable) -> dict[Region, zarr.Group]:
    return {reg: zarr.open_group(out / meta.plate / f"{reg.name}.ome.zarr", mode="w", zarr_format=3, attributes=attrs(reg)) for reg in regs}


def compressors(clevel: int) -> tuple[BloscCodec, ...] | None:
    # bitshuffle groups the mostly-empty high bits of camera uint16 data, which zstd then compresses well
    return (BloscCodec(cname="zstd", clevel=clevel, shuffle="bitshuffle"),) if clevel else None


def create_level(
    group: zarr.Group, i: int, lv: Level, dtype: np.dtype, chunk: tuple[int, int, int], shard_bytes: int, clevel: int
) -> Store:
    chunks = (1, 1, *(min(c, n) for c, n in zip(chunk, lv.shape[2:])))
    shards = shard_shape(lv.shape, chunks, dtype.itemsize, shard_bytes)
    arr = group.create_array(
        str(i), shape=lv.shape, dtype=dtype, chunks=chunks, shards=shards,
        compressors=compressors(clevel), dimension_names=AXES,
    )
    return Store(arr, shards, lv)


def level_tasks(src: Source, stores: dict[Region, list[Store]], k: int) -> list[Task]:
    make = lambda reg, sel: (
        partial(tile_block, src, reg, sel) if k == 0 else partial(downsample_block, stores[reg][k - 1].array, stores[reg][k].level.factor, sel)
    )
    return [
        Task(st[k].array, sel, make(reg, sel))
        for reg, st in stores.items()
        if k < len(st)
        for sel in blocks(st[k].array.shape, st[k].shards)
    ]


def run(task: Task) -> tuple[zarr.Array, Sel, np.ndarray]:
    return task.dst, task.sel, task.make()


def prefetch(fn: Callable, items: Iterable, workers: int) -> Iterator:
    it = iter(items)
    with ThreadPoolExecutor(workers) as ex:
        pending = deque(ex.submit(fn, x) for x in islice(it, 2 * workers))
        while pending:
            result = pending.popleft().result()
            pending.extend(ex.submit(fn, x) for x in islice(it, 1))
            yield result


def convert(
    index: Path, out: Path, mode: str, how: str, gap: float, flip: tuple[bool, bool], project: bool, levels: int, z_downsample: bool,
    chunk: tuple[int, int, int], shard_mb: float, clevel: int, workers: int, palette: str, overrides: dict[str, str],
    skip: set[tuple[int, int]],
) -> None:
    meta = drop_wells(parse_index(index), skip)
    src = make_source(meta, project, flip)
    print(f"stage +X -> {'right' if src.axes[1] > 0 else 'left'}, +Y -> {'up' if src.axes[0] < 0 else 'down'}; "
          f"pixel {src.res[0]:.5f} x {src.res[1]:.5f} um, z step {src.dz:.3f} um (calibration z,y,x {src.scale}); "
          f"tile {src.tile[0]} x {src.tile[1]}")
    regs = make_regions(meta, src, how, gap)
    pyrs = {r: pyramid(src, r, levels, z_downsample) for r in regs}
    colors = tuple(color(c, PALETTES[palette], overrides) for c in src.channels)
    attrs = lambda r, win=None: ome(
        multiscales=[multiscales(r.name, pyrs[r])], omero=omero(src.channels, colors, src.dtype, win)
    ) | harmony(meta, well=well_name(*r.well), fields=[f for f, *_ in r.offsets])
    groups = (plate_groups if mode == "plate" else image_groups)(out, meta, regs, attrs)
    stores = {r: [create_level(groups[r], i, lv, src.dtype, chunk, int(shard_mb * 2**20), clevel) for i, lv in enumerate(pyrs[r])] for r in regs}
    # each task owns whole shards; levels run in order so level k only reads a finished level k-1
    for k in range(max(map(len, pyrs.values()))):
        tasks = level_tasks(src, stores, k)
        for i, (dst, sel, block) in enumerate(prefetch(run, tasks, workers), 1):
            dst[sel] = block
            print(f"\r{meta.plate} level {k}: {i}/{len(tasks)} shards", end="", flush=True)
        print()
    for r in regs:
        groups[r].update_attributes(attrs(r, windows(stores[r][-1].array)))
    print(f"{meta.plate}: {len(regs)} images")


def drop_wells(meta: Meta, skip: set[tuple[int, int]]) -> Meta:
    unknown = skip - {(p.row, p.col) for p in meta.planes}
    if unknown:
        print("--skip wells not in index.xml:", ", ".join(well_name(*w) for w in sorted(unknown)), file=sys.stderr)
    kept = tuple(p for p in meta.planes if (p.row, p.col) not in skip)
    if not kept:
        raise SystemExit("every well was skipped")
    return meta._replace(planes=kept)


def parse_wells(s: str) -> set[tuple[int, int]]:
    def well(w: str) -> tuple[int, int]:
        if not (m := re.fullmatch(r"([A-Za-z]+)0*(\d+)", w.strip())):
            raise argparse.ArgumentTypeError(f"not a well name: {w!r} (use e.g. A03 or B7)")
        return reduce(lambda n, ch: n * 26 + ord(ch) - 64, m[1].upper(), 0), int(m[2])

    return {well(w) for w in s.split(",") if w.strip()}


def parse_chunk(s: str) -> tuple[int, int, int]:
    v = tuple(map(int, s.split(",")))
    if len(v) not in (1, 3):
        raise argparse.ArgumentTypeError("use N or Z,Y,X")
    return v * 3 if len(v) == 1 else v


def parse_color(s: str) -> tuple[str, str]:
    name, _, hexcol = s.rpartition("=")
    return name, hexcol.lstrip("#").upper()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index_pos", nargs="?", type=Path, metavar="index", help="index.xml written by the flatfield export (inside 'flex/')")
    p.add_argument("out_pos", nargs="?", type=Path, metavar="out", help="output directory")
    p.add_argument("--index", type=Path, help="same as positional index")
    p.add_argument("--out", type=Path, help="same as positional out")
    p.add_argument("--mode", choices=("plate", "images"), default="plate")
    p.add_argument("--stitch", action="store_true", help="one image per well from all fields")
    p.add_argument("--contiguous", action="store_true", help="stitch touching/overlapping fields only (implies --stitch)")
    p.add_argument("--gap", type=float, default=2, help="max gap (px) between fields still counted as touching")
    p.add_argument("--flip-x", action="store_true", help="mirror the field layout left/right (vs OrientationMatrix)")
    p.add_argument("--flip-y", action="store_true", help="mirror the field layout up/down (vs OrientationMatrix)")
    p.add_argument("--project", action="store_true", help="z max projection (fluorescence), wavelet EDF (brightfield/transmitted/phase)")
    p.add_argument("--levels", type=int, default=5)
    p.add_argument("--z-downsample", choices=("auto", "never"), default="auto",
                   help="auto: halve z with y/x while z is finer than y/x; never: y/x-only pyramid (vizarr, OMERO, Bio-Formats)")
    p.add_argument("--chunk", type=parse_chunk, metavar="N|Z,Y,X", help="chunk voxels (default 16,128,128, or 1,512,512 with --project)")
    p.add_argument("--shard-mb", type=float, default=64, help="target uncompressed shard size (MiB)")
    p.add_argument("--clevel", type=int, choices=range(10), default=5, metavar="0-9", help="Blosc zstd level with bitshuffle; 0 = no compression")
    p.add_argument("--workers", type=int, default=4, help="threads preparing shards ahead of the writer")
    p.add_argument("--threads", type=int, default=None, help="zarrs threads (default: all logical CPUs)")
    p.add_argument("--skip", type=parse_wells, action="append", default=[], metavar="A03,B07", help="wells to leave out (repeatable)")
    p.add_argument("--palette", choices=tuple(PALETTES), default="harmony", help="default channel colours by emission")
    p.add_argument("--color", type=parse_color, action="append", default=[], metavar="CHANNEL=RRGGBB")
    a = p.parse_args()
    pos = iter(x for x in (a.index_pos, a.out_pos) if x is not None)
    index, out, extra = a.index or next(pos, None), a.out or next(pos, None), list(pos)
    if index is None or out is None or extra:
        p.error("give index and out once each, positionally or as --index/--out")
    zarr.config.set({"threading.max_workers": a.threads})
    convert(
        index, out, a.mode,
        "contiguous" if a.contiguous else "all" if a.stitch else "none",
        a.gap, (a.flip_y, a.flip_x), a.project, a.levels, a.z_downsample == "auto",
        a.chunk or ((1, 512, 512) if a.project else (16, 128, 128)),
        a.shard_mb, a.clevel, a.workers, a.palette, dict(a.color), set().union(*a.skip),
    )


if __name__ == "__main__":
    main()
