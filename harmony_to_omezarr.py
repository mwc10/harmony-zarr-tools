# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "numpy>=2.5.5",
#     "tifffile>=2026.11.16",
#     "zarr>=3.4.2",
#     "zarrs>=0.2.3",
# ]
# ///

"""Harmony/Phenix MIP export (PlateName/Timestamp folder) -> OME-Zarr 0.5."""

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from itertools import accumulate, groupby, islice
from math import isqrt
from operator import attrgetter
from pathlib import Path
from typing import Callable, Iterable, Iterator, NamedTuple

import numpy as np
import tifffile
import zarr
from zarr.codecs import BloscCodec

zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})

NGFF = "0.5"
TILE_RE = re.compile(r"R(\d+)C(\d+)F(\d+)P(\d+)T(\d+)")
# upper emission bound (nm) -> colour: Hoechst/DAPI, CFP, GFP/AF488, Cy3-AF594, Cy5/AF647, NIR
EMISSION_COLORS = ((480, "0000FF"), (500, "00FFFF"), (560, "00FF00"), (650, "FF0000"), (750, "FF00FF"), (np.inf, "FFFFFF"))
TRANSMITTED = ("bright", "transmi", "phase")  # brightfield / transmitted light / digital phase contrast -> white


class Tile(NamedTuple):
    row: int
    col: int
    field: int
    channel: str
    path: Path


class Channel(NamedTuple):
    id: int
    emission: float  # nm
    transmitted: bool


class Meta(NamedTuple):
    pixel_um: float
    fields: dict[int, tuple[float, float]]  # field -> stage (x, y) µm
    channels: dict[str, Channel]
    plate_shape: tuple[int, int]


class Measurement(NamedTuple):
    plate: str
    name: str
    start: datetime | None


class Image(NamedTuple):
    field: int | None
    data: np.ndarray
    translation: tuple[float, float]  # (y, x) µm, relative to well centre


class PreparedImage(NamedTuple):
    field: int | None
    levels: list[np.ndarray]
    attrs: dict


class PreparedWell(NamedTuple):
    key: tuple[int, int]
    fields: list[int | None]
    images: list[PreparedImage]


class Job(NamedTuple):
    meta: Meta
    channels: list[str]
    colors: list[str]
    extra: dict
    levels: int
    chunk: int
    shard_bytes: int
    clevel: int
    stitch: bool


def is_transmitted(*texts: str | None) -> bool:
    return any(k in (t or "").lower() for t in texts for k in TRANSMITTED)


def parse_channel(e: ET.Element) -> Channel:
    text = lambda tag: e.findtext(f"{{*}}{tag}")
    return Channel(
        int(e.get("ChannelID")),
        float(text("MainEmissionWavelength") or "nan"),
        is_transmitted(text("ChannelType"), text("IlluminationType"), text("ChannelName")),
    )


def parse_index(path: Path) -> Meta:
    root = ET.parse(path).getroot()
    entries = [e for e in root.iterfind("{*}Maps/{*}Map/{*}Entry") if e.find("{*}ChannelName") is not None]
    plate = root.find("{*}Plates/{*}Plate")
    um = lambda el, tag: float(el.findtext(f"{{*}}{tag}")) * 1e6
    return Meta(
        pixel_um=um(entries[0], "ImageResolutionX"),
        fields={
            int(im.findtext("{*}FieldID")): (um(im, "PositionX"), um(im, "PositionY"))
            for im in root.iterfind("{*}Images/{*}Image")
        },
        channels={e.findtext("{*}ChannelName"): parse_channel(e) for e in entries},
        plate_shape=(int(plate.findtext("{*}PlateRows")), int(plate.findtext("{*}PlateColumns"))),
    )


def parse_timestamp(name: str) -> datetime | None:
    try:
        return datetime.fromisoformat(name.replace("_", ":"))
    except ValueError:
        return None


def parse_measurement(src: Path) -> Measurement:
    src = src.resolve()
    start = parse_timestamp(src.name)
    return Measurement(src.parent.name if start else src.name, src.name, start)


def scan(src: Path) -> list[Tile]:
    return [
        Tile(int(m[1]), int(m[2]), int(m[3]), p.stem.rsplit("_", 1)[-1], p)
        for p in sorted(src.glob("*.tif*"))
        if (m := TILE_RE.search(p.stem))
    ]


def group_by(key: Callable, items: list) -> dict:
    return {k: list(g) for k, g in groupby(sorted(items, key=key), key=key)}


def row_name(r: int) -> str:
    return chr(64 + r) if r <= 26 else "A" + chr(64 + r - 26)


def well_name(row: int, col: int) -> str:
    return f"{row_name(row)}{col:02d}"


def image_name(row: int, col: int, field: int | None) -> str:
    return well_name(row, col) + ("" if field is None else f"_F{field}")


def channel_order(tiles: list[Tile], meta: Meta) -> list[str]:
    return sorted({t.channel for t in tiles}, key=lambda c: (meta.channels[c].id if c in meta.channels else np.inf, c))


def emission_color(nm: float) -> str:
    return next((c for limit, c in EMISSION_COLORS if nm < limit), "FFFFFF")


def channel_color(name: str, ch: Channel | None) -> str:
    if is_transmitted(name) or (ch and ch.transmitted):
        return "FFFFFF"
    return emission_color(ch.emission if ch else np.nan)


def channel_colors(channels: list[str], meta: Meta, overrides: dict[str, str]) -> list[str]:
    return [overrides.get(c) or channel_color(c, meta.channels.get(c)) for c in channels]


def tile_info(path: Path) -> tuple[tuple[int, int], np.dtype]:
    with tifffile.TiffFile(path) as tf:
        return tf.pages[0].shape, tf.pages[0].dtype


def corner_px(meta: Meta, field: int, shape: tuple[int, int]) -> tuple[float, float]:
    # stage Y points up, image rows point down; positions are field centres
    x, y = meta.fields[field]
    return -y / meta.pixel_um - shape[0] / 2, x / meta.pixel_um - shape[1] / 2


def read_field(tiles: list[Tile], channels: list[str], field: int) -> np.ndarray:
    arrays = {t.channel: tifffile.imread(t.path) for t in tiles if t.field == field}
    blank = np.zeros_like(next(iter(arrays.values())))
    return np.stack([arrays.get(c, blank) for c in channels])


def field_images(tiles: list[Tile], channels: list[str], meta: Meta, fields: list[int], shape: tuple[int, int], dtype: np.dtype) -> Iterator[Image]:
    return (
        Image(f, read_field(tiles, channels, f), tuple(float(v * meta.pixel_um) for v in corner_px(meta, f, shape)))
        for f in fields
    )


def stitched_image(tiles: list[Tile], channels: list[str], meta: Meta, fields: list[int], shape: tuple[int, int], dtype: np.dtype) -> Iterator[Image]:
    corners = np.array([corner_px(meta, f, shape) for f in fields])
    origin = corners.min(axis=0)
    offsets = np.round(corners - origin).astype(int)
    canvas = np.zeros((len(channels), *(offsets.max(axis=0) + shape)), dtype=dtype)
    for f, (y, x) in zip(fields, offsets):
        region = canvas[:, y : y + shape[0], x : x + shape[1]]
        np.maximum(region, read_field(tiles, channels, f), out=region)
    yield Image(None, canvas, tuple(float(v * meta.pixel_um) for v in origin))


def downsample(a: np.ndarray) -> np.ndarray:
    c, h, w = a.shape
    m = a[:, : h // 2 * 2, : w // 2 * 2].reshape(c, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    return (np.rint(m) if np.issubdtype(a.dtype, np.integer) else m).astype(a.dtype)


def pyramid(a: np.ndarray, levels: int) -> list[np.ndarray]:
    return list(accumulate(range(levels - 1), lambda x, _: downsample(x), initial=a))


def ome(**attrs) -> dict:
    return {"ome": {"version": NGFF, **attrs}}


def multiscales(name: str, levels: int, res: float, translation: tuple[float, float]) -> dict:
    return {
        "name": name,
        "axes": [
            {"name": "c", "type": "channel"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
        ],
        "datasets": [
            {
                "path": str(i),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, res * 2**i, res * 2**i]},
                    # 2x mean downsampling moves pixel centres by half the added pixel size
                    {"type": "translation", "translation": [0.0, *(t + (2**i - 1) * res / 2 for t in translation)]},
                ],
            }
            for i in range(levels)
        ],
    }


def omero(channels: list[str], colors: list[str], data: np.ndarray) -> dict:
    lim = np.iinfo(data.dtype) if np.issubdtype(data.dtype, np.integer) else np.finfo(data.dtype)
    return {
        "channels": [
            {
                "label": c,
                "color": color,
                "active": True,
                "window": {"min": float(lim.min), "max": float(lim.max), "start": float(lo), "end": float(hi)},
            }
            for c, color, (lo, hi) in zip(channels, colors, np.percentile(data, (0.1, 99.9), axis=(1, 2)).T)
        ],
        "rdefs": {"model": "color"},
    }


def shard_shape(shape: tuple[int, int, int], chunks: tuple[int, int, int], itemsize: int, target: int) -> tuple[int, int, int]:
    """Largest whole-chunk (c, y, x) block whose naive size fits `target` bytes, capped at the array extent."""
    (c, h, w), (_, cy, cx) = shape, chunks
    tile = cy * cx * itemsize
    sc = min(c, max(1, target // tile))
    budget = max(1, target // (sc * tile))
    ny, nx = -(-h // cy), -(-w // cx)
    kx = min(nx, max(1, budget // min(ny, max(1, isqrt(budget)))))
    ky = min(ny, max(1, budget // kx))
    return sc, ky * cy, kx * cx


def compressors(clevel: int) -> tuple[BloscCodec, ...] | None:
    # bitshuffle groups the mostly-empty high bits of camera uint16 data, which zstd then compresses well
    return (BloscCodec(cname="zstd", clevel=clevel, shuffle="bitshuffle"),) if clevel else None


def write_array(group: zarr.Group, name: str, a: np.ndarray, job: Job) -> None:
    chunks = (1, *(min(job.chunk, s) for s in a.shape[1:]))
    shards = shard_shape(a.shape, chunks, a.itemsize, job.shard_bytes)
    arr = group.create_array(
        name, shape=a.shape, dtype=a.dtype, chunks=chunks, shards=shards,
        compressors=compressors(job.clevel), dimension_names=("c", "y", "x"),
    )
    arr[:] = a


def plate_target(root: zarr.Group, row: int, col: int, fields: list[int | None]) -> Callable[[int | None, dict], zarr.Group]:
    paths = {f: str(i) for i, f in enumerate(fields)}
    well = root[row_name(row)].create_group(str(col), attributes=ome(well={"images": [{"path": p} for p in paths.values()]}))
    return lambda field, attrs: well.create_group(paths[field], attributes=attrs)


def image_target(out: Path, row: int, col: int, fields: list[int | None]) -> Callable[[int | None, dict], zarr.Group]:
    name = well_name(row, col)
    for stale in [out / f"{name}.ome.zarr", *out.glob(f"{name}_F*.ome.zarr")]:
        shutil.rmtree(stale, ignore_errors=True)
    return lambda field, attrs: zarr.open_group(
        out / f"{image_name(row, col, field)}.ome.zarr", mode="w", zarr_format=3, attributes=attrs
    )


def prepare_image(job: Job, key: tuple[int, int], img: Image) -> PreparedImage:
    pyr = pyramid(img.data, job.levels)
    ms = multiscales(image_name(*key, img.field), job.levels, job.meta.pixel_um, img.translation)
    return PreparedImage(img.field, pyr, {**ome(multiscales=[ms], omero=omero(job.channels, job.colors, pyr[-1])), **job.extra})


def prepare_well(job: Job, key: tuple[int, int], tiles: list[Tile]) -> PreparedWell:
    fields = sorted({t.field for t in tiles})
    build = stitched_image if job.stitch else field_images
    images = build(tiles, job.channels, job.meta, fields, *tile_info(tiles[0].path))
    return PreparedWell(key, [None] if job.stitch else fields, [prepare_image(job, key, img) for img in images])


def write_well(target: Callable, job: Job, well: PreparedWell) -> str:
    open_image = target(*well.key, well.fields)
    for img in well.images:
        group = open_image(img.field, img.attrs)
        for i, a in enumerate(img.levels):
            write_array(group, str(i), a, job)
    return well_name(*well.key)


def prefetch(fn: Callable, args: Iterable[tuple], depth: int) -> Iterator:
    """Run fn ahead of the consumer, keeping at most `depth` results in flight."""
    it = iter(args)
    with ThreadPoolExecutor(depth) as ex:
        pending = deque(ex.submit(fn, *a) for a in islice(it, depth))
        while pending:
            result = pending.popleft().result()
            pending.extend(ex.submit(fn, *a) for a in islice(it, 1))
            yield result


def plate_attrs(m: Measurement, wells: list[tuple[int, int]], shape: tuple[int, int], field_count: int) -> dict:
    nr, nc = np.max([shape, *wells], axis=0)
    start = {"starttime": int(m.start.timestamp() * 1000)} if m.start else {}
    return ome(
        plate={
            "name": m.plate,
            "rows": [{"name": row_name(r)} for r in range(1, nr + 1)],
            "columns": [{"name": str(c)} for c in range(1, nc + 1)],
            "wells": [{"path": f"{row_name(r)}/{c}", "rowIndex": r - 1, "columnIndex": c - 1} for r, c in wells],
            "field_count": field_count,
            "acquisitions": [{"id": 0, "name": m.name, **start}],
        }
    )


def make_target(mode: str, out: Path, m: Measurement, wells: list[tuple[int, int]], meta: Meta, field_count: int, extra: dict) -> Callable:
    if mode == "images":
        (out / m.plate).mkdir(parents=True, exist_ok=True)
        return partial(image_target, out / m.plate)
    attrs = {**plate_attrs(m, wells, meta.plate_shape, field_count), **extra}
    root = zarr.open_group(out / f"{m.plate}.ome.zarr", mode="w", zarr_format=3, attributes=attrs)
    for r in sorted({r for r, _ in wells}):
        root.create_group(row_name(r))
    return partial(plate_target, root)


def convert(src: Path, index: Path, out: Path, mode: str, stitch: bool, levels: int, chunk: int, shard_mb: float, clevel: int, workers: int, overrides: dict[str, str]) -> None:
    meta, m, tiles = parse_index(index), parse_measurement(src), scan(src)
    if not tiles:
        raise SystemExit(f"no Harmony TIFFs found in {src}")
    wells = group_by(attrgetter("row", "col"), tiles)
    channels = channel_order(tiles, meta)
    extra = {"harmony": {"plate": m.plate, "measurement": m.name, "start": m.start.isoformat() if m.start else None}}
    field_count = 1 if stitch else max(len({t.field for t in ts}) for ts in wells.values())
    job = Job(meta, channels, channel_colors(channels, meta, overrides), extra, levels, chunk, int(shard_mb * 2**20), clevel, stitch)
    target = make_target(mode, out, m, list(wells), meta, field_count, extra)
    # workers only read/stitch/downsample; all writes happen here so zarrs owns its thread pool
    for well in prefetch(partial(prepare_well, job), wells.items(), max(1, workers)):
        print(m.plate, write_well(target, job, well))


def parse_color(s: str) -> tuple[str, str]:
    name, hex_ = s.rsplit("=", 1)
    return name, hex_.lstrip("#").upper()


PATH_ARGS = {
    "input": "measurement folder, e.g. 'PlateName/2026-11-06T12_44_05.1397176-05_00'",
    "index": "Harmony index.xml (scale and field positions)",
    "out": "output directory",
}


def resolve_paths(p: argparse.ArgumentParser, a: argparse.Namespace) -> dict[str, Path]:
    positional = iter(a.paths)
    paths = {k: getattr(a, k) or next(positional, None) for k in PATH_ARGS}
    if extra := list(positional):
        p.error(f"unexpected positional arguments: {' '.join(map(str, extra))}")
    if missing := [k for k, v in paths.items() if v is None]:
        p.error(f"missing: {', '.join(missing)}")
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="*", type=Path, metavar="INPUT INDEX OUT", help="positional alternative to the named paths below")
    p.add_argument("-i", "--input", type=Path, help=PATH_ARGS["input"])
    p.add_argument("-x", "--index", type=Path, help=PATH_ARGS["index"])
    p.add_argument("-o", "--out", type=Path, help=PATH_ARGS["out"])
    p.add_argument("--mode", choices=("plate", "images"), default="plate")
    p.add_argument("--stitch", action="store_true", help="translate and max-project fields into one image per well")
    p.add_argument("--color", type=parse_color, action="append", default=[], metavar="CHANNEL=RRGGBB")
    p.add_argument("--levels", type=int, default=5)
    p.add_argument("--chunk", type=int, default=512, help="chunk edge (px), same at every level")
    p.add_argument("--shard-mb", type=float, default=64, help="target uncompressed shard size (MiB)")
    p.add_argument("--clevel", type=int, choices=range(10), default=3, metavar="0-9", help="Blosc zstd level with bitshuffle; 0 = no compression")
    p.add_argument("--workers", type=int, default=2, help="wells prepared ahead of the writer")
    p.add_argument("--threads", type=int, default=None, help="zarrs threads (default: all logical CPUs)")
    a = p.parse_args()
    paths = resolve_paths(p, a)
    zarr.config.set({"threading.max_workers": a.threads})
    convert(paths["input"], paths["index"], paths["out"], a.mode, a.stitch, a.levels, a.chunk, a.shard_mb, a.clevel, a.workers, dict(a.color))


if __name__ == "__main__":
    main()
