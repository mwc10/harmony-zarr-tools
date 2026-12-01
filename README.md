# Harmony MIP Export to OME Zarr
 
A collection of semi-useful, hopefully working python scripts for interacting with Harmony 5.3 image Measurements. 

All tools are `uv` scripts, so they are run as 
```bash
uv run --script {tool-script.py}
```

There are three (or four?) tools?

- `harmony_to_omezarr.py`
  - Combine and sitch the max intensity projection (MIP) TIF files from an 'Export MIP' Harmony analysis into OME-Zarr
- `ffc_to_mezarr.py`
  - Combine and stitch flat-field corrected output for BIOP tool (LINK) into OME-Zarr
- `cellpose_omezarr.py`
  - Segment cells with cellpose on an OME-Zarr and save labels into that OME-Zarr
- TODO: final project that works on just the harmony raw files into OME-Zarr


## Tools
### Harmony MIP Export to OME Zarr
Transform exported max intensity projection (MIP) images from Harmony 5.3 analysis block into OME Zarr images or HCS plates.
The analysis block our lab received exports the MIP image from a select Measurement into this format:

```
{Plate Name}/{Measurement Timestamp}/R{X}C{X}F{X}P0T{X}_{Channel Name}.tif
```
s
This tool requires this type of directory set up. The tool also requires the `index.xml` harmony metadata file. This metadata is used to color the channels, and set the scale/translation of the image fields. (Optionally, the tool can stitch together all of the fields into one image per well).

#### Usage
```
usage: harmony_to_omezarr.py [-h] [-i INPUT] [-x INDEX] [-o OUT]
                             [--mode {plate,images}] [--stitch]
                             [--color CHANNEL=RRGGBB] [--levels LEVELS]
                             [--chunk CHUNK] [--shard-mb SHARD_MB]
                             [--clevel 0-9] [--workers WORKERS]
                             [--threads THREADS]
                             [INPUT INDEX OUT ...]

Harmony/Phenix MIP export (PlateName/Timestamp folder) -> OME-Zarr 0.5.

positional arguments:
  INPUT INDEX OUT       positional alternative to the named paths below

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     measurement folder, e.g.
                        'PlateName/2026-11-06T12_44_05.1397176-05_00'
  -x, --index INDEX     Harmony index.xml (scale and field positions)
  -o, --out OUT         output directory
  --mode {plate,images}
  --stitch              translate and max-project fields into one image per
                        well
  --color CHANNEL=RRGGBB
  --levels LEVELS
  --chunk CHUNK         chunk edge (px), same at every level
  --shard-mb SHARD_MB   target uncompressed shard size (MiB)
  --clevel 0-9          Blosc zstd level with bitshuffle; 0 = no compression
  --workers WORKERS     wells prepared ahead of the writer
  --threads THREADS     zarrs threads (default: all logical CPUs)

```
