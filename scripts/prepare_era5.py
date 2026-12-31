#!/usr/bin/env python
"""Download ERA5 from the public WeatherBench 2 bucket (or convert local files) into a local cache.

The cache is what ``scripts/run_era5_experiments.py`` reads: a float32 memory map
``fields.npy`` [T, C, H, W] (latitude south to north), ``times.npy`` and
``meta.json`` in ``<data-root>/era5_<H>x<W>_<frequency>/``.

    # 32 x 64 (5.625 deg), daily means 1979-2023, T2m / U10 / V10          (~0.4 GiB cache)
    python scripts/prepare_era5.py --resolution 32x64 --frequency daily

    # 121 x 240 (1.5 deg, with poles), daily means                          (~5.7 GiB cache)
    python scripts/prepare_era5.py --resolution 121x240 --frequency daily

    # keep the 6-hourly resolution, add pressure-level channels
    python scripts/prepare_era5.py --resolution 32x64 --frequency 6h \\
        --variables 2m_temperature 10m_u_component_of_wind 10m_v_component_of_wind temperature@850 geopotential@500

    # convert local NetCDF files (already on the target grid) instead of downloading
    python scripts/prepare_era5.py --resolution 32x64 --source "/data/era5/*.nc"

Reading ``gs://`` needs ``xarray``, ``zarr`` and ``gcsfs`` (see requirements.txt);
the bucket is public and is read anonymously.  The stores hold one time step
per chunk, so a build reads tens of thousands of small objects: expect minutes
for 32 x 64 and considerably longer for 121 x 240, depending on the connection.
An interrupted build can simply be started again.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import era5_data as E                                             # noqa: E402


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolution", default="32x64", help="latitudes x longitudes: 32x64, 121x240 (or 721x1440)")
    ap.add_argument("--frequency", default="daily", choices=list(E.FREQUENCIES), help="daily means or 6-hourly frames")
    ap.add_argument("--variables", nargs="+", default=list(E.SURFACE_VARIABLES),
                    help="channels in order; pressure-level variables as name@level, e.g. temperature@850")
    ap.add_argument("--years", type=int, nargs=2, default=[1979, 2023], metavar=("FIRST", "LAST"))
    ap.add_argument("--source", default=None,
                    help="Zarr store (gs:// or local) or NetCDF file(s) / glob; default: the WeatherBench 2 store "
                         "of the requested resolution")
    ap.add_argument("--data-root", default=os.path.join(ROOT, "data", "era5"))
    ap.add_argument("--out", default=None, help="cache directory (default <data-root>/era5_<H>x<W>_<frequency>)")
    ap.add_argument("--token", default="anon", help="gcsfs token for gs:// sources (anon = public, unauthenticated)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the registered WeatherBench 2 stores and exit")
    args = ap.parse_args(argv)
    if args.list:
        for (h, w), url in sorted(E.WB2_STORES.items()):
            print(f"{h}x{w}: {url}")
        return ""
    res = E.parse_resolution(args.resolution)
    source = args.source or E.WB2_STORES.get(res)
    if source is None:
        ap.error(f"no WeatherBench 2 store registered for {args.resolution}; pass --source (known: "
                 f"{', '.join(f'{h}x{w}' for h, w in sorted(E.WB2_STORES))})")
    out = args.out or os.path.join(args.data_root, E.cache_name(res, args.frequency))
    opts = {"token": args.token} if str(source).startswith(("gs://", "gcs://")) else None
    tic = time.time()
    E.build_cache(source, out, args.variables, tuple(args.years), args.frequency, storage_options=opts,
                  overwrite=args.overwrite, expect_shape=res)
    series = E.load_cache(out)
    size = os.path.getsize(os.path.join(out, "fields.npy")) / 2 ** 30
    print(f"[era5] {series!r}")
    print(f"[era5] {out}: {size:.2f} GiB, ready in {time.time() - tic:.0f}s")
    print(f"[era5] next: python scripts/run_era5_experiments.py --resolution {args.resolution} "
          f"--frequency {args.frequency} --device cuda --amp bf16 --num-workers 4")
    return out


if __name__ == "__main__":
    main()
