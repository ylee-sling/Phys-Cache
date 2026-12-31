"""ERA5 / WeatherBench 2 data pipeline for global atmospheric forecasting (paper Section 3.2).

State:  X_t = [T_t, U_t, V_t] = 2-m temperature, 10-m eastward wind, 10-m northward
wind (C = 3), optionally followed by pressure-level variables such as
``temperature@850``.  Unlike the simulated benchmark, the wind is observed as
part of the state and the dynamics are active over the whole globe.

Sources
    * WeatherBench 2 public bucket (Zarr, 6-hourly, 1959-2023), read with
      xarray / zarr / gcsfs:   ``gs://weatherbench2/datasets/era5/...``
    * local NetCDF files (one file, a list or a glob) and local Zarr stores
    * local NumPy files (``.npz`` with ``fields``, ``lat``, ``lon`` and optionally
      ``time`` / ``variables``; or a bare ``.npy`` array [T, C, H, W])
    * a synthetic latitude-longitude series for smoke tests and CI

Pipeline
    source -> ``build_cache`` -> ``<cache>/fields.npy`` (float32 memmap [T, C, H, W],
    latitude south-to-north, longitude eastward) + ``times.npy`` + ``meta.json``
    -> ``LatLonSeries`` -> chronological splits -> training-period statistics,
    climatology and percentiles -> ``TrainWindows`` / ``ForecastWindows`` datasets
    for ``torch.utils.data.DataLoader``.

Temporal protocol.  The 6-hourly fields are averaged to daily means (default) or
kept 6-hourly.  Splits are chronological - train 1979-2017, validation
2018-2019, test 2020-2023 - and a forecast window (context + targets) never
crosses a split boundary.  Channel statistics, climatology and every
calibration quantity are computed from the training period only.

Grids.  32 x 64 (5.625 degrees, cell centres, no pole rows) and 121 x 240
(1.5 degrees, with both poles).  A patch tokeniser needs a row count divisible
by the patch size, so the 121-row grid is used with one pole row dropped
(``crop_lat("drop-south")`` -> 120 x 240); the cache keeps all rows.
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from .diagnostics import LatLonGrid

Tensor = torch.Tensor

WB2_ROOT = "gs://weatherbench2/datasets/era5"
WB2_STORES: Dict[Tuple[int, int], str] = {                     # keyed by (H, W) = (latitudes, longitudes)
    (32, 64): f"{WB2_ROOT}/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr",
    (121, 240): f"{WB2_ROOT}/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
    (721, 1440): f"{WB2_ROOT}/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr",
}
SURFACE_VARIABLES: Tuple[str, ...] = ("2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind")
DEFAULT_SPLITS: Dict[str, Tuple[int, int]] = {"train": (1979, 2017), "val": (2018, 2019), "test": (2020, 2023)}
FREQUENCIES = {"daily": 24, "6h": 6}

# names under which a variable / coordinate may appear in a source file
_VARIABLE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "2m_temperature": ("2m_temperature", "t2m", "2t", "T2M"),
    "10m_u_component_of_wind": ("10m_u_component_of_wind", "u10", "10u", "U10"),
    "10m_v_component_of_wind": ("10m_v_component_of_wind", "v10", "10v", "V10"),
    "temperature": ("temperature", "t"),
    "geopotential": ("geopotential", "z"),
    "u_component_of_wind": ("u_component_of_wind", "u"),
    "v_component_of_wind": ("v_component_of_wind", "v"),
    "specific_humidity": ("specific_humidity", "q"),
    "mean_sea_level_pressure": ("mean_sea_level_pressure", "msl"),
}
_COORD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "time": ("time", "valid_time"),
    "lat": ("latitude", "lat"),
    "lon": ("longitude", "lon"),
    "level": ("level", "pressure_level", "isobaricInhPa", "plev"),
}


def parse_resolution(text: str) -> Tuple[int, int]:
    """``"32x64"`` -> (32, 64) = (latitudes, longitudes)."""
    try:
        h, w = (int(v) for v in text.lower().split("x"))
    except ValueError as err:
        raise ValueError(f"resolution must look like 32x64 (latitudes x longitudes), got '{text}'") from err
    return h, w


def cache_name(resolution: Tuple[int, int], frequency: str) -> str:
    return f"era5_{resolution[0]}x{resolution[1]}_{frequency}"


def vector_channels(variables: Sequence[str]) -> Tuple[int, ...]:
    """Channels holding horizontal wind components (they change sign across a pole)."""
    return tuple(i for i, v in enumerate(variables) if "u_component_of_wind" in v or "v_component_of_wind" in v)


def calendar_bins(times: np.ndarray, frame_hours: int) -> np.ndarray:
    """Climatology bin of every time stamp: (day of a 366-day year) * steps_per_day + step of the day.

    The day index follows month and day (29 February has its own bin), so a
    calendar date maps to the same bin in leap and ordinary years.
    """
    t = np.asarray(times).astype("datetime64[h]")
    days = t.astype("datetime64[D]")
    month = days.astype("datetime64[M]")
    year_month = month.astype(int)                                            # months since 1970-01
    month_of_year = year_month % 12
    day_of_month = (days - month.astype("datetime64[D]")).astype(int)
    leap_starts = np.cumsum([0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30])
    doy = leap_starts[month_of_year] + day_of_month
    steps_per_day = max(1, 24 // int(frame_hours))
    step = ((t - days.astype("datetime64[h]")).astype(int) // int(frame_hours)) % steps_per_day
    return (doy * steps_per_day + step).astype(np.int64)


# --------------------------------------------------------------------------- #
# Series container
# --------------------------------------------------------------------------- #
class LatLonSeries:
    """A regular time series of global fields ``[T, C, H, W]`` (float32, physical units).

    The data is either an in-memory array or a memory-mapped ``fields.npy`` of a
    cache directory (``path``).  A memory map is opened lazily and dropped when
    the object is pickled, so DataLoader worker processes each open their own
    handle instead of receiving a copy of the data.

    lat  : [H] degrees, ascending (south to north)
    lon  : [W] degrees east, ascending
    times: [T] ``datetime64[h]`` time stamps (start of the averaging interval)
    rows : latitude rows in use (a slice of the stored rows; see ``crop_lat``)
    """

    def __init__(self, fields: Optional[np.ndarray], times: np.ndarray, lat: Sequence[float], lon: Sequence[float],
                 variables: Sequence[str], frame_hours: int, source: str = "", path: Optional[str] = None,
                 rows: Optional[slice] = None):
        if fields is None and path is None:
            raise ValueError("either an array or the path of a cache directory is required")
        self._fields = fields
        self.path = path
        self.times = np.asarray(times).astype("datetime64[h]")
        self._lat_all = np.asarray(lat, dtype=np.float64)
        self.lon = np.asarray(lon, dtype=np.float64)
        self.variables = list(variables)
        self.frame_hours = int(frame_hours)
        self.source = source
        self.rows = rows if rows is not None else slice(0, len(self._lat_all))
        if len(self._lat_all) > 1 and self._lat_all[0] > self._lat_all[-1]:
            raise ValueError("latitudes must be stored south to north (use build_cache / from_arrays)")
        if fields is not None and fields.shape[0] != len(self.times):
            raise ValueError("fields and times disagree on the number of frames")

    # ---- storage ----------------------------------------------------------- #
    @property
    def data(self) -> np.ndarray:
        if self._fields is None:
            self._fields = np.load(os.path.join(self.path, "fields.npy"), mmap_mode="r")
        return self._fields

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        if self.path is not None:
            state["_fields"] = None                      # workers re-open the memory map
        return state

    @property
    def lat(self) -> np.ndarray:
        return self._lat_all[self.rows]

    @property
    def T(self) -> int:
        return len(self.times)

    @property
    def C(self) -> int:
        return len(self.variables)

    @property
    def H(self) -> int:
        return len(self.lat)

    @property
    def W(self) -> int:
        return len(self.lon)

    @property
    def dt_seconds(self) -> float:
        return 3600.0 * self.frame_hours

    def __len__(self) -> int:
        return self.T

    def __repr__(self) -> str:
        return (f"LatLonSeries({self.T} frames x {self.C} channels x {self.H} x {self.W}, every {self.frame_hours} h, "
                f"{self.times[0]} .. {self.times[-1]}, source={self.source or self.path})")

    # ---- access ------------------------------------------------------------ #
    def frames(self, i0: int, i1: int) -> np.ndarray:
        """Frames ``i0 <= i < i1`` as an array [i1 - i0, C, H, W] (a view for in-memory data)."""
        return self.data[i0:i1, :, self.rows]

    def tensor(self, i0: int, i1: int) -> Tensor:
        """Frames ``i0 <= i < i1`` as a float32 tensor (always a private copy, also for memory-mapped data)."""
        return torch.from_numpy(np.array(self.frames(i0, i1), dtype=np.float32))

    def grid(self) -> LatLonGrid:
        return LatLonGrid(self.lat, self.lon)

    def crop_lat(self, mode: str = "none") -> "LatLonSeries":
        """Latitude rows used by the model.

        none        all stored rows
        drop-south  without the southernmost row (121 -> 120 rows: the south-pole point)
        drop-north  without the northernmost row
        The data is shared; only the row selection changes.
        """
        n = len(self._lat_all)
        if mode == "none":
            rows = slice(0, n)
        elif mode == "drop-south":
            rows = slice(1, n)
        elif mode == "drop-north":
            rows = slice(0, n - 1)
        else:
            raise ValueError("lat crop must be 'none', 'drop-south' or 'drop-north'")
        return LatLonSeries(self._fields, self.times, self._lat_all, self.lon, self.variables, self.frame_hours,
                            self.source, self.path, rows)

    def index_range(self, start: Any, end: Any) -> Tuple[int, int]:
        """Frame indices [i0, i1) with ``start <= time < end`` (anything ``np.datetime64`` accepts)."""
        t0, t1 = np.datetime64(start, "h"), np.datetime64(end, "h")
        return int(np.searchsorted(self.times, t0, side="left")), int(np.searchsorted(self.times, t1, side="left"))

    def year_range(self, first_year: int, last_year: int) -> Tuple[int, int]:
        """Frame indices of the calendar years ``first_year .. last_year`` (inclusive)."""
        return self.index_range(f"{int(first_year)}-01-01", f"{int(last_year) + 1}-01-01")

    def splits(self, years: Optional[Dict[str, Tuple[int, int]]] = None) -> Dict[str, Tuple[int, int]]:
        """Chronological splits as frame-index ranges; raises if a split is empty or the splits overlap."""
        years = years or DEFAULT_SPLITS
        out = {name: self.year_range(a, b) for name, (a, b) in years.items()}
        last = -1
        for name, (i0, i1) in sorted(out.items(), key=lambda kv: kv[1][0]):
            if i1 <= i0:
                raise ValueError(f"split '{name}' ({years[name]}) contains no frame of {self!r}")
            if i0 < last:
                raise ValueError(f"split '{name}' overlaps the preceding split")
            last = i1
        return out

    def describe(self) -> Dict[str, Any]:
        return {"frames": self.T, "variables": self.variables, "H": self.H, "W": self.W,
                "frame_hours": self.frame_hours, "first": str(self.times[0]), "last": str(self.times[-1]),
                "lat_first": float(self.lat[0]), "lat_last": float(self.lat[-1]), "source": self.source,
                "path": self.path}


def from_arrays(fields: np.ndarray, lat: Sequence[float], lon: Sequence[float], times: Optional[np.ndarray] = None,
                variables: Optional[Sequence[str]] = None, frame_hours: int = 24, start: str = "1979-01-01",
                source: str = "arrays") -> LatLonSeries:
    """In-memory series from arrays; latitudes given north-to-south are flipped to south-to-north."""
    fields = np.asarray(fields)
    if fields.ndim != 4:
        raise ValueError(f"fields must be [T, C, H, W], got shape {fields.shape}")
    lat = np.asarray(lat, dtype=np.float64)
    if len(lat) != fields.shape[2] or len(lon) != fields.shape[3]:
        raise ValueError("lat / lon lengths do not match the field shape")
    if lat[0] > lat[-1]:
        lat, fields = lat[::-1], fields[:, :, ::-1]
    if times is None:
        times = np.datetime64(start, "h") + np.arange(fields.shape[0]) * np.timedelta64(int(frame_hours), "h")
    variables = list(variables) if variables is not None else list(SURFACE_VARIABLES) + [
        f"channel_{i}" for i in range(3, fields.shape[1])]
    if len(variables) != fields.shape[1]:
        raise ValueError("the number of variable names does not match the channel axis")
    return LatLonSeries(np.ascontiguousarray(fields, dtype=np.float32), times, lat, lon, variables, frame_hours, source)


def equiangular_grid(H: int, W: int, with_poles: Optional[bool] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Latitudes / longitudes of an equiangular grid (south to north, eastward from 0).

    ``with_poles=None`` infers the convention from the row count: an odd number
    of rows includes both poles (e.g. 121, 721), an even number places the rows
    at cell centres (e.g. 32).
    """
    if with_poles is None:
        with_poles = H % 2 == 1
    lat = np.linspace(-90.0, 90.0, H) if with_poles else -90.0 + (np.arange(H) + 0.5) * (180.0 / H)
    return lat, np.arange(W) * (360.0 / W)


# --------------------------------------------------------------------------- #
# Synthetic latitude-longitude series (smoke tests, CI)
# --------------------------------------------------------------------------- #
def synthetic_series(n_frames: int = 420, H: int = 16, W: int = 32, frame_hours: int = 24, seed: int = 0,
                     start: str = "2017-01-01", n_waves: int = 6, noise: float = 0.3) -> LatLonSeries:
    """Small synthetic global series with the layout of the ERA5 state [T, U, V].

    A zonal jet plus travelling planetary waves defines a non-divergent wind
    (U, V from a stream function); temperature has a meridional gradient, a
    seasonal cycle, anomalies that travel with the waves and a little
    temporally correlated noise.  The dynamics are active everywhere on the
    globe and predictable from a few past frames, so the complete pipeline -
    training, calibration, every cache policy, every filter - can be exercised
    in seconds without any download.  It is *not* a substitute for ERA5.
    """
    rng = np.random.default_rng(seed)
    lat, lon = equiangular_grid(H, W)
    phi = np.radians(lat)[None, :, None]
    lam = np.radians(lon)[None, None, :]
    days = (np.arange(n_frames) * frame_hours / 24.0)[:, None, None]
    m = rng.integers(1, 5, size=n_waves)
    period = rng.uniform(8.0, 30.0, size=n_waves)
    omega = 2.0 * math.pi / period * rng.choice([1.0, 1.0, 1.0, -1.0], size=n_waves)
    theta = rng.uniform(0.0, 2.0 * math.pi, size=n_waves)
    n_lat = rng.integers(1, 4, size=n_waves)
    beta = rng.uniform(0.0, math.pi, size=n_waves)
    amp_psi = rng.uniform(4.0, 9.0, size=n_waves) / m
    amp_t = rng.uniform(2.0, 5.0, size=n_waves)
    cos, sin = np.cos(phi), np.sin(phi)
    u = 12.0 * cos * (1.0 + 0.0 * lam) + 0.0 * days
    v = np.zeros((n_frames, H, W))
    temp = 288.0 - 45.0 * sin ** 2 + 12.0 * sin * np.cos(2.0 * math.pi * (days - 200.0) / 365.25) + 0.0 * lam
    for k in range(n_waves):
        arg = m[k] * lam - omega[k] * days + theta[k]
        g = cos ** 2 * np.sin(n_lat[k] * phi + beta[k])
        dg = -2.0 * cos * sin * np.sin(n_lat[k] * phi + beta[k]) + cos ** 2 * n_lat[k] * np.cos(n_lat[k] * phi + beta[k])
        u = u - amp_psi[k] * np.cos(arg) * dg                                  # u = -d psi / d lat
        v = v - amp_psi[k] * m[k] * np.sin(arg) * cos * np.sin(n_lat[k] * phi + beta[k])   # v = (1 / cos) d psi / d lon
        temp = temp + amp_t[k] * np.cos(arg + 0.6) * g
    if noise > 0:                                                              # smooth AR(1) weather noise
        kx = np.fft.rfftfreq(W, d=1.0 / W)
        damp = np.exp(-(kx / max(2.0, W / 8.0)) ** 2)[None, None, :]
        state = np.zeros((3, H, W))
        fields_noise = np.zeros((n_frames, 3, H, W))
        for t in range(n_frames):
            white = rng.standard_normal((3, H, W))
            smooth = np.fft.irfft(np.fft.rfft(white, axis=-1) * damp, n=W, axis=-1)
            smooth = (smooth + np.roll(smooth, 1, axis=-2) + np.roll(smooth, -1, axis=-2)) / 3.0
            smooth[:, 0], smooth[:, -1] = smooth[:, 1], smooth[:, -2]
            state = 0.8 * state + 0.6 * smooth / max(1e-9, smooth.std())
            fields_noise[t] = state
        scale = noise * np.array([1.5, 1.0, 1.0])[None, :, None, None] * np.cos(np.radians(lat))[None, None, :, None]
        fields_noise = fields_noise * scale
    else:
        fields_noise = np.zeros((n_frames, 3, H, W))
    fields = np.stack([temp, u, v], axis=1) + fields_noise
    return from_arrays(fields.astype(np.float32), lat, lon, frame_hours=frame_hours, start=start,
                       source=f"synthetic(seed={seed})")


# --------------------------------------------------------------------------- #
# Loading: cache directories, NumPy files
# --------------------------------------------------------------------------- #
def is_cache_dir(path: str) -> bool:
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "meta.json")) \
        and os.path.isfile(os.path.join(path, "fields.npy"))


def load_cache(path: str, in_memory: bool = False) -> LatLonSeries:
    """Open a cache directory written by ``build_cache`` (memory-mapped unless ``in_memory``)."""
    if not is_cache_dir(path):
        raise FileNotFoundError(f"{path} is not a prepared ERA5 cache (meta.json / fields.npy missing)")
    with open(os.path.join(path, "meta.json")) as fh:
        meta = json.load(fh)
    times = np.load(os.path.join(path, "times.npy")).astype("datetime64[h]")
    fields = np.load(os.path.join(path, "fields.npy")) if in_memory else None
    return LatLonSeries(fields, times, meta["lat"], meta["lon"], meta["variables"], meta["frame_hours"],
                        meta.get("source", ""), None if in_memory else path)


def save_cache(series: LatLonSeries, out_dir: str, chunk: int = 512) -> str:
    """Write a series (all stored latitude rows) as a cache directory that ``load_cache`` can open."""
    os.makedirs(out_dir, exist_ok=True)
    full = series.crop_lat("none")
    tmp = os.path.join(out_dir, "fields.partial.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(full.T, full.C, full.H, full.W))
    for j in range(0, full.T, chunk):
        out[j:j + chunk] = full.frames(j, min(full.T, j + chunk))
    out.flush()
    del out
    os.replace(tmp, os.path.join(out_dir, "fields.npy"))
    np.save(os.path.join(out_dir, "times.npy"), full.times)
    meta = {"variables": full.variables, "frame_hours": full.frame_hours,
            "frequency": {v: k for k, v in FREQUENCIES.items()}.get(full.frame_hours, f"{full.frame_hours}h"),
            "n_frames": full.T, "lat": [float(v) for v in full.lat], "lon": [float(v) for v in full.lon],
            "first": str(full.times[0]), "last": str(full.times[-1]), "source": full.source,
            "latitude_order": "south_to_north", "dtype": "float32",
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    return out_dir


def load_numpy(path: str, frame_hours: int = 24, start: str = "1979-01-01") -> LatLonSeries:
    """Series from ``.npz`` (``fields`` [T, C, H, W], ``lat``, ``lon``; optional ``time`` as datetime64
    or ISO strings, ``variables``, ``frame_hours``) or from a bare ``.npy`` array, for which an
    equiangular grid is assumed and the time axis starts at ``start``."""
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            fields = z["fields"]
            lat, lon = z["lat"], z["lon"]
            times = z["time"].astype("datetime64[h]") if "time" in z.files else None
            variables = [str(v) for v in z["variables"]] if "variables" in z.files else None
            frame_hours = int(z["frame_hours"]) if "frame_hours" in z.files else frame_hours
        return from_arrays(fields, lat, lon, times, variables, frame_hours, start, source=path)
    fields = np.load(path, mmap_mode="r")
    if fields.ndim != 4:
        raise ValueError(f"{path}: expected an array [T, C, H, W], got shape {fields.shape}")
    lat, lon = equiangular_grid(fields.shape[2], fields.shape[3])
    return from_arrays(fields, lat, lon, None, None, frame_hours, start, source=path)


# --------------------------------------------------------------------------- #
# Building a cache from Zarr / NetCDF (WeatherBench 2 bucket or local files)
# --------------------------------------------------------------------------- #
def _find(names: Sequence[str], candidates: Sequence[str], what: str, required: bool = True) -> Optional[str]:
    for c in candidates:
        if c in names:
            return c
    if required:
        raise KeyError(f"no {what} found (looked for {list(candidates)}; available: {sorted(map(str, names))[:40]})")
    return None


def open_source(source: Union[str, Sequence[str]], storage_options: Optional[Dict[str, Any]] = None):
    """Open a Zarr store (``gs://`` or local) or NetCDF file(s) lazily as an ``xarray.Dataset``.

    ``gs://`` paths are read anonymously by default (``token="anon"``); pass
    ``storage_options`` to use credentials or another fsspec file system.
    """
    try:
        import xarray as xr
    except ImportError as err:                                      # pragma: no cover - optional dependency
        raise ImportError("reading Zarr / NetCDF needs xarray (pip install xarray zarr gcsfs netCDF4 dask)") from err
    if isinstance(source, str) and ("://" in source or source.rstrip("/").endswith(".zarr")):
        opts = storage_options
        if opts is None and source.startswith(("gs://", "gcs://")):
            opts = {"token": "anon"}
        try:                                   # the WeatherBench 2 stores hold one time step per chunk:
            import zarr                        # fetch many of these small objects concurrently (zarr >= 3)
            zarr.config.set({"async.concurrency": 64})
        except Exception:                      # older zarr versions have no such setting
            pass
        return xr.open_zarr(source, storage_options=opts) if opts else xr.open_zarr(source)
    files: List[str] = []
    for item in ([source] if isinstance(source, str) else list(source)):
        hits = sorted(glob.glob(item)) if any(ch in item for ch in "*?[") else [item]
        files.extend(hits)
    if not files:
        raise FileNotFoundError(f"no file matches {source}")
    if len(files) == 1:
        return xr.open_dataset(files[0])
    return xr.open_mfdataset(files, combine="by_coords")


def _select_variable(ds, name: str, coords: Dict[str, Optional[str]]):
    """DataArray [time, lat, lon] of ``name`` (``"variable"`` or ``"variable@level"``)."""
    base, _, level = name.partition("@")
    key = _find(list(ds.data_vars), _VARIABLE_ALIASES.get(base, (base,)), f"variable '{base}'")
    da = ds[key]
    if level:
        if coords["level"] is None or coords["level"] not in da.dims:
            raise KeyError(f"'{name}' requested but '{key}' has no pressure-level dimension")
        da = da.sel({coords["level"]: float(level)})
    extra = [d for d in da.dims if d not in (coords["time"], coords["lat"], coords["lon"])]
    for d in extra:
        if da.sizes[d] != 1:
            raise ValueError(f"variable '{key}' has an unexpected dimension '{d}' of size {da.sizes[d]} "
                             f"(use 'name@level' for pressure-level variables)")
        da = da.isel({d: 0})
    return da.transpose(coords["time"], coords["lat"], coords["lon"])


def build_cache(source: Union[str, Sequence[str]], out_dir: str, variables: Sequence[str] = SURFACE_VARIABLES,
                years: Tuple[int, int] = (1979, 2023), frequency: str = "daily",
                storage_options: Optional[Dict[str, Any]] = None, overwrite: bool = False,
                expect_shape: Optional[Tuple[int, int]] = None,
                log: Optional[Callable[[str], None]] = print) -> str:
    """Preprocess a Zarr / NetCDF source into a local cache directory and return its path.

    * the requested variables are stacked into channels [T, C, H, W] (float32);
      the first three (temperature, eastward wind, northward wind) must exist,
      further variables that the source does not contain are skipped with a note
    * 6-hourly (or hourly) fields are averaged to ``frequency`` = ``daily``
      means, or kept at ``6h``; incomplete days at either end are dropped
    * latitudes are stored south to north, longitudes eastward
    * one calendar year is read at a time, so memory stays bounded

    The cache is complete when ``meta.json`` exists; an interrupted build is
    simply repeated.
    """
    if frequency not in FREQUENCIES:
        raise ValueError(f"frequency must be one of {list(FREQUENCIES)}")
    say = log if log is not None else (lambda msg: None)
    if is_cache_dir(out_dir) and not overwrite:
        say(f"[era5] cache {out_dir} exists - nothing to do (use overwrite to rebuild)")
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    ds = open_source(source, storage_options)
    names = list(ds.dims) + list(ds.coords)
    coords = {"time": _find(names, _COORD_ALIASES["time"], "time coordinate"),
              "lat": _find(names, _COORD_ALIASES["lat"], "latitude coordinate"),
              "lon": _find(names, _COORD_ALIASES["lon"], "longitude coordinate"),
              "level": _find(names, _COORD_ALIASES["level"], "level coordinate", required=False)}
    arrays, kept = [], []
    for i, name in enumerate(variables):
        try:
            arrays.append(_select_variable(ds, name, coords))
            kept.append(name)
        except KeyError as err:
            if i < len(SURFACE_VARIABLES):               # the leading channels [T, U, V] are mandatory
                raise
            say(f"[era5] optional variable '{name}' is not in the source - skipped ({err})")
    lat = np.asarray(ds[coords["lat"]].values, dtype=np.float64)
    lon = np.asarray(ds[coords["lon"]].values, dtype=np.float64)
    if expect_shape is not None and (len(lat), len(lon)) != tuple(expect_shape):
        raise ValueError(f"the source grid is {len(lat)} x {len(lon)} (lat x lon) but {expect_shape[0]} x "
                         f"{expect_shape[1]} was requested - this pipeline does not regrid; use a source on the "
                         f"target grid (e.g. the matching WeatherBench 2 store)")
    flip = lat[0] > lat[-1]
    if np.any(np.diff(lon) <= 0):
        raise ValueError("longitudes must increase monotonically")
    lat_out = lat[::-1].copy() if flip else lat

    time_all = np.asarray(ds[coords["time"]].values).astype("datetime64[h]")
    t_lo, t_hi = np.datetime64(f"{years[0]}-01-01", "h"), np.datetime64(f"{years[1] + 1}-01-01", "h")
    sel = np.nonzero((time_all >= t_lo) & (time_all < t_hi))[0]
    if len(sel) < 2:
        raise ValueError(f"the source holds no data for {years[0]}-{years[1]} (it covers {time_all[0]} .. {time_all[-1]})")
    src_times = time_all[sel]
    steps = np.diff(src_times).astype(int)
    if not np.all(steps == steps[0]) or steps[0] <= 0:
        raise ValueError("the source time axis is not regular in the requested period")
    src_hours = int(steps[0])
    frame_hours = FREQUENCIES[frequency]
    if frame_hours % src_hours:
        raise ValueError(f"cannot aggregate {src_hours}-hourly data to {frame_hours}-hourly frames")
    per_frame = frame_hours // src_hours
    # complete frames only: frame boundaries are multiples of frame_hours since 00:00 of the first day
    offset = (src_times - src_times.astype("datetime64[D]").astype("datetime64[h]")).astype(int)
    first = int(np.argmax(offset % frame_hours == 0))
    n_frames = (len(src_times) - first) // per_frame
    if n_frames < 2:
        raise ValueError("fewer than two complete frames in the requested period")
    frame_times = src_times[first:first + n_frames * per_frame:per_frame]
    H, W, C = len(lat), len(lon), len(arrays)
    say(f"[era5] {source} -> {out_dir}: {n_frames} frames ({frequency}) x {C} channels x {H} x {W} "
        f"= {n_frames * C * H * W * 4 / 2 ** 30:.2f} GiB, variables {kept}")
    tmp = os.path.join(out_dir, "fields.partial.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n_frames, C, H, W))
    frame_year = frame_times.astype("datetime64[Y]").astype(int) + 1970
    tic = time.time()
    for year in np.unique(frame_year):
        f_idx = np.nonzero(frame_year == year)[0]
        f0, f1 = int(f_idx[0]), int(f_idx[-1]) + 1
        s0, s1 = int(sel[first + f0 * per_frame]), int(sel[first + f1 * per_frame - 1]) + 1
        for c, da in enumerate(arrays):
            block = np.asarray(da.isel({coords["time"]: slice(s0, s1)}).values, dtype=np.float32)
            if not np.isfinite(block).all():
                raise ValueError(f"variable '{kept[c]}' contains non-finite values in {year}")
            if flip:
                block = block[:, ::-1]
            out[f0:f1, c] = block.reshape(f1 - f0, per_frame, H, W).mean(axis=1) if per_frame > 1 else block
        say(f"[era5]   {year}: {f1 - f0} frames  [{time.time() - tic:.0f}s]")
    out.flush()
    del out
    os.replace(tmp, os.path.join(out_dir, "fields.npy"))
    np.save(os.path.join(out_dir, "times.npy"), frame_times.astype("datetime64[h]"))
    meta = {"variables": kept, "frame_hours": frame_hours, "frequency": frequency, "n_frames": int(n_frames),
            "lat": [float(v) for v in lat_out], "lon": [float(v) for v in lon], "years": [int(years[0]), int(years[1])],
            "first": str(frame_times[0]), "last": str(frame_times[-1]), "source": str(source),
            "source_step_hours": src_hours, "aggregation": "mean" if per_frame > 1 else "none",
            "latitude_order": "south_to_north", "dtype": "float32", "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    say(f"[era5] cache complete in {time.time() - tic:.0f}s")
    return out_dir


def resolve_series(data_path: Optional[str] = None, resolution: Tuple[int, int] = (32, 64),
                   frequency: str = "daily", variables: Sequence[str] = SURFACE_VARIABLES,
                   years: Tuple[int, int] = (1979, 2023), data_root: str = "data/era5", download: bool = False,
                   source: Optional[str] = None, storage_options: Optional[Dict[str, Any]] = None,
                   in_memory: bool = False, log: Optional[Callable[[str], None]] = print) -> LatLonSeries:
    """Locate or build the ERA5 series the experiments run on.

    data_path given
        a cache directory                -> used as it is
        a ``.npz`` / ``.npy`` file       -> loaded into memory
        NetCDF file(s) / glob, Zarr store (local or ``gs://``)
                                         -> preprocessed once into ``data_root/era5_<H>x<W>_<frequency>``
    data_path omitted
        the cache ``data_root/era5_<H>x<W>_<frequency>`` if it exists; otherwise, with
        ``download=True``, it is built from ``source`` (default: the WeatherBench 2
        store of that resolution).
    """
    cache = os.path.join(data_root, cache_name(resolution, frequency))
    if data_path is not None:
        if is_cache_dir(data_path):
            return load_cache(data_path, in_memory)
        if data_path.endswith((".npz", ".npy")):
            return load_numpy(data_path, FREQUENCIES[frequency])
        build_cache(data_path, cache, variables, years, frequency, storage_options, expect_shape=resolution, log=log)
        return load_cache(cache, in_memory)
    if is_cache_dir(cache):
        return load_cache(cache, in_memory)
    if not download:
        raise FileNotFoundError(
            f"no prepared ERA5 cache at {cache}.  Run `python scripts/prepare_era5.py --resolution "
            f"{resolution[0]}x{resolution[1]} --frequency {frequency}` (or pass --download / --data-path), "
            f"or use --smoke-test for a synthetic run.")
    src = source or WB2_STORES.get(tuple(resolution))
    if src is None:
        raise ValueError(f"no WeatherBench 2 store is registered for {resolution[0]} x {resolution[1]}; "
                         f"known: {sorted(WB2_STORES)}; pass an explicit source")
    build_cache(src, cache, variables, years, frequency, storage_options, expect_shape=resolution, log=log)
    return load_cache(cache, in_memory)


# --------------------------------------------------------------------------- #
# Training-period statistics and climatology
# --------------------------------------------------------------------------- #
def channel_statistics(series: LatLonSeries, i0: int, i1: int, chunk: int = 512) -> Dict[str, Tensor]:
    """Area-weighted mean and standard deviation, and min / max, of every channel over frames [i0, i1).

    Meant for the training period: these are the normalisation statistics
    (``mean``, ``std``) and the admissible range used by the projection filter
    (``min``, ``max``).  Sums are accumulated in float64.
    """
    if i1 - i0 < 1:
        raise ValueError("empty frame range")
    w = series.grid().area.double().numpy()                                   # [H, 1], mean one
    C = series.C
    chunk = max(1, min(chunk, int(16e6 // (C * series.H * series.W))))        # bounds the float64 work arrays
    s1, s2 = np.zeros(C), np.zeros(C)
    lo, hi = np.full(C, np.inf), np.full(C, -np.inf)
    n = 0
    for j in range(i0, i1, chunk):
        x = np.asarray(series.frames(j, min(i1, j + chunk)), dtype=np.float64)   # [n, C, H, W]
        s1 += (x * w).mean(axis=(2, 3)).sum(axis=0)
        s2 += (x * x * w).mean(axis=(2, 3)).sum(axis=0)
        lo = np.minimum(lo, x.min(axis=(0, 2, 3)))
        hi = np.maximum(hi, x.max(axis=(0, 2, 3)))
        n += x.shape[0]
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12))
    as_t = lambda a: torch.tensor(a, dtype=torch.float32)                      # noqa: E731
    return {"mean": as_t(mean), "std": as_t(std), "min": as_t(lo), "max": as_t(hi), "n_frames": n}


def climatology(series: LatLonSeries, i0: int, i1: int, window_days: int = 15, chunk: int = 256) -> np.ndarray:
    """Calendar climatology of frames [i0, i1): ``[366 * steps_per_day, C, H, W]`` (float32).

    Mean per calendar day (and time of day for sub-daily frames), smoothed with
    a circular running mean of +-``window_days`` days that is weighted by the
    number of samples, so sparsely populated days (29 February, short training
    periods) borrow from their neighbours.  Bins without any sample inside the
    window are filled with the overall mean.  Index it with ``calendar_bins``.
    """
    spd = max(1, 24 // series.frame_hours)
    n_bins = 366 * spd
    bins = calendar_bins(series.times[i0:i1], series.frame_hours)
    total = np.zeros((n_bins, series.C, series.H, series.W), dtype=np.float32)
    count = np.zeros(n_bins, dtype=np.float64)
    for j in range(i0, i1, chunk):
        x = np.asarray(series.frames(j, min(i1, j + chunk)), dtype=np.float32)
        b = bins[j - i0:j - i0 + x.shape[0]]
        if len(np.unique(b)) == len(b):                  # consecutive frames of less than a year: plain indexing
            total[b] += x
            count[b] += 1.0
        else:
            np.add.at(total, b, x)
            np.add.at(count, b, 1.0)
    overall = total.sum(axis=0) / max(1.0, count.sum())
    total = total.reshape(366, spd, *total.shape[1:])
    count = count.reshape(366, spd)
    sm_total, sm_count = np.zeros_like(total), np.zeros_like(count)
    for s in range(-window_days, window_days + 1):
        sm_total += np.roll(total, s, axis=0)
        sm_count += np.roll(count, s, axis=0)
    empty = sm_count == 0
    clim = sm_total / np.where(empty, 1.0, sm_count)[..., None, None, None].astype(np.float32)
    clim[empty] = overall
    return clim.reshape(n_bins, series.C, series.H, series.W).astype(np.float32)


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class TrainWindows(Dataset):
    """Training windows ``{"fields": [T, C, H, W]}`` of ``n_frames`` consecutive frames.

    Every window lies inside the frame range [i0, i1) (the training period);
    windows start at every ``stride``-th frame.
    """

    def __init__(self, series: LatLonSeries, i0: int, i1: int, n_frames: int, stride: int = 1):
        if i1 - i0 < n_frames:
            raise ValueError(f"the period holds {i1 - i0} frames but a training window needs {n_frames}")
        self.series, self.n_frames = series, int(n_frames)
        self.starts = np.arange(i0, i1 - n_frames + 1, max(1, int(stride)))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> Dict[str, Tensor]:
        s = int(self.starts[i])
        return {"fields": self.series.tensor(s, s + self.n_frames)}


class ForecastWindows(Dataset):
    """Forecast windows ``{"ctx": [L, C, H, W], "target": [K, C, H, W], "start": int}``.

    A window covers L observed frames followed by K target frames and lies
    entirely inside [i0, i1), so no forecast of one split uses data of another.
    Forecasts are initialised every ``stride`` frames.  With ``clim`` (from
    ``climatology``) each item also carries the climatological fields of the
    target dates (``"clim"``), used for the anomaly correlation and the
    climatology reference forecast.
    """

    def __init__(self, series: LatLonSeries, i0: int, i1: int, L: int, K: int, stride: int = 1,
                 clim: Optional[np.ndarray] = None, max_windows: Optional[int] = None):
        if i1 - i0 < L + K:
            raise ValueError(f"the period holds {i1 - i0} frames but a forecast window needs L + K = {L + K}")
        self.series, self.L, self.K = series, int(L), int(K)
        self.starts = np.arange(i0, i1 - (L + K) + 1, max(1, int(stride)))
        if max_windows is not None and len(self.starts) > max_windows:
            pick = np.linspace(0, len(self.starts) - 1, int(max_windows)).round().astype(int)
            self.starts = self.starts[np.unique(pick)]
        self.clim = clim
        self.bins = calendar_bins(series.times, series.frame_hours) if clim is not None else None

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        s = int(self.starts[i])
        x = self.series.tensor(s, s + self.L + self.K)
        item: Dict[str, Any] = {"ctx": x[: self.L], "target": x[self.L:], "start": s}
        if self.clim is not None:
            item["clim"] = torch.from_numpy(self.clim[self.bins[s + self.L:s + self.L + self.K]])
        return item
