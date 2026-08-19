"""Read and extract data from GRIB2 files using xarray + cfgrib."""

import math
from pathlib import Path

import numpy as np
import xarray as xr


def read_grib_files(paths: list[Path], filter_keys: dict | None = None) -> xr.Dataset:
    """Open multiple GRIB2 files as a single xarray Dataset."""
    backend_kwargs = {}
    if filter_keys:
        backend_kwargs["filter_by_keys"] = filter_keys

    datasets = []
    for p in paths:
        try:
            ds_list = cfgrib_open_datasets(p, backend_kwargs)
            datasets.extend(ds_list)
        except Exception:
            continue

    if not datasets:
        raise ValueError("No valid GRIB data found in provided files")

    merged = xr.merge(datasets, compat="override")
    return merged


def cfgrib_open_datasets(path: Path, backend_kwargs: dict) -> list[xr.Dataset]:
    """Open a GRIB file, handling multi-message files that need separate datasets."""
    try:
        ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs=backend_kwargs)
        return [ds]
    except Exception:
        try:
            datasets = []
            for i in range(10):
                try:
                    bk = {**backend_kwargs, "errors": "ignore", "indexpath": ""}
                    bk.setdefault("filter_by_keys", {})
                    ds = xr.open_dataset(
                        path, engine="cfgrib",
                        backend_kwargs={**bk, "filter_by_keys": {**bk.get("filter_by_keys", {})}},
                    )
                    datasets.append(ds)
                    break
                except Exception:
                    continue
            return datasets
        except Exception:
            return []


def extract_point(ds: xr.Dataset, lat: float, lon: float) -> dict:
    """Extract all variables at the nearest grid point to lat/lon."""
    if lon < 0 and ds.longitude.values.min() >= 0:
        lon = lon + 360

    point = ds.sel(latitude=lat, longitude=lon, method="nearest")
    result = {}

    for var_name in point.data_vars:
        val = point[var_name].values
        if hasattr(val, "item"):
            val = val.item()
        if isinstance(val, float) and (math.isnan(val) or val > 1e30):
            continue
        result[var_name] = float(val)

    return result


def extract_time_series(
    ds: xr.Dataset, lat: float, lon: float
) -> list[dict]:
    """Extract a time series of all variables at a point."""
    if lon < 0 and ds.longitude.values.min() >= 0:
        lon = lon + 360

    point = ds.sel(latitude=lat, longitude=lon, method="nearest")
    time_dim = None
    for dim in ["valid_time", "time", "step"]:
        if dim in point.dims:
            time_dim = dim
            break

    if time_dim is None:
        return [extract_point(ds, lat, lon)]

    records = []
    for i in range(len(point[time_dim])):
        step = point.isel({time_dim: i})
        record = {}

        t = step[time_dim].values
        if hasattr(t, "astype"):
            t = int(t.astype("datetime64[s]").astype("int64"))
            from datetime import datetime, timezone
            record["time"] = datetime.fromtimestamp(t, tz=timezone.utc).isoformat()
        else:
            record["time"] = str(t)

        for var_name in step.data_vars:
            val = step[var_name].values
            if hasattr(val, "item"):
                val = val.item()
            if isinstance(val, float) and (math.isnan(val) or val > 1e30):
                continue
            record[var_name] = round(float(val), 2)

        records.append(record)

    return records


def wind_from_uv(u: float, v: float) -> tuple[float, float]:
    """Convert U/V wind components to speed (m/s) and direction (degrees FROM)."""
    speed = math.sqrt(u**2 + v**2)
    direction = (270 - math.degrees(math.atan2(v, u))) % 360
    return round(speed, 1), round(direction, 0)


def meters_to_feet(m: float) -> float:
    return round(m * 3.28084, 1)


def mps_to_mph(mps: float) -> float:
    return round(mps * 2.23694, 1)


def mps_to_knots(mps: float) -> float:
    return round(mps * 1.94384, 1)


def kelvin_to_f(k: float) -> float:
    return round((k - 273.15) * 9 / 5 + 32, 1)
