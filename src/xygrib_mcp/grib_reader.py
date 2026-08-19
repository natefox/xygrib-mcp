"""Read and extract data from GRIB2 files using xarray + cfgrib."""

import math
from pathlib import Path

import numpy as np
import xarray as xr


def read_grib_files(paths: list[Path], filter_keys: dict | None = None) -> xr.Dataset:
    """Open multiple GRIB2 files as a single xarray Dataset, concatenating along time."""
    backend_kwargs = {}
    if filter_keys:
        backend_kwargs["filter_by_keys"] = filter_keys

    datasets = []
    for p in paths:
        try:
            ds_list = cfgrib_open_datasets(p, backend_kwargs)
            for ds in ds_list:
                if "valid_time" in ds.coords and "valid_time" not in ds.dims:
                    ds = ds.expand_dims("valid_time")
                elif "time" in ds.coords and "time" not in ds.dims:
                    ds = ds.expand_dims("time")
                elif "step" in ds.coords and "step" not in ds.dims:
                    ds = ds.expand_dims("step")
                datasets.append(ds)
        except Exception:
            continue

    if not datasets:
        raise ValueError("No valid GRIB data found in provided files")

    time_dim = None
    for dim in ["valid_time", "time", "step"]:
        if dim in datasets[0].dims:
            time_dim = dim
            break

    if time_dim and len(datasets) > 1:
        try:
            merged = xr.concat(datasets, dim=time_dim, combine_attrs="override")
            return merged
        except Exception:
            pass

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


def _extract_var(val: np.ndarray, var_name: str, result: dict):
    """Extract a variable value, handling multi-component swell data."""
    if val.ndim == 0:
        v = val.item()
        if isinstance(v, float) and (math.isnan(v) or v > 1e30):
            return
        result[var_name] = round(float(v), 2)
    elif val.ndim == 1 and val.shape[0] <= 5:
        for i, v in enumerate(val):
            v = float(v)
            if math.isnan(v) or v > 1e30:
                continue
            suffix = "" if i == 0 else f"_{i+1}"
            result[f"{var_name}{suffix}"] = round(v, 2)
    else:
        try:
            v = float(val.flat[0])
            if not (math.isnan(v) or v > 1e30):
                result[var_name] = round(v, 2)
        except (ValueError, IndexError):
            pass


def _find_ocean_point(ds: xr.Dataset, lat: float, lon: float) -> tuple[float, float]:
    """Find nearest non-NaN grid point — coastal spots often fall on land cells."""
    if lon < 0 and ds.longitude.values.min() >= 0:
        lon = lon + 360

    ref_var = None
    for v in ["swh", "perpw", "HTSGW"]:
        if v in ds.data_vars:
            ref_var = v
            break
    if ref_var is None:
        return lat, lon

    point = ds.sel(latitude=lat, longitude=lon, method="nearest")
    val = point[ref_var].values
    if val.ndim == 0 and not math.isnan(float(val)):
        return lat, lon

    lats = ds.latitude.values
    lons = ds.longitude.values
    data = ds[ref_var].values
    if data.ndim == 3:
        data = data[0]

    best_dist = float("inf")
    best_lat, best_lon = lat, lon
    for i, la in enumerate(lats):
        for j, lo in enumerate(lons):
            if np.isnan(data[i, j]):
                continue
            d = (la - lat) ** 2 + (lo - lon) ** 2
            if d < best_dist:
                best_dist = d
                best_lat, best_lon = la, lo

    return best_lat, best_lon


def extract_point(ds: xr.Dataset, lat: float, lon: float) -> dict:
    """Extract all variables at the nearest ocean grid point to lat/lon."""
    lat, lon = _find_ocean_point(ds, lat, lon)

    point = ds.sel(latitude=lat, longitude=lon, method="nearest")
    result = {}

    for var_name in point.data_vars:
        val = point[var_name].values
        _extract_var(val, var_name, result)

    return result


def extract_time_series(
    ds: xr.Dataset, lat: float, lon: float
) -> list[dict]:
    """Extract a time series of all variables at a point."""
    lat, lon = _find_ocean_point(ds, lat, lon)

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
            _extract_var(val, var_name, record)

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
