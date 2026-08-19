"""Download GRIB2 data from NOAA NOMADS.

Supports:
- GFS-Wave (global wave/swell model, 0.25° resolution)
- GFS (global atmospheric model, 0.25° resolution)
"""

import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

import httpx

CACHE_DIR = Path(os.environ.get("XYGRIB_CACHE_DIR", Path.home() / ".cache" / "xygrib-mcp"))

NOMADS_BASE = "https://nomads.ncep.noaa.gov/cgi-bin"

WAVE_VARS = [
    "HTSGW",   # significant height of combined wind waves and swell
    "PERPW",   # primary wave mean period
    "DIRPW",   # primary wave direction
    "WVHGT",   # wind wave height
    "WVPER",   # wind wave period
    "WVDIR",   # wind wave direction
    "SWELL",   # swell height
    "SWPER",   # swell period
    "SWDIR",   # swell direction
]

GFS_SURFACE_VARS = [
    "UGRD",    # u-component wind
    "VGRD",    # v-component wind
    "GUST",    # wind gust
    "TMP",     # temperature
    "PRATE",   # precip rate
    "APCP",    # accumulated precip
]


def _latest_model_run() -> tuple[str, str]:
    """Find the most recent GFS model run that's likely available (6h delay)."""
    now = datetime.now(timezone.utc) - timedelta(hours=6)
    cycle = (now.hour // 6) * 6
    return now.strftime("%Y%m%d"), f"{cycle:02d}"


def _ensure_cache() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


async def download_wave_grib(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    forecast_hours: list[int] | None = None,
    date: str | None = None,
    cycle: str | None = None,
) -> list[Path]:
    """Download GFS-Wave GRIB2 files for a region."""
    if date is None or cycle is None:
        date, cycle = _latest_model_run()

    if forecast_hours is None:
        forecast_hours = list(range(0, 121, 3))  # 0-120h, every 3h

    cache = _ensure_cache()
    downloaded = []

    var_params = "&".join(f"var_{v}=on" for v in WAVE_VARS)

    async with httpx.AsyncClient(timeout=60.0) as client:
        for fhr in forecast_hours:
            fname = f"gfswave_{date}_{cycle}z_f{fhr:03d}.grib2"
            fpath = cache / fname

            if fpath.exists() and fpath.stat().st_size > 0:
                downloaded.append(fpath)
                continue

            url = (
                f"{NOMADS_BASE}/filter_gfswave.pl?"
                f"dir=%2Fgfs.{date}%2F{cycle}%2Fwave%2Fgridded"
                f"&file=gfswave.t{cycle}z.global.0p25.f{fhr:03d}.grib2"
                f"&{var_params}"
                f"&subregion=&toplat={lat_max}&leftlon={lon_min}"
                f"&rightlon={lon_max}&bottomlat={lat_min}"
            )

            resp = await client.get(url, follow_redirects=True)
            if resp.status_code == 200 and len(resp.content) > 100:
                fpath.write_bytes(resp.content)
                downloaded.append(fpath)

    return downloaded


async def download_gfs_grib(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    forecast_hours: list[int] | None = None,
    date: str | None = None,
    cycle: str | None = None,
) -> list[Path]:
    """Download GFS atmospheric GRIB2 files for a region."""
    if date is None or cycle is None:
        date, cycle = _latest_model_run()

    if forecast_hours is None:
        forecast_hours = list(range(0, 121, 3))

    cache = _ensure_cache()
    downloaded = []

    var_params = "&".join(f"var_{v}=on" for v in GFS_SURFACE_VARS)

    async with httpx.AsyncClient(timeout=60.0) as client:
        for fhr in forecast_hours:
            fname = f"gfs_{date}_{cycle}z_f{fhr:03d}.grib2"
            fpath = cache / fname

            if fpath.exists() and fpath.stat().st_size > 0:
                downloaded.append(fpath)
                continue

            url = (
                f"{NOMADS_BASE}/filter_gfs_0p25.pl?"
                f"dir=%2Fgfs.{date}%2F{cycle}%2Fatmos"
                f"&file=gfs.t{cycle}z.pgrb2.0p25.f{fhr:03d}"
                f"&lev_10_m_above_ground=on&lev_surface=on"
                f"&{var_params}"
                f"&subregion=&toplat={lat_max}&leftlon={lon_min}"
                f"&rightlon={lon_max}&bottomlat={lat_min}"
            )

            resp = await client.get(url, follow_redirects=True)
            if resp.status_code == 200 and len(resp.content) > 100:
                fpath.write_bytes(resp.content)
                downloaded.append(fpath)

    return downloaded


def clear_cache(older_than_hours: int = 24) -> int:
    """Remove cached GRIB files older than N hours."""
    cutoff = datetime.now().timestamp() - (older_than_hours * 3600)
    removed = 0
    for f in CACHE_DIR.glob("*.grib2"):
        if f.stat().st_mtime < cutoff:
            f.unlink()
            removed += 1
    return removed
