"""XyGrib MCP Server — surf and weather forecasting from GRIB data."""

import asyncio
import json
import logging
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

os.environ["FASTMCP_LOG_LEVEL"] = "ERROR"
logging.getLogger("fastmcp").setLevel(logging.ERROR)
logging.getLogger("mcp").setLevel(logging.ERROR)

from fastmcp import FastMCP

from .grib_downloader import (
    download_gfs_grib,
    download_wave_grib,
    clear_cache,
    CACHE_DIR,
)
from .grib_reader import (
    read_grib_files,
    extract_point,
    extract_time_series,
    wind_from_uv,
    meters_to_feet,
    mps_to_mph,
    mps_to_knots,
    kelvin_to_f,
)
from .spots import list_spots, get_spot, SPOTS, SurfSpot
from .surf_forecast import rate_conditions, SurfCondition

mcp = FastMCP(
    "xygrib-mcp",
    instructions=(
        "Weather and surf forecasting MCP server. "
        "Downloads GRIB2 data from NOAA GFS and GFS-Wave models, "
        "parses swell/wind/weather data, and provides surf condition ratings "
        "for known spots. Use get_surf_forecast for surf predictions, "
        "list_surf_spots to see available spots, and download_forecast for raw data."
    ),
)


@mcp.tool()
async def list_surf_spots(region: str | None = None) -> str:
    """List available surf spots with their swell windows and ideal conditions.

    Args:
        region: Filter by region — 'socal', 'central_cal', 'norcal', 'hawaii', or None for all.
    """
    spots = list_spots(region)
    if not spots:
        return f"No spots found for region '{region}'. Available regions: socal, central_cal, norcal, hawaii"

    lines = []
    current_region = None
    for s in sorted(spots, key=lambda x: (x.region, x.name)):
        if s.region != current_region:
            current_region = s.region
            lines.append(f"\n## {current_region.replace('_', ' ').title()}")
        lines.append(
            f"- **{s.name}** ({s.lat}°, {s.lon}°) — "
            f"swell window {s.swell_window_min}°-{s.swell_window_max}°, "
            f"{s.exposure}"
        )

    return "\n".join(lines)


@mcp.tool()
async def get_surf_forecast(
    spot_name: str,
    hours_ahead: int = 72,
) -> str:
    """Get a detailed surf forecast for a named spot.

    Downloads latest GFS-Wave and GFS wind data, then rates conditions
    for each 3-hour forecast step. Returns swell height/period/direction,
    wind speed/direction, and an overall quality rating.

    Args:
        spot_name: Name of the surf spot (e.g. 'trestles', 'blacks', 'pipeline').
                   Use list_surf_spots to see all available spots.
        hours_ahead: How many hours ahead to forecast (default 72, max 120).
    """
    spot = get_spot(spot_name)
    if not spot:
        available = ", ".join(SPOTS.keys())
        return f"Unknown spot '{spot_name}'. Available: {available}"

    hours_ahead = min(hours_ahead, 120)
    forecast_hours = list(range(0, hours_ahead + 1, 3))

    margin = 2.0
    lat_min = spot.lat - margin
    lat_max = spot.lat + margin
    lon_min = spot.lon - margin
    lon_max = spot.lon + margin

    wave_files, gfs_files = await asyncio.gather(
        download_wave_grib(lat_min, lat_max, lon_min, lon_max, forecast_hours),
        download_gfs_grib(lat_min, lat_max, lon_min, lon_max, forecast_hours),
    )

    if not wave_files:
        return "Failed to download wave data from NOAA. The model run may not be available yet — try again in 30 minutes."

    try:
        wave_ds = read_grib_files(wave_files)
    except ValueError as e:
        return f"Error reading wave GRIB data: {e}"

    gfs_ds = None
    if gfs_files:
        try:
            gfs_ds = read_grib_files(gfs_files)
        except ValueError:
            pass

    wave_series = extract_time_series(wave_ds, spot.lat, spot.lon)

    wind_series = {}
    if gfs_ds is not None:
        for rec in extract_time_series(gfs_ds, spot.lat, spot.lon):
            if "time" in rec:
                wind_series[rec["time"]] = rec

    conditions: list[dict] = []
    for wrec in wave_series:
        swell_ht = wrec.get("swh") or wrec.get("shts") or wrec.get("HTSGW", 0)
        swell_per = wrec.get("mwp") or wrec.get("perpw") or wrec.get("PERPW", 0)
        swell_dir = wrec.get("mwd") or wrec.get("dirpw") or wrec.get("DIRPW", 0)
        wind_wave_ht = wrec.get("shww") or wrec.get("wvhgt") or wrec.get("WVHGT")

        wind_u, wind_v = 0.0, 0.0
        wind_rec = wind_series.get(wrec.get("time", ""))
        if wind_rec:
            wind_u = wind_rec.get("u10", wind_rec.get("UGRD", 0))
            wind_v = wind_rec.get("v10", wind_rec.get("VGRD", 0))

        if swell_ht == 0 and swell_per == 0:
            continue

        cond = rate_conditions(
            spot, swell_ht, swell_per, swell_dir,
            wind_u, wind_v, wind_wave_ht,
        )
        cond.time = wrec.get("time", "")

        conditions.append({
            "time": cond.time,
            "swell_ht_ft": cond.swell_ht_ft,
            "swell_period_s": cond.swell_period_s,
            "swell_dir": cond.swell_dir_deg,
            "wind_wave_ht_ft": cond.wind_wave_ht_ft,
            "wind_mph": cond.wind_speed_mph,
            "wind_kts": cond.wind_speed_kts,
            "wind_dir": cond.wind_dir_deg,
            "wind_quality": cond.wind_quality,
            "swell_in_window": cond.swell_in_window,
            "rating": cond.rating,
            "score": cond.score,
            "summary": cond.summary,
        })

    if not conditions:
        return "No swell data found for this location and time range."

    header = (
        f"# Surf Forecast: {spot.name}\n"
        f"Location: {spot.lat}°N, {spot.lon}°W | {spot.exposure}\n"
        f"Swell window: {spot.swell_window_min}°-{spot.swell_window_max}° | "
        f"Ideal wind: {spot.ideal_wind_dir}°\n\n"
    )

    best = max(conditions, key=lambda c: c["score"])
    header += f"**Best window:** {best['time']} — {best['summary']}\n\n"

    lines = [header, "| Time | Swell | Period | Dir | Wind | Quality | Rating |",
             "|------|-------|--------|-----|------|---------|--------|"]
    for c in conditions:
        t = c["time"][11:16] if "T" in c["time"] else c["time"][:5]
        date_part = c["time"][:10] if len(c["time"]) >= 10 else ""
        lines.append(
            f"| {date_part} {t} | {c['swell_ht_ft']}ft | {c['swell_period_s']}s | "
            f"{c['swell_dir']}° | {c['wind_mph']}mph {c['wind_quality']} | "
            f"{'✓' if c['swell_in_window'] else '✗'} window | {c['rating']} ({c['score']}) |"
        )

    return "\n".join(lines)


@mcp.tool()
async def get_spot_check(spot_name: str) -> str:
    """Quick current conditions check for a spot — just the next 24 hours.

    Args:
        spot_name: Name of the surf spot.
    """
    return await get_surf_forecast(spot_name, hours_ahead=24)


@mcp.tool()
async def compare_spots(
    spot_names: list[str],
    hours_ahead: int = 24,
) -> str:
    """Compare conditions across multiple spots to find the best option.

    Args:
        spot_names: List of spot names to compare.
        hours_ahead: Hours ahead to look (default 24).
    """
    results = []
    for name in spot_names:
        spot = get_spot(name)
        if not spot:
            results.append({"name": name, "error": "Unknown spot"})
            continue

        forecast_hours = list(range(0, min(hours_ahead, 120) + 1, 3))
        margin = 2.0
        wave_files = await download_wave_grib(
            spot.lat - margin, spot.lat + margin,
            spot.lon - margin, spot.lon + margin,
            forecast_hours,
        )
        gfs_files = await download_gfs_grib(
            spot.lat - margin, spot.lat + margin,
            spot.lon - margin, spot.lon + margin,
            forecast_hours,
        )

        if not wave_files:
            results.append({"name": spot.name, "error": "No wave data"})
            continue

        try:
            wave_ds = read_grib_files(wave_files)
        except ValueError:
            results.append({"name": spot.name, "error": "Failed to parse"})
            continue

        gfs_ds = None
        if gfs_files:
            try:
                gfs_ds = read_grib_files(gfs_files)
            except ValueError:
                pass

        wave_series = extract_time_series(wave_ds, spot.lat, spot.lon)
        wind_series = {}
        if gfs_ds:
            for rec in extract_time_series(gfs_ds, spot.lat, spot.lon):
                if "time" in rec:
                    wind_series[rec["time"]] = rec

        best_score = 0
        best_cond = None
        for wrec in wave_series:
            swell_ht = wrec.get("swh") or wrec.get("shts") or wrec.get("HTSGW", 0)
            swell_per = wrec.get("mwp") or wrec.get("perpw") or wrec.get("PERPW", 0)
            swell_dir = wrec.get("mwd") or wrec.get("dirpw") or wrec.get("DIRPW", 0)
            wind_wave_ht = wrec.get("shww") or wrec.get("wvhgt") or wrec.get("WVHGT")

            wind_u, wind_v = 0.0, 0.0
            wind_rec = wind_series.get(wrec.get("time", ""))
            if wind_rec:
                wind_u = wind_rec.get("u10", wind_rec.get("UGRD", 0))
                wind_v = wind_rec.get("v10", wind_rec.get("VGRD", 0))

            cond = rate_conditions(
                spot, swell_ht, swell_per, swell_dir,
                wind_u, wind_v, wind_wave_ht,
            )
            cond.time = wrec.get("time", "")
            if cond.score > best_score:
                best_score = cond.score
                best_cond = cond

        if best_cond:
            results.append({
                "name": spot.name,
                "best_time": best_cond.time,
                "best_score": best_cond.score,
                "best_rating": best_cond.rating,
                "summary": best_cond.summary,
                "swell_ft": best_cond.swell_ht_ft,
                "period_s": best_cond.swell_period_s,
                "wind_mph": best_cond.wind_speed_mph,
                "wind_quality": best_cond.wind_quality,
            })

    results.sort(key=lambda r: r.get("best_score", 0), reverse=True)

    lines = [f"# Spot Comparison — Next {hours_ahead}h\n"]
    for i, r in enumerate(results, 1):
        if "error" in r:
            lines.append(f"{i}. **{r['name']}** — {r['error']}")
        else:
            lines.append(
                f"{i}. **{r['name']}** — {r['best_rating']} ({r['best_score']}/100)\n"
                f"   Best at {r['best_time']}: {r['summary']}\n"
                f"   {r['swell_ft']}ft @ {r['period_s']}s, "
                f"{r['wind_mph']}mph {r['wind_quality']}"
            )

    return "\n".join(lines)


@mcp.tool()
async def download_forecast(
    lat: float,
    lon: float,
    data_type: str = "both",
    hours_ahead: int = 72,
) -> str:
    """Download raw GRIB forecast data for any lat/lon point.

    Args:
        lat: Latitude (-90 to 90).
        lon: Longitude (-180 to 180).
        data_type: 'wave', 'atmospheric', or 'both'.
        hours_ahead: Forecast hours (max 120).
    """
    hours_ahead = min(hours_ahead, 120)
    forecast_hours = list(range(0, hours_ahead + 1, 3))
    margin = 1.5

    results = {}

    if data_type in ("wave", "both"):
        wave_files = await download_wave_grib(
            lat - margin, lat + margin,
            lon - margin, lon + margin,
            forecast_hours,
        )
        if wave_files:
            try:
                ds = read_grib_files(wave_files)
                results["wave"] = extract_time_series(ds, lat, lon)
            except ValueError as e:
                results["wave_error"] = str(e)

    if data_type in ("atmospheric", "both"):
        gfs_files = await download_gfs_grib(
            lat - margin, lat + margin,
            lon - margin, lon + margin,
            forecast_hours,
        )
        if gfs_files:
            try:
                ds = read_grib_files(gfs_files)
                series = extract_time_series(ds, lat, lon)
                for rec in series:
                    u = rec.pop("u10", rec.pop("UGRD", None))
                    v = rec.pop("v10", rec.pop("VGRD", None))
                    if u is not None and v is not None:
                        speed, direction = wind_from_uv(u, v)
                        rec["wind_speed_mph"] = mps_to_mph(speed)
                        rec["wind_speed_kts"] = mps_to_knots(speed)
                        rec["wind_dir_deg"] = direction
                    t = rec.get("t2m") or rec.get("TMP")
                    if t:
                        rec["temp_f"] = kelvin_to_f(t)
                results["atmospheric"] = series
            except ValueError as e:
                results["atmospheric_error"] = str(e)

    if not results:
        return "Failed to download data. NOAA servers may be updating — try again in 30 minutes."

    return json.dumps(results, indent=2, default=str)


@mcp.tool()
async def manage_cache(action: str = "status") -> str:
    """Manage the GRIB data cache.

    Args:
        action: 'status' to check cache size, 'clear' to remove files older than 24h,
                'clear_all' to remove everything.
    """
    if action == "clear":
        removed = clear_cache(older_than_hours=24)
        return f"Removed {removed} cached GRIB files older than 24 hours."
    elif action == "clear_all":
        removed = clear_cache(older_than_hours=0)
        return f"Removed {removed} cached GRIB files."
    else:
        files = list(CACHE_DIR.glob("*.grib2")) if CACHE_DIR.exists() else []
        total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
        return f"Cache: {len(files)} files, {total_mb:.1f} MB in {CACHE_DIR}"


XYGRIB_APP = Path("/Applications/XyGrib.app")
XYGRIB_BIN = XYGRIB_APP / "Contents" / "MacOS" / "XyGrib"


@mcp.tool()
async def open_xygrib(
    spot_name: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    hours_ahead: int = 72,
    data_type: str = "wave",
) -> str:
    """Launch the XyGrib desktop app with freshly downloaded GRIB data.

    Downloads forecast data for the given spot or coordinates, then opens
    XyGrib with the GRIB file loaded so you can see the visualization.

    Args:
        spot_name: Name of a surf spot (e.g. 'trestles'). Overrides lat/lon.
        lat: Latitude (if not using a spot name).
        lon: Longitude (if not using a spot name).
        hours_ahead: Forecast hours to download (default 72).
        data_type: 'wave', 'atmospheric', or 'both'.
    """
    if not XYGRIB_BIN.exists():
        return f"XyGrib not found at {XYGRIB_APP}. Build it from /Users/nfox/github/xygrib/ first."

    if spot_name:
        spot = get_spot(spot_name)
        if not spot:
            return f"Unknown spot '{spot_name}'. Use list_surf_spots to see available spots."
        lat, lon = spot.lat, spot.lon

    if lat is None or lon is None:
        return "Provide either a spot_name or lat/lon coordinates."

    margin = 3.0
    forecast_hours = list(range(0, min(hours_ahead, 120) + 1, 3))
    grib_files = []

    if data_type in ("wave", "both"):
        files = await download_wave_grib(
            lat - margin, lat + margin, lon - margin, lon + margin, forecast_hours
        )
        grib_files.extend(files)

    if data_type in ("atmospheric", "both"):
        files = await download_gfs_grib(
            lat - margin, lat + margin, lon - margin, lon + margin, forecast_hours
        )
        grib_files.extend(files)

    if not grib_files:
        return "Failed to download GRIB data."

    file_to_open = str(grib_files[0])
    subprocess.Popen(
        ["open", "-a", str(XYGRIB_APP), file_to_open],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    region = f"{lat}°N, {lon}°W" if lon < 0 else f"{lat}°N, {lon}°E"
    return (
        f"Launched XyGrib with {len(grib_files)} GRIB files for {region}.\n"
        f"Data type: {data_type}, forecast hours: 0-{forecast_hours[-1]}.\n"
        f"First file: {file_to_open}\n\n"
        f"To load additional files, use File > Open in XyGrib and browse:\n{CACHE_DIR}"
    )


def main():
    import signal
    import sys
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
