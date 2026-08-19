"""Surf forecast analysis — swell scoring, spot matching, condition rating."""

import math
from dataclasses import dataclass

from .grib_reader import meters_to_feet, mps_to_mph, mps_to_knots, wind_from_uv
from .spots import SurfSpot


@dataclass
class SurfCondition:
    time: str
    swell_ht_ft: float
    swell_period_s: float
    swell_dir_deg: float
    wind_wave_ht_ft: float | None
    wind_speed_mph: float
    wind_speed_kts: float
    wind_dir_deg: float
    wind_quality: str
    swell_in_window: bool
    rating: str
    score: int  # 0-100
    summary: str


def rate_conditions(
    spot: SurfSpot,
    swell_ht_m: float,
    swell_period_s: float,
    swell_dir: float,
    wind_u: float,
    wind_v: float,
    wind_wave_ht_m: float | None = None,
) -> SurfCondition:
    """Rate surf conditions at a spot given raw model data."""
    wind_speed, wind_dir = wind_from_uv(wind_u, wind_v)
    wind_quality = spot.wind_quality(wind_dir)
    in_window = spot.swell_in_window(swell_dir)

    swell_ht_ft = meters_to_feet(swell_ht_m)
    wind_wave_ht_ft = meters_to_feet(wind_wave_ht_m) if wind_wave_ht_m else None

    score = _compute_score(
        swell_ht_ft, swell_period_s, in_window, wind_quality, wind_speed
    )
    rating = _score_to_rating(score)

    face_height = _estimate_face_height(swell_ht_ft, swell_period_s)
    summary = _build_summary(
        face_height, swell_period_s, swell_dir, wind_speed, wind_quality, rating
    )

    return SurfCondition(
        time="",
        swell_ht_ft=swell_ht_ft,
        swell_period_s=round(swell_period_s, 1),
        swell_dir_deg=round(swell_dir, 0),
        wind_wave_ht_ft=wind_wave_ht_ft,
        wind_speed_mph=mps_to_mph(wind_speed),
        wind_speed_kts=mps_to_knots(wind_speed),
        wind_dir_deg=round(wind_dir, 0),
        wind_quality=wind_quality,
        swell_in_window=in_window,
        rating=rating,
        score=score,
        summary=summary,
    )


def _compute_score(
    swell_ht_ft: float,
    period_s: float,
    in_window: bool,
    wind_quality: str,
    wind_speed_mps: float,
) -> int:
    score = 0.0

    # Swell size (0-35 pts) — sweet spot is 3-8ft, still good up to 15
    if swell_ht_ft < 1:
        score += 0
    elif swell_ht_ft < 2:
        score += 10
    elif swell_ht_ft < 4:
        score += 20
    elif swell_ht_ft < 8:
        score += 35
    elif swell_ht_ft < 12:
        score += 30
    elif swell_ht_ft < 15:
        score += 25
    else:
        score += 15

    # Period (0-25 pts) — longer period = more organized swell
    if period_s >= 16:
        score += 25
    elif period_s >= 13:
        score += 22
    elif period_s >= 10:
        score += 18
    elif period_s >= 8:
        score += 12
    elif period_s >= 6:
        score += 6
    else:
        score += 2

    # Swell direction (0-20 pts)
    score += 20 if in_window else 5

    # Wind quality (0-20 pts)
    wind_scores = {
        "offshore": 20,
        "cross-offshore": 15,
        "cross-shore": 10,
        "cross-onshore": 5,
        "onshore": 0,
    }
    score += wind_scores.get(wind_quality, 5)

    # Light wind bonus — glassy conditions
    if wind_speed_mps < 2:
        score += 5
    elif wind_speed_mps < 4:
        score += 3

    # Strong onshore penalty
    if wind_quality in ("onshore", "cross-onshore") and wind_speed_mps > 8:
        score -= 10

    return max(0, min(100, int(score)))


def _score_to_rating(score: int) -> str:
    if score >= 80:
        return "EPIC"
    elif score >= 65:
        return "GOOD"
    elif score >= 50:
        return "FAIR"
    elif score >= 35:
        return "POOR"
    else:
        return "FLAT/UNSURFABLE"


def _estimate_face_height(swell_ht_ft: float, period_s: float) -> str:
    """Rough face height estimate — period amplifies wave face."""
    multiplier = 1.0 + max(0, (period_s - 8)) * 0.05
    face = swell_ht_ft * multiplier

    if face < 1:
        return "flat"
    elif face < 2:
        return "ankle-knee"
    elif face < 3:
        return "knee-waist"
    elif face < 4:
        return "waist-chest"
    elif face < 5:
        return "chest-head"
    elif face < 7:
        return "head-overhead"
    elif face < 10:
        return "overhead-double overhead"
    elif face < 15:
        return "double-triple overhead"
    else:
        return "triple overhead+"


def _build_summary(
    face_height: str,
    period: float,
    swell_dir: float,
    wind_speed_mps: float,
    wind_quality: str,
    rating: str,
) -> str:
    compass = _deg_to_compass(swell_dir)
    wind_mph = mps_to_mph(wind_speed_mps)

    if face_height == "flat":
        return f"{rating} — Flat. {compass} swell @ {period:.0f}s, {wind_quality} winds {wind_mph:.0f}mph."

    return (
        f"{rating} — {face_height} faces. "
        f"{compass} swell @ {period:.0f}s, "
        f"{wind_quality} winds {wind_mph:.0f}mph."
    )


def _deg_to_compass(deg: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int((deg + 11.25) / 22.5) % 16
    return dirs[idx]
