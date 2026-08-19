"""Surf spot definitions with swell windows and ideal conditions.

Each spot has:
- lat/lon for data lookup
- swell_window: (min_deg, max_deg) — swell directions that reach the spot
- ideal_wind_dir: offshore wind direction in degrees
- exposure: general description
"""

from dataclasses import dataclass


@dataclass
class SurfSpot:
    name: str
    lat: float
    lon: float
    swell_window_min: float
    swell_window_max: float
    ideal_wind_dir: float
    exposure: str
    region: str

    def swell_in_window(self, direction_deg: float) -> bool:
        d = direction_deg % 360
        lo = self.swell_window_min % 360
        hi = self.swell_window_max % 360
        if lo <= hi:
            return lo <= d <= hi
        return d >= lo or d <= hi

    def wind_quality(self, wind_dir_deg: float) -> str:
        diff = abs((wind_dir_deg - self.ideal_wind_dir + 180) % 360 - 180)
        if diff <= 30:
            return "offshore"
        elif diff <= 60:
            return "cross-offshore"
        elif diff <= 90:
            return "cross-shore"
        elif diff <= 120:
            return "cross-onshore"
        else:
            return "onshore"


SPOTS: dict[str, SurfSpot] = {
    # --- Southern California ---
    "trestles": SurfSpot(
        name="Trestles (Lowers)",
        lat=33.38, lon=-117.59,
        swell_window_min=180, swell_window_max=290,
        ideal_wind_dir=45, exposure="South-facing cobblestone point",
        region="socal",
    ),
    "blacks": SurfSpot(
        name="Blacks Beach",
        lat=32.88, lon=-117.25,
        swell_window_min=250, swell_window_max=330,
        ideal_wind_dir=70, exposure="West-facing beach break under cliffs",
        region="socal",
    ),
    "cardiff_reef": SurfSpot(
        name="Cardiff Reef",
        lat=33.02, lon=-117.29,
        swell_window_min=240, swell_window_max=310,
        ideal_wind_dir=60, exposure="West-facing reef break",
        region="socal",
    ),
    "swamis": SurfSpot(
        name="Swami's",
        lat=33.03, lon=-117.30,
        swell_window_min=240, swell_window_max=320,
        ideal_wind_dir=60, exposure="West-facing reef/point break",
        region="socal",
    ),
    "oceanside": SurfSpot(
        name="Oceanside Pier",
        lat=33.19, lon=-117.39,
        swell_window_min=220, swell_window_max=310,
        ideal_wind_dir=60, exposure="West-facing beach/pier break",
        region="socal",
    ),
    "huntington": SurfSpot(
        name="Huntington Beach Pier",
        lat=33.65, lon=-118.00,
        swell_window_min=190, swell_window_max=280,
        ideal_wind_dir=30, exposure="South/west-facing beach break",
        region="socal",
    ),
    "the_wedge": SurfSpot(
        name="The Wedge",
        lat=33.59, lon=-117.88,
        swell_window_min=170, swell_window_max=220,
        ideal_wind_dir=350, exposure="South-facing shore break, backwash wedge",
        region="socal",
    ),
    "rincon": SurfSpot(
        name="Rincon",
        lat=34.37, lon=-119.48,
        swell_window_min=230, swell_window_max=300,
        ideal_wind_dir=0, exposure="West-facing cobblestone point",
        region="socal",
    ),
    "malibu": SurfSpot(
        name="Malibu (First Point)",
        lat=34.03, lon=-118.68,
        swell_window_min=190, swell_window_max=260,
        ideal_wind_dir=0, exposure="South-facing point break",
        region="socal",
    ),
    "el_porto": SurfSpot(
        name="El Porto",
        lat=33.89, lon=-118.42,
        swell_window_min=220, swell_window_max=300,
        ideal_wind_dir=45, exposure="West-facing beach break",
        region="socal",
    ),
    "county_line": SurfSpot(
        name="County Line",
        lat=34.05, lon=-118.96,
        swell_window_min=210, swell_window_max=280,
        ideal_wind_dir=10, exposure="South/west-facing point break",
        region="socal",
    ),
    "san_onofre": SurfSpot(
        name="San Onofre",
        lat=33.37, lon=-117.57,
        swell_window_min=190, swell_window_max=280,
        ideal_wind_dir=45, exposure="South-facing cobblestone point, longboard wave",
        region="socal",
    ),
    "windansea": SurfSpot(
        name="Windansea",
        lat=32.83, lon=-117.28,
        swell_window_min=240, swell_window_max=320,
        ideal_wind_dir=70, exposure="West-facing reef break",
        region="socal",
    ),
    # --- Central California ---
    "steamer_lane": SurfSpot(
        name="Steamer Lane",
        lat=36.95, lon=-122.02,
        swell_window_min=250, swell_window_max=330,
        ideal_wind_dir=45, exposure="West-facing point/reef break",
        region="central_cal",
    ),
    "morro_bay": SurfSpot(
        name="Morro Bay",
        lat=35.37, lon=-120.87,
        swell_window_min=260, swell_window_max=330,
        ideal_wind_dir=60, exposure="West-facing beach break",
        region="central_cal",
    ),
    # --- Northern California ---
    "ocean_beach_sf": SurfSpot(
        name="Ocean Beach SF",
        lat=37.76, lon=-122.51,
        swell_window_min=260, swell_window_max=330,
        ideal_wind_dir=90, exposure="West-facing powerful beach break",
        region="norcal",
    ),
    "mavs": SurfSpot(
        name="Mavericks",
        lat=37.49, lon=-122.50,
        swell_window_min=280, swell_window_max=330,
        ideal_wind_dir=70, exposure="West-facing big wave reef",
        region="norcal",
    ),
    # --- Hawaii ---
    "pipeline": SurfSpot(
        name="Pipeline / Backdoor",
        lat=21.66, lon=-158.05,
        swell_window_min=300, swell_window_max=360,
        ideal_wind_dir=180, exposure="North-facing reef break",
        region="hawaii",
    ),
    "sunset": SurfSpot(
        name="Sunset Beach",
        lat=21.68, lon=-158.04,
        swell_window_min=300, swell_window_max=350,
        ideal_wind_dir=170, exposure="North-facing reef break",
        region="hawaii",
    ),
    "waimea": SurfSpot(
        name="Waimea Bay",
        lat=21.64, lon=-158.07,
        swell_window_min=310, swell_window_max=350,
        ideal_wind_dir=180, exposure="North-facing big wave break",
        region="hawaii",
    ),
}


def list_spots(region: str | None = None) -> list[SurfSpot]:
    if region:
        return [s for s in SPOTS.values() if s.region == region]
    return list(SPOTS.values())


def get_spot(name: str) -> SurfSpot | None:
    key = name.lower().replace(" ", "_").replace("'", "")
    if key in SPOTS:
        return SPOTS[key]
    for k, s in SPOTS.items():
        if name.lower() in s.name.lower() or name.lower() in k:
            return s
    return None
