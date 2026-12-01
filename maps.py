"""Route map for the planned trip.

Free, keyless public services:
- OpenStreetMap data via the OSRM public routing server (router.project-osrm.org) for road paths.
- Nominatim (OpenStreetMap geocoding) only for a starting point we don't already know.
- Map tiles: CARTO light basemap through pydeck, which ships with Streamlit.
If a service is down, the map falls back to straight lines between the stops.
"""

import requests

from tools import NORTH_BUS_TO_CEBU, SOUTH_ALONG_THE_WAY, _origin_key

UA = {"User-Agent": "giya-simala-guide/1.0 (student project)"}

# (lat, lon), from OpenStreetMap / Nominatim
SHRINE = (9.97974, 123.59999)
TURNOFF = (9.97226, 123.62152)          # where the road to the shrine leaves the highway
SOUTH_TERMINAL = (10.29789, 123.89347)
NORTH_TERMINAL = (10.31096, 123.92082)

TOWNS = {
    "cebu city": (10.29349, 123.90182), "talamban": (10.37000, 123.91700), "lahug": (10.33300, 123.89900),
    "it park": (10.32950, 123.90560), "banilad": (10.34300, 123.91200), "mandaue": (10.33300, 123.93600),
    "colon": (10.29560, 123.90100), "mactan airport": (10.31034, 123.97931), "lapu-lapu": (10.31034, 123.97931),
    "talisay": (10.24302, 123.84882), "minglanilla": (10.24470, 123.79600), "naga": (10.20900, 123.75800),
    "san fernando": (10.16200, 123.70800), "carcar": (10.10556, 123.64067), "moalboal": (9.93722, 123.39219),
    "oslob": (9.52045, 123.43352), "danao": (10.51956, 124.02713), "bogo": (11.05127, 124.00351),
    "hagnaya": (11.10900, 123.95800), "san remigio": (11.08355, 123.93663), "daanbantayan": (11.25035, 123.99913),
    "maya port": (11.27700, 124.06500), "tabogon": (10.94100, 124.03000), "carmen": (10.58200, 124.02000),
    "sogod": (10.75000, 124.00000), "sibonga": (10.01738, 123.62047),
}

# leg kind -> (label, RGB colour)
KINDS = {
    "bus": ("Ceres bus", (217, 119, 87)),
    "transfer": ("Jeepney, taxi or Grab", (106, 155, 204)),
    "habal": ("Habal-habal", (120, 140, 93)),
    "car": ("By car", (20, 20, 19)),
}


def _geocode(place: str):
    """Look up an unknown starting point, limited to Cebu. Returns (lat, lon) or None."""
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=8, params={
            "q": f"{place}, Cebu", "format": "json", "limit": 1, "countrycodes": "ph",
            "viewbox": "123.2,11.4,124.2,9.4", "bounded": 1})
        hit = r.json()
        return (float(hit[0]["lat"]), float(hit[0]["lon"])) if hit else None
    except Exception:
        return None


def origin_coords(place: str):
    s = (place or "").strip().lower()
    for name, xy in TOWNS.items():
        if name in s:
            return xy
    return _geocode(place) if s else None


def road_path(a, b):
    """Road geometry a -> b as [[lon, lat], ...], with distance km and minutes. Straight line on failure."""
    try:
        url = f"https://router.project-osrm.org/route/v1/driving/{a[1]},{a[0]};{b[1]},{b[0]}"
        r = requests.get(url, params={"overview": "full", "geometries": "geojson"}, headers=UA, timeout=10)
        route = r.json()["routes"][0]
        return route["geometry"]["coordinates"], route["distance"] / 1000, route["duration"] / 60
    except Exception:
        return [[a[1], a[0]], [b[1], b[0]]], None, None


def plan_legs(start: str, mode: str):
    """The stops of the trip as legs: (kind, from_name, from_xy, to_name, to_xy). None if start is unknown."""
    here = origin_coords(start)
    if not here:
        return None
    name = (start or "Start").strip().title()
    if mode != "commute":
        return [("car", name, here, "Simala Shrine", SHRINE)]

    key = _origin_key(start) or ""
    s = (start or "").lower()
    legs = []
    if key in NORTH_BUS_TO_CEBU:
        legs += [("bus", name, here, "North Bus Terminal", NORTH_TERMINAL),
                 ("transfer", "North Bus Terminal", NORTH_TERMINAL, "South Bus Terminal", SOUTH_TERMINAL)]
        board, board_xy = "South Bus Terminal", SOUTH_TERMINAL
    elif any(t in s for t in SOUTH_ALONG_THE_WAY) or key in ("moalboal", "oslob"):
        board, board_xy = name, here           # flag the bus on the highway
    else:                                      # Cebu City, the airport, anywhere else in the metro
        if abs(here[0] - SOUTH_TERMINAL[0]) + abs(here[1] - SOUTH_TERMINAL[1]) > 0.01:
            legs.append(("transfer", name, here, "South Bus Terminal", SOUTH_TERMINAL))
        board, board_xy = "South Bus Terminal", SOUTH_TERMINAL
    legs += [("bus", board, board_xy, "Simala turnoff", TURNOFF),
             ("habal", "Simala turnoff", TURNOFF, "Simala Shrine", SHRINE)]
    return legs


def build_route(start: str, mode: str):
    """Legs with road paths, ready to draw. None if the start can't be placed on the map."""
    legs = plan_legs(start, mode)
    if not legs:
        return None
    out = []
    for kind, a_name, a, b_name, b in legs:
        path, km, mins = road_path(a, b)
        out.append({"kind": kind, "label": KINDS[kind][0], "color": list(KINDS[kind][1]),
                    "from": a_name, "to": b_name, "a": a, "b": b, "path": path, "km": km, "min": mins})
    return out
