"""Tools (functions) that Gemini can call. Docstrings and type hints are sent to the
model as the tool descriptions, so keep them clear."""

import datetime as dt
import math

import requests

SIMALA_LAT, SIMALA_LON = 9.979, 123.600

# Fares in PHP as (low, high) ranges; low = ordinary (non-aircon) bus, high = aircon bus.
# Sources and dates are in data/kb/02_getting_there.md. None = no published fare.
#
# Cebu South Bus Terminal -> Simala turnoff (Lindogon, Sibonga): no published Sibonga fare was found.
# Estimated between the published Carcar (PHP 79/95) and Argao (PHP 128/156) fares, plus the
# Sept 28, 2026 provincial adjustment (aircon PHP 2.10 -> 2.45 per km). Marked as an estimate.
SOUTH_BUS_FROM_CEBU = (95, 130)

FARES = {
    "cebu city": {
        "bus_one_way": SOUTH_BUS_FROM_CEBU,
        "grab_one_way_per_car": (1500, 2000),
        "van_round_trip": (3000, 4000),
        "tour_per_person": (550, 850),
        "bus_hours": "2 to 2.5",
    },
    "mactan airport": {
        "bus_one_way": None,
        "grab_one_way_per_car": (2000, 2500),
        "van_round_trip": (2500, 4500),
        "tour_per_person": None,
        "bus_hours": None,
    },
    # From other southern towns (older 2025 fares; ask the conductor)
    "moalboal": {"bus_one_way": (50, 70), "bus_hours": "0.75 to 1"},
    "oslob": {"bus_one_way": (60, 80), "bus_hours": "about 1"},
}

# Northern Cebu -> Cebu North Bus Terminal (Ceres). Then cross the city to the South Bus Terminal.
NORTH_BUS_TO_CEBU = {
    "daanbantayan": ((285, 350), "Sept 28, 2026 fares"),
    "maya port": ((258, 320), "July 2026 fares, 4 to 5 hours"),
    "hagnaya": ((209, 259), "July 2026 fares, about 3 hours"),
    "tabogon": ((163, 202), "July 2026 fares"),
    "bogo": (None, "no published fare, 3 to 4 hours"),
    "danao": (None, "no published fare"),
    "carmen": (None, "no published fare"),
    "sogod": (None, "no published fare"),
}
TERMINAL_TRANSFER = (14, 34)  # 1 to 2 jeepney rides (PHP 14 traditional / 17 modern minimum, Sept 28, 2026)

HABAL_ONE_WAY = (50, 50)  # highway turnoff to the shrine: PHP 50 per person (PHP 100 round trip), local rate
CAR_PARKING = 50
GRAB_SEATS = 4
VAN_SEATS = 12

ORIGIN_ALIASES = {
    "cebu": "cebu city", "talamban": "cebu city", "lahug": "cebu city", "colon": "cebu city",
    "it park": "cebu city", "banilad": "cebu city", "mandaue": "cebu city", "talisay": "cebu city",
    "minglanilla": "cebu city", "naga": "cebu city", "san fernando": "cebu city", "carcar": "cebu city",
    "consolacion": "cebu city", "liloan": "cebu city",
    "mactan": "mactan airport", "airport": "mactan airport", "lapu-lapu": "mactan airport",
    "lapu lapu": "mactan airport",
    "malapascua": "maya port", "maya": "maya port", "san remigio": "hagnaya", "bantayan": "hagnaya",
    "borbon": "tabogon", "catmon": "sogod", "compostela": "danao", "medellin": "daanbantayan",
}
SOUTH_ALONG_THE_WAY = ("talisay", "minglanilla", "naga", "san fernando", "carcar")


def _origin_key(starting_point: str) -> str | None:
    s = (starting_point or "").strip().lower()
    if s in FARES or s in NORTH_BUS_TO_CEBU:
        return s
    for key in list(NORTH_BUS_TO_CEBU) + list(FARES):
        if key in s:
            return key
    for alias, key in ORIGIN_ALIASES.items():
        if alias in s:
            return key
    return None


def _peso(lo: float, hi: float) -> str:
    return f"approx. PHP {round(lo):,} to {round(hi):,}"


def estimate_trip_cost(starting_point: str, travel_mode: str, group_size: int) -> dict:
    """Estimate the round-trip transport cost of a Simala Shrine visit.

    Args:
        starting_point: Where the group starts, e.g. "Cebu City", "Talamban", "Mactan Airport",
            "Moalboal" or "Oslob".
        travel_mode: One of "commute" (Ceres bus + habal-habal), "grab" (Grab or taxi),
            "private_van" (rented van with driver), "tour" (joiner day tour) or
            "private_car" (own car).
        group_size: Number of people in the group (1 or more).

    Returns:
        A dict with per-person and whole-group cost ranges in PHP and notes.
    """
    n = max(1, int(group_size or 1))
    key = _origin_key(starting_point)
    mode = (travel_mode or "commute").strip().lower().replace(" ", "_").replace("-", "_")
    if mode in ("bus", "public", "public_transport"):
        mode = "commute"
    if mode in ("taxi", "grab_or_taxi"):
        mode = "grab"
    if mode in ("van",):
        mode = "private_van"
    if mode in ("car", "own_car", "drive"):
        mode = "private_car"

    if key is None:
        return {
            "status": "unknown_origin",
            "message": f"No fare data for '{starting_point}'. Known starting points: Cebu City (and towns from "
                       "Talisay to Carcar), Mactan Airport, Moalboal, Oslob, and northern towns such as Danao, "
                       "Bogo, Tabogon, Hagnaya, Maya and Daanbantayan.",
        }
    notes = ["Bus fares: low = ordinary bus, high = aircon bus. Fares changed on Sept 28, 2026; "
             "confirm at the terminal window and bring extra cash."]
    habal = ("Habal-habal from the highway turnoff to the shrine: PHP 50 per person each way "
             "(PHP 100 round trip), max 2 riders per motorcycle.")

    if key in NORTH_BUS_TO_CEBU:  # northern Cebu: north bus + cross-city transfer + south bus + habal
        north, north_note = NORTH_BUS_TO_CEBU[key]
        if mode != "commute":
            f = FARES["cebu city"]
            notes.append(f"Prices below start from Cebu City; add your trip from {key.title()} to the city.")
        else:
            one_lo = (north or (0, 0))[0] + TERMINAL_TRANSFER[0] + SOUTH_BUS_FROM_CEBU[0] + HABAL_ONE_WAY[0]
            one_hi = (north or (0, 0))[1] + TERMINAL_TRANSFER[1] + SOUTH_BUS_FROM_CEBU[1] + HABAL_ONE_WAY[1]
            per_lo, per_hi = one_lo * 2, one_hi * 2
            notes += [
                f"1. Ceres bus from {key.title()} to Cebu North Bus Terminal"
                + (f": approx. PHP {north[0]} to {north[1]} ({north_note})." if north
                   else f" ({north_note}; ask at the terminal window, NOT included in the total)."),
                "2. Cross the city to Cebu South Bus Terminal by jeepney (PHP 14 to 17 minimum fare, "
                "1 to 2 rides) or taxi/Grab (shared per car).",
                "3. Ceres bus south to the Simala turnoff in Sibonga: approx. PHP 95 (ordinary) to 130 "
                "(aircon), estimated.",
                "4. " + habal,
                "Leave very early; this is a long day trip. Consider staying overnight in Cebu City.",
            ]
            extra = "" if north else f", PLUS the bus fare between {key.title()} and Cebu City (not published)"
            return {"status": "ok", "starting_point": key.title(), "travel_mode": "commute", "group_size": n,
                    "round_trip_per_person": _peso(per_lo, per_hi) + extra,
                    "round_trip_whole_group": _peso(per_lo * n, per_hi * n) + extra, "notes": notes}
    else:
        f = FARES[key]

    if mode == "commute":
        if not f.get("bus_one_way"):
            return {"status": "not_available",
                    "message": f"No direct bus from {key.title()}. Take a taxi or Grab to Cebu South Bus Terminal "
                               "first, then the Ceres bus south (approx. PHP 95 to 130) and a habal-habal "
                               "(PHP 50)."}
        lo = (f["bus_one_way"][0] + HABAL_ONE_WAY[0]) * 2
        hi = (f["bus_one_way"][1] + HABAL_ONE_WAY[1]) * 2
        if key == "cebu city":
            notes.append("Ceres bus from Cebu South Bus Terminal to the Simala turnoff: approx. PHP 95 (ordinary) "
                         "to 130 (aircon) one way, estimated. From towns along the way (Talisay to Carcar), board "
                         "the same southbound bus on the highway; the fare is lower.")
        else:
            notes.append(f"Ceres bus from {key.title()} toward Cebu City; get off at the Simala turnoff in Sibonga.")
        notes.append(habal)
        if f.get("bus_hours"):
            notes.append(f"Bus ride is about {f['bus_hours']} hours one way.")
        per_lo, per_hi, grp_lo, grp_hi = lo, hi, lo * n, hi * n
    elif mode == "grab":
        cars = math.ceil(n / GRAB_SEATS)
        g = f.get("grab_one_way_per_car") or FARES["cebu city"]["grab_one_way_per_car"]
        grp_lo, grp_hi = g[0] * 2 * cars, g[1] * 2 * cars
        per_lo, per_hi = grp_lo / n, grp_hi / n
        notes.append(f"Needs {cars} car(s) at up to {GRAB_SEATS} passengers each. "
                     "Return rides from Sibonga are hard to book, so arrange the trip back in advance.")
    elif mode == "private_van":
        vans = math.ceil(n / VAN_SEATS)
        v = f.get("van_round_trip") or FARES["cebu city"]["van_round_trip"]
        grp_lo, grp_hi = v[0] * vans, v[1] * vans
        per_lo, per_hi = grp_lo / n, grp_hi / n
        notes.append(f"Needs {vans} van(s) at up to about {VAN_SEATS} passengers each.")
    elif mode == "tour":
        t = f.get("tour_per_person") or FARES["cebu city"]["tour_per_person"]
        per_lo, per_hi = t
        grp_lo, grp_hi = t[0] * n, t[1] * n
        notes.append("Joiner day tour, usually with pickup in Cebu City.")
    elif mode == "private_car":
        per_lo = per_hi = CAR_PARKING / n
        grp_lo = grp_hi = CAR_PARKING
        notes.append("Only parking (approx. PHP 50 per car) is counted. Fuel and tolls are not included.")
    else:
        return {"status": "unknown_mode",
                "message": "travel_mode must be commute, grab, private_van, tour or private_car."}

    notes.append("Optional: candles about PHP 35 each; entrance is free.")
    return {
        "status": "ok",
        "starting_point": key.title(),
        "travel_mode": mode,
        "group_size": n,
        "round_trip_per_person": _peso(per_lo, per_hi),
        "round_trip_whole_group": _peso(grp_lo, grp_hi),
        "notes": notes,
    }


def _easter(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def check_crowd_level(visit_date: str) -> dict:
    """Estimate how crowded Simala Shrine will be on a date, using known busy days.

    Args:
        visit_date: The visit date in YYYY-MM-DD format, e.g. "2026-12-13".

    Returns:
        A dict with the crowd level (low, moderate, high or very high), the reasons,
        and a tip for when to arrive.
    """
    try:
        d = dt.date.fromisoformat(visit_date.strip())
    except (ValueError, AttributeError):
        return {"status": "error", "message": "Please give the date as YYYY-MM-DD."}

    score, reasons = 0, []
    weekday = d.strftime("%A")
    easter = _easter(d.year)
    palm_sunday = easter - dt.timedelta(days=7)

    if palm_sunday <= d <= easter:
        score = max(score, 4)
        reasons.append(f"Holy Week ({palm_sunday:%b %d} to {easter:%b %d}) has the longest lines of the year")
    if d.month == 9 and d.day == 8:
        score = max(score, 4)
        reasons.append("September 8 is the Feast of the Nativity of Mary, the busiest day of the year")
    if d.day == 13:
        score = max(score, 3)
        reasons.append("the 13th of every month is a Marian day with extra masses and big crowds")
    if weekday == "Sunday":
        score = max(score, 3)
        reasons.append("Sundays are among the busiest days")
    if weekday == "Saturday":
        score = max(score, 2)
        reasons.append("Saturdays are busier than weekdays")
        if d.day <= 7:
            score = max(score, 2)
            reasons.append("it is the first Saturday of the month")
    if d.month in (5, 12):
        score = max(score, 2) if score < 2 else score
        reasons.append("May (Flores de Mayo) and December (Simbang Gabi season) are busier months")
    if not reasons:
        if weekday in ("Tuesday", "Wednesday", "Thursday"):
            reasons.append(f"{weekday} is one of the quietest days")
        else:
            score = 1
            reasons.append(f"{weekday} is a regular weekday")

    level = ["low", "low to moderate", "moderate", "high", "very high"][score]
    tip = ("Arrive when the gates open at 8:00 AM and leave Cebu City by about 5:30 AM."
           if score >= 2 else "Weekday mornings around 8 to 10 AM are the most peaceful.")
    today = dt.date.today()
    result = {
        "status": "ok",
        "date": d.isoformat(),
        "weekday": weekday,
        "crowd_level": level,
        "reasons": reasons,
        "tip": tip,
    }
    if d < today:
        result["note"] = "This date is in the past."
    return result


WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 80: "rain showers", 81: "rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail",
}


def get_weather_forecast(visit_date: str) -> dict:
    """Get the weather forecast for Simala Shrine (Sibonga, Cebu) on a date within the next 16 days.

    Args:
        visit_date: The visit date in YYYY-MM-DD format.

    Returns:
        A dict with the forecast summary, temperature range in Celsius and chance of rain,
        or a message if the date is outside the forecast range.
    """
    try:
        d = dt.date.fromisoformat(visit_date.strip())
    except (ValueError, AttributeError):
        return {"status": "error", "message": "Please give the date as YYYY-MM-DD."}
    today = dt.date.today()
    if d < today or d > today + dt.timedelta(days=15):
        return {"status": "out_of_range",
                "message": "Forecasts are only available for today up to 15 days ahead. "
                           "Check PAGASA closer to the trip."}
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": SIMALA_LAT, "longitude": SIMALA_LON, "timezone": "Asia/Manila",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "start_date": d.isoformat(), "end_date": d.isoformat(),
            },
            timeout=20,
        )
        r.raise_for_status()
        daily = r.json()["daily"]
    except Exception as exc:
        return {"status": "error", "message": f"Weather service unavailable ({type(exc).__name__})."}
    code = daily["weather_code"][0]
    rain = daily["precipitation_probability_max"][0]
    return {
        "status": "ok",
        "date": d.isoformat(),
        "summary": WEATHER_CODES.get(code, "mixed weather"),
        "temperature_c": f"{daily['temperature_2m_min'][0]:.0f} to {daily['temperature_2m_max'][0]:.0f}",
        "chance_of_rain_percent": rain,
        "advice": "Bring an umbrella." if (rain or 0) >= 40 else "Bring sun protection and water.",
        "source": "Open-Meteo",
    }


TOOLS = [estimate_trip_cost, check_crowd_level, get_weather_forecast]


# ---------- tool router ----------
# The course API sometimes drops the model's tool requests, so the app also detects obvious
# tool needs itself and runs those tools before calling the model (the model can still ask for more).
import re  # noqa: E402

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
WEEKDAY_WORDS = {  # English, Tagalog/Cebuano
    "monday": 0, "lunes": 0, "tuesday": 1, "martes": 1, "wednesday": 2, "miyerkules": 2, "miyerkoles": 2,
    "thursday": 3, "huwebes": 3, "friday": 4, "biyernes": 4, "byernes": 4, "saturday": 5, "sabado": 5,
    "sunday": 6, "linggo": 6, "domingo": 6,
}
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
COST_WORDS = r"\b(cost|how much|fare|fares|budget|price|expensive|cheap|pamasahe|pila|magkano|gasto|bayad|plete)\b"
CROWD_WORDS = r"\b(crowd|crowded|busy|best (day|time)|when (should|to) (i |we )?(go|visit)|daghan|dami|matao|siksikan|plan my trip|itinerary)\b"
WEATHER_WORDS = r"\b(weather|rain|raining|ulan|init|panahon|forecast|umbrella|hot|plan my trip|itinerary|checklist)\b"
MODE_WORDS = [("grab", r"\b(grab|taxi)\b"), ("private_van", r"\bvan\b"), ("tour", r"\btour\b"),
              ("private_car", r"\b(own car|our car|my car|drive|driving|private car)\b"),
              ("commute", r"\b(bus|commut\w*|ceres|habal)\b")]


def resolve_date(text: str, today: dt.date, default: str | None = None) -> str | None:
    """Find a visit date in free text: 2026-12-13, today, tomorrow, (this/next) Sunday, Dec 13, the 13th."""
    t = text.lower()
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return m.group(0)
    if re.search(r"\b(today|karon|ngayon)\b", t):
        return today.isoformat()
    if re.search(r"\b(tomorrow|ugma|bukas)\b", t):
        return (today + dt.timedelta(days=1)).isoformat()
    for word, wd in WEEKDAY_WORDS.items():
        if re.search(rf"\b{word}\b", t):
            days = (wd - today.weekday()) % 7
            if re.search(rf"\bnext (week )?{word}\b", t):
                days = days + 7 if days else 7
            return (today + dt.timedelta(days=days)).isoformat()
    # "may" is left out on purpose: it is also a common English/Tagalog word ("may 2 kids").
    m = re.search(r"\b(jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})\b", t) or \
        re.search(r"\b(\d{1,2})\s+(jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", t)
    if m:
        a, b = m.groups()
        month, day = (MONTHS[a], int(b)) if a in MONTHS else (MONTHS[b], int(a))
        try:
            d = dt.date(today.year, month, day)
            return (d if d >= today else dt.date(today.year + 1, month, day)).isoformat()
        except ValueError:
            pass
    m = re.search(r"\bthe (\d{1,2})(st|nd|rd|th)\b", t)
    if m:
        day = int(m.group(1))
        for add in range(0, 3):
            y, mo = divmod(today.month - 1 + add, 12)
            try:
                d = dt.date(today.year + y, mo + 1, day)
            except ValueError:
                continue
            if d >= today:
                return d.isoformat()
    return default


def plan_tools(text: str, trip_form: dict, today: dt.date) -> list[tuple[str, dict]]:
    """Decide which tools obviously apply to a message, with their arguments."""
    t = text.lower()
    calls: list[tuple[str, dict]] = []
    visit = resolve_date(t, today, trip_form.get("visit date"))

    if re.search(COST_WORDS, t) or "plan my trip" in t or "itinerary" in t:
        origin = trip_form.get("starting point", "Cebu City")
        for alias in list(NORTH_BUS_TO_CEBU) + list(FARES) + list(ORIGIN_ALIASES):
            if re.search(rf"\b{re.escape(alias)}\b", t):
                origin = alias.title()
                break
        mode = next((m for m, pat in MODE_WORDS if re.search(pat, t)), trip_form.get("travel mode", "commute"))
        m = re.search(r"\b(\d{1,2})\s*(people|persons|pax|of us|kami|ka tawo|katao|tao)\b", t) or \
            re.search(r"\bwe(?:'re| are)\s+(\d{1,2})\b", t)
        size = int(m.group(1)) if m else int(trip_form.get("group size", 1))
        calls.append(("estimate_trip_cost", {"starting_point": origin, "travel_mode": mode, "group_size": size}))
    if visit and (re.search(CROWD_WORDS, t) or (re.search(COST_WORDS, t) and resolve_date(t, today))):
        calls.append(("check_crowd_level", {"visit_date": visit}))
    if visit and re.search(WEATHER_WORDS, t):
        d = dt.date.fromisoformat(visit)
        if today <= d <= today + dt.timedelta(days=15):
            calls.append(("get_weather_forecast", {"visit_date": visit}))
    return calls
