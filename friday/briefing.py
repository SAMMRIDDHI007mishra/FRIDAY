"""Daily briefing: weather, calendar, tasks and reminders gathered into one answer."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import httpx
from dateutil.rrule import rrulestr

from friday.tasks.manager import TaskManager, format_local_time

logger = logging.getLogger(__name__)

_MAX_ICS_BYTES = 8 * 1024 * 1024
_WEATHER_WORDS = (
    ((0,), "clear"), ((1, 2), "partly cloudy"), ((3,), "overcast"), ((45, 48), "foggy"),
    ((51, 53, 55, 56, 57), "drizzle"), ((61, 63, 65, 66, 67, 80, 81, 82), "rain"),
    ((71, 73, 75, 77, 85, 86), "snow"), ((95, 96, 99), "thunderstorms"),
)  # fmt: skip


@dataclass(frozen=True)
class CalendarEvent:
    title: str
    start: str
    end: str
    all_day: bool
    location: str = ""


class SourceError(RuntimeError):
    """A weather/calendar problem that is safe to show to the user."""


def _parse_ics_time(params: str, value: str) -> tuple[datetime, bool]:
    local = datetime.now().astimezone().tzinfo
    if "VALUE=DATE" in params.upper().split(";") or len(value) == 8:
        return datetime.strptime(value[:8], "%Y%m%d").replace(tzinfo=local), True
    if value.endswith("Z"):
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc), False
    naive = datetime.strptime(value[:15], "%Y%m%dT%H%M%S")
    zone_name = re.search(r'TZID="?([^;":]+)"?', params, re.IGNORECASE)
    if zone_name:
        try:
            return naive.replace(tzinfo=ZoneInfo(zone_name.group(1))), False
        except (KeyError, ValueError, OSError):
            logger.debug("Unknown calendar time zone; assuming local time.")
    return naive.astimezone(), False


def _parse_duration(value: str) -> timedelta:
    m = re.fullmatch(r"\+?P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", value)
    if not m:
        return timedelta()
    weeks, days, hours, minutes, seconds = (int(g or 0) for g in m.groups())
    return timedelta(weeks=weeks, days=days, hours=hours, minutes=minutes, seconds=seconds)


def parse_ics(text: str, start: datetime, end: datetime) -> list[CalendarEvent]:
    """Return events overlapping [start, end), expanding recurring ones. Bad entries are skipped."""
    lines = re.sub(r"\r?\n[ \t]", "", text).splitlines()
    raw_events: list[dict[str, list[tuple[str, str]]]] = []
    current: dict[str, list[tuple[str, str]]] | None = None
    nested = 0
    for line in lines:
        upper = line.strip().upper()
        if upper == "BEGIN:VEVENT":
            current, nested = {}, 0
        elif upper == "END:VEVENT" and current is not None:
            raw_events.append(current)
            current = None
        elif current is not None:
            if upper.startswith("BEGIN:"):
                nested += 1
            elif upper.startswith("END:"):
                nested -= 1
            elif nested == 0 and (m := re.match(r'([A-Za-z\-]+)((?:;[^=;:]+=(?:"[^"]*"|[^;:]*))*):(.*)', line)):
                current.setdefault(m.group(1).upper(), []).append((m.group(2), m.group(3).strip()))

    def first(ev: dict, key: str) -> str:
        return ev[key][0][1] if key in ev else ""

    def unescape(value: str) -> str:
        return re.sub(r"\\([,;\\])", r"\1", re.sub(r"\\[nN]", " ", value)).strip()

    # An edited occurrence of a series replaces the generated one at its original time.
    moved: set[tuple[str, datetime]] = set()
    for ev in raw_events:
        if "RECURRENCE-ID" in ev:
            try:
                moved.add((first(ev, "UID"), _parse_ics_time(*ev["RECURRENCE-ID"][0])[0].astimezone(timezone.utc)))
            except ValueError:
                continue

    out: list[tuple[datetime, CalendarEvent]] = []
    for ev in raw_events:
        try:
            if "DTSTART" not in ev or first(ev, "STATUS").upper() == "CANCELLED":
                continue
            begins, all_day = _parse_ics_time(*ev["DTSTART"][0])
            if "DTEND" in ev:
                length = _parse_ics_time(*ev["DTEND"][0])[0] - begins
            elif "DURATION" in ev:
                length = _parse_duration(first(ev, "DURATION"))
            else:
                length = timedelta(days=1) if all_day else timedelta()

            starts = [begins]
            if "RRULE" in ev and "RECURRENCE-ID" not in ev:
                # Expand in the event's own wall-clock time so daylight-saving changes keep "9am" at 9am.
                rule = first(ev, "RRULE")
                zone = begins.tzinfo
                until = re.search(r"UNTIL=(\d{8}(?:T\d{6})?)(Z?)", rule)
                if until:
                    limit = datetime.strptime(until.group(1), "%Y%m%dT%H%M%S" if "T" in until.group(1) else "%Y%m%d")
                    if until.group(2):
                        limit = limit.replace(tzinfo=timezone.utc).astimezone(zone).replace(tzinfo=None)
                    rule = rule.replace(until.group(0), f"UNTIL={limit:%Y%m%dT%H%M%S}")
                naive_from = (start - length).astimezone(zone).replace(tzinfo=None)
                naive_to = end.astimezone(zone).replace(tzinfo=None)
                series = rrulestr(rule, dtstart=begins.replace(tzinfo=None))
                skipped = {
                    _parse_ics_time(params, v)[0].astimezone(timezone.utc)
                    for params, joined in ev.get("EXDATE", [])
                    for v in joined.split(",")
                }
                uid = first(ev, "UID")
                starts = []
                for naive in series.xafter(naive_from, count=500, inc=True):
                    if naive >= naive_to:
                        break
                    moment = naive.replace(tzinfo=zone)
                    as_utc = moment.astimezone(timezone.utc)
                    if as_utc not in skipped and (uid, as_utc) not in moved:
                        starts.append(moment)
            for moment in starts:
                finish = moment + length
                if moment < end and (finish > start or (finish == moment and moment >= start)):
                    local_start = moment.astimezone()
                    out.append(
                        (
                            local_start,
                            CalendarEvent(
                                title=unescape(first(ev, "SUMMARY")) or "(no title)",
                                start=local_start.isoformat(),
                                end=finish.astimezone().isoformat(),
                                all_day=all_day,
                                location=unescape(first(ev, "LOCATION")),
                            ),
                        )
                    )
        except (ValueError, OverflowError, TypeError) as exc:
            logger.debug("Skipped unreadable calendar entry: %s", exc)
    out.sort(key=lambda item: (item[0], item[1].title))
    return [event for _, event in out[:200]]


class BriefingService:
    """Fetches and caches external sources, and decides when the scheduled briefing is due."""

    def __init__(
        self,
        settings: Callable[[], dict[str, Any]],
        tasks: TaskManager,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._tasks = tasks
        self._transport = transport
        self._cache: dict[tuple[str, str], tuple[float, Any]] = {}
        self._cache_lock = threading.Lock()

    def _cached(self, kind: str, key: str, ttl: float, load: Callable[[], Any]) -> Any:
        with self._cache_lock:
            hit = self._cache.get((kind, key))
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1]
        value = load()
        with self._cache_lock:
            self._cache = {k: v for k, v in self._cache.items() if k[0] != kind}
            self._cache[(kind, key)] = (time.monotonic(), value)
        return value

    # --- Weather (Open-Meteo, no account needed; only the configured city is sent) ---

    def weather(self) -> dict[str, Any] | None:
        city = str(self._settings().get("city") or "").strip()
        return self._cached("weather", city.lower(), 1800, lambda: self._fetch_weather(city)) if city else None

    def _fetch_weather(self, city: str) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=6.0, transport=self._transport) as client:
                places = client.get(
                    "https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}
                ).raise_for_status().json().get("results")
                if not places:
                    raise SourceError(f"Could not find a city called '{city}'.")
                data = client.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": places[0]["latitude"],
                        "longitude": places[0]["longitude"],
                        "current": "temperature_2m,apparent_temperature,weather_code",
                        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                        "forecast_days": 1,
                        "timezone": "auto",
                    },
                ).raise_for_status().json()
            now, day = data["current"], data["daily"]
            code = int(now["weather_code"])
            return {
                "city": places[0]["name"],
                "temperature_c": round(now["temperature_2m"]),
                "feels_like_c": round(now["apparent_temperature"]),
                "high_c": round(day["temperature_2m_max"][0]),
                "low_c": round(day["temperature_2m_min"][0]),
                "rain_chance": day["precipitation_probability_max"][0],
                "condition": next((word for codes, word in _WEATHER_WORDS if code in codes), "mixed"),
            }
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            logger.info("Weather lookup failed: %s", type(exc).__name__)
            raise SourceError("Weather is unavailable right now.") from None

    # --- Calendar (any private iCal link: Google, Outlook, Apple) ---

    def events(self, day: date | None = None, days: int = 1) -> list[CalendarEvent]:
        url = str(self._settings().get("calendar_url") or "").strip()
        if not url:
            return []
        text = self._cached("calendar", url, 600, lambda: self._fetch_calendar(url))
        first_day = day or datetime.now().date()
        start = datetime(first_day.year, first_day.month, first_day.day).astimezone()
        last = first_day + timedelta(days=max(1, min(days, 60)))
        return parse_ics(text, start, datetime(last.year, last.month, last.day).astimezone())

    def _fetch_calendar(self, url: str) -> str:
        from friday.tools.os_tools import _is_public_https_url

        # The link itself is a secret, so it never appears in errors or logs.
        try:
            with httpx.Client(timeout=8.0, transport=self._transport) as client:
                for _ in range(4):
                    if self._transport is None and not _is_public_https_url(url)[0]:
                        raise SourceError("The calendar link must be a public https address.")
                    with client.stream("GET", url) as resp:
                        if resp.is_redirect:
                            url = urljoin(url, resp.headers.get("location", ""))
                            continue
                        resp.raise_for_status()
                        body = bytearray()
                        for part in resp.iter_bytes():
                            body.extend(part)
                            if len(body) > _MAX_ICS_BYTES:
                                raise SourceError("The calendar is too large to read.")
                    text = body.decode("utf-8", errors="replace")
                    if "BEGIN:VCALENDAR" not in text[:2000]:
                        raise SourceError("That link did not return a calendar. Use the private iCal (.ics) address.")
                    return text
        except httpx.HTTPError as exc:
            logger.info("Calendar fetch failed: %s", type(exc).__name__)
        raise SourceError("Your calendar could not be reached.")

    # --- Briefing ---

    def build(self) -> dict[str, Any]:
        """Collect everything; a failing source becomes a note, never an error."""
        notes: list[str] = []

        def attempt(load: Callable[[], Any], default: Any) -> Any:
            try:
                return load()
            except SourceError as exc:
                notes.append(str(exc))
                return default

        with ThreadPoolExecutor(max_workers=2) as pool:
            weather_job = pool.submit(attempt, self.weather, None)
            events_job = pool.submit(attempt, self.events, [])
            weather, events = weather_job.result(), events_job.result()

        summary = self._tasks.daily_summary()
        settings = self._settings()
        hour = datetime.now().hour
        part_of_day = "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"
        overdue_ids = {t.id for t in summary["overdue"]}
        return {
            "greeting": f"Good {part_of_day}, {settings.get('user_name', '')}".rstrip(", "),
            "date": datetime.now().date().isoformat(),
            "weather": weather,
            "events": [asdict(e) for e in events],
            "overdue": [asdict(t) for t in summary["overdue"]],
            "due_soon": [asdict(t) for t in summary["due_soon"] if t.id not in overdue_ids],
            "reminders": [asdict(r) for r in summary["reminders"][:5]],
            "pending_count": summary["pending_count"],
            "notes": notes,
            "has_city": bool(settings.get("city")),
            "has_calendar": bool(settings.get("calendar_url")),
        }

    @staticmethod
    def as_text(b: dict[str, Any]) -> str:
        """Plain sentences that read well aloud and in chat."""
        lines = [f"{b['greeting']}."]
        if w := b["weather"]:
            rain = f", with a {w['rain_chance']}% chance of rain" if w["rain_chance"] else ""
            lines.append(
                f"It's {w['temperature_c']}°C and {w['condition']} in {w['city']}, "
                f"between {w['low_c']} and {w['high_c']} today{rain}."
            )
        if b["events"]:
            items = [
                e["title"] if e["all_day"] else f"{e['title']} at {datetime.fromisoformat(e['start']):%I:%M %p}".replace(" 0", " ")
                for e in b["events"][:6]
            ]
            lines.append(f"On your calendar: {'; '.join(items)}.")
        elif b["has_calendar"] and not any("calendar" in n.lower() for n in b["notes"]):
            lines.append("Your calendar is clear today.")
        if b["overdue"]:
            lines.append(f"Overdue: {'; '.join(t['title'] for t in b['overdue'][:4])}.")
        if b["due_soon"]:
            due = [f"{t['title']} ({format_local_time(t['due_at'])})" for t in b["due_soon"][:4]]
            lines.append(f"Due soon: {'; '.join(due)}.")
        if not b["overdue"] and not b["due_soon"]:
            lines.append("Nothing is due in the next two days.")
        return "\n".join([*lines, *b["notes"]])

    def is_due(self, last_sent: str, now: datetime | None = None) -> bool:
        """True once per day, from the chosen time until two hours later."""
        chosen = str(self._settings().get("briefing_time") or "")
        moment = now or datetime.now()
        if not chosen or last_sent == moment.date().isoformat():
            return False
        hour, minute = map(int, chosen.split(":"))
        target = moment.replace(hour=hour, minute=minute, second=0, microsecond=0)
        return target <= moment < target + timedelta(hours=2)
