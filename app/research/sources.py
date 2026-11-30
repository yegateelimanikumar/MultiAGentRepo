"""Technology lifecycle research against trusted sources (endoflife.date).

`TechResearcher.lookup` never raises: any failure degrades to the bundled
offline catalog, and failing that to status "unknown" with an explanatory note.
Only URLs whose prefix is in `settings.trusted_sources` are ever requested.
"""
import re
import threading
import time
from datetime import date, timedelta
from typing import Any, Callable

import httpx

from app.config import Settings

APPROACHING_EOL_DAYS = 180
CACHE_TTL_SECONDS = 6 * 3600
HTTP_TIMEOUT_SECONDS = 10.0
CATALOG_SOURCE = "bundled-catalog"
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*$")

ALIASES: dict[str, str] = {
    ".net": "dotnet", "dotnet core": "dotnet", ".net core": "dotnet", "asp.net core": "dotnet",
    "aspnetcore": "dotnet", "net": "dotnet",
    "node": "nodejs", "node.js": "nodejs", "nodejs": "nodejs",
    "postgres": "postgresql", "postgresql": "postgresql",
    "python": "python", "cpython": "python",
    "react": "react", "reactjs": "react", "react.js": "react",
    "angular": "angular", "angularjs": "angularjs",
    "java": "eclipse-temurin", "jdk": "eclipse-temurin", "openjdk": "eclipse-temurin",
    "sql server": "mssqlserver", "mssql": "mssqlserver", "microsoft sql server": "mssqlserver",
    "redis": "redis", "kubernetes": "kubernetes", "k8s": "kubernetes", "ubuntu": "ubuntu",
    "windows server": "windows-server", "spring boot": "spring-boot", "springboot": "spring-boot",
    "django": "django", "php": "php", "go": "go", "golang": "go", "ruby": "ruby",
    "nginx": "nginx", "mysql": "mysql",
}


def _c(cycle: str, eol: str | bool, latest: str) -> dict[str, Any]:
    return {"cycle": cycle, "eol": eol, "latest": latest}


# Newest cycle first, mirroring the endoflife.date API ordering.
OFFLINE_CATALOG: dict[str, list[dict[str, Any]]] = {
    "dotnet": [_c("10.0", "2028-11-14", "10.0.0"), _c("9.0", "2026-11-10", "9.0.11"),
               _c("8.0", "2026-11-10", "8.0.22"), _c("7.0", "2024-05-14", "7.0.20"),
               _c("6.0", "2024-11-12", "6.0.36")],
    "nodejs": [_c("24", "2028-04-30", "24.11.1"), _c("22", "2027-04-30", "22.21.1"),
               _c("20", "2026-04-30", "20.19.6"), _c("18", "2025-04-30", "18.20.8"),
               _c("16", "2023-09-11", "16.20.2")],
    "python": [_c("3.14", "2030-10-31", "3.14.0"), _c("3.13", "2029-10-31", "3.13.9"),
               _c("3.12", "2028-10-31", "3.12.12"), _c("3.11", "2027-10-31", "3.11.14"),
               _c("3.10", "2026-10-31", "3.10.19"), _c("3.9", "2025-10-31", "3.9.25"),
               _c("3.8", "2024-10-07", "3.8.20")],
    "postgresql": [_c("17", "2029-11-08", "17.7"), _c("16", "2028-11-09", "16.11"),
                   _c("15", "2027-11-11", "15.15"), _c("14", "2026-11-12", "14.20"),
                   _c("13", "2025-11-13", "13.23"), _c("12", "2024-11-21", "12.22")],
    "react": [_c("19", False, "19.2.0"), _c("18", "2024-12-05", "18.3.1"), _c("17", True, "17.0.2")],
    "angular": [_c("20", "2026-11-28", "20.3.0"), _c("19", "2026-05-19", "19.2.15"),
                _c("18", "2025-11-21", "18.2.14"), _c("17", "2025-05-15", "17.3.12"),
                _c("16", "2024-11-08", "16.2.12"), _c("15", "2024-05-18", "15.2.10")],
}


def normalize_product(name: str) -> str:
    key = name.strip().lower()
    return ALIASES.get(key) or re.sub(r"[\s_]+", "-", key)


def _candidates(version: str) -> list[str]:
    v = version.strip().lower().lstrip("v")
    parts = v.split(".")
    out = [v, ".".join(parts[:2]), parts[0]]
    return list(dict.fromkeys(p for p in out if p))


class TechResearcher:
    def __init__(self, settings: Settings, http_client: httpx.Client | None = None,
                 base_url: str | None = None):
        self.settings = settings
        self._http = http_client or httpx.Client(timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False)
        self.base_url = (base_url or next(
            (s for s in settings.trusted_sources if "endoflife.date" in s),
            settings.trusted_sources[0] if settings.trusted_sources else "")).rstrip("/")
        self._cache: dict[str, tuple[float, list[dict[str, Any]], str]] = {}
        self._lock = threading.Lock()
        self._today: Callable[[], date] = date.today
        self._clock: Callable[[], float] = time.monotonic

    # ------------------------------------------------------------ public
    def lookup(self, name: str, version: str | None) -> dict[str, Any]:
        finding: dict[str, Any] = {"name": name, "version": version, "status": "unknown",
                                   "latest_version": None, "eol_date": None, "source": None, "note": None}
        try:
            product = normalize_product(name)
            cycles, source, note = self._cycles(product)
            finding["source"] = source
            if not cycles:
                finding["note"] = note or f"no lifecycle data for '{product}'"
                return finding
            finding["latest_version"] = cycles[0].get("latest")
            if not version:
                finding["note"] = _join(note, "version not specified")
                return finding
            cycle = self._match(cycles, version)
            if cycle is None:
                finding["note"] = _join(note, f"version {version} not found in {product} release cycles")
                return finding
            status, eol_date = self._status(cycle.get("eol"))
            finding.update(status=status, eol_date=eol_date,
                           note=_join(note, f"cycle {cycle.get('cycle')}, latest patch {cycle.get('latest')}"))
            return finding
        except Exception as exc:  # noqa: BLE001 - lookup must never raise
            finding["note"] = f"lookup failed: {type(exc).__name__}"
            return finding

    def is_trusted(self, url: str) -> bool:
        return any(url.startswith(p.rstrip("/") + "/") for p in self.settings.trusted_sources)

    # ----------------------------------------------------------- helpers
    def _cycles(self, product: str) -> tuple[list[dict[str, Any]], str | None, str | None]:
        """Returns (cycles, source, note). Online first, offline catalog as fallback."""
        if self.settings.tech_research_offline:
            return self._offline(product, "offline mode")
        with self._lock:
            hit = self._cache.get(product)
        if hit and hit[0] > self._clock():
            return hit[1], hit[2], None
        if not _SLUG_RE.match(product):
            return self._offline(product, f"invalid product name '{product}'")
        url = f"{self.base_url}/{product}.json"
        if not self.is_trusted(url):
            return self._offline(product, "source not in trusted allow-list; refused")
        try:
            resp = self._http.get(url, timeout=HTTP_TIMEOUT_SECONDS)
            resp.raise_for_status()
            cycles = [c for c in resp.json() if isinstance(c, dict) and "cycle" in c]
        except Exception as exc:  # noqa: BLE001
            return self._offline(product, f"live lookup failed ({type(exc).__name__})")
        with self._lock:
            self._cache[product] = (self._clock() + CACHE_TTL_SECONDS, cycles, url)
        return cycles, url, None

    @staticmethod
    def _offline(product: str, reason: str) -> tuple[list[dict[str, Any]], str | None, str | None]:
        cycles = OFFLINE_CATALOG.get(product, [])
        if cycles:
            return cycles, CATALOG_SOURCE, f"{reason}; offline catalog"
        return [], None, f"{reason}; '{product}' not in offline catalog"

    @staticmethod
    def _match(cycles: list[dict[str, Any]], version: str) -> dict[str, Any] | None:
        by_cycle = {str(c["cycle"]).lower(): c for c in cycles}
        return next((by_cycle[k] for k in _candidates(version) if k in by_cycle), None)

    def _status(self, eol: Any) -> tuple[str, str | None]:
        if eol is True:
            return "eol", None
        if eol is False or eol is None:
            return "supported", None
        eol_date = date.fromisoformat(str(eol)[:10])
        today = self._today()
        if eol_date <= today:
            return "eol", eol_date.isoformat()
        if eol_date <= today + timedelta(days=APPROACHING_EOL_DAYS):
            return "approaching_eol", eol_date.isoformat()
        return "supported", eol_date.isoformat()


def _join(*parts: str | None) -> str:
    return "; ".join(p for p in parts if p)
