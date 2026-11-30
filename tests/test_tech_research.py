from datetime import date

import httpx
import pytest

from app.config import Settings
from app.graph.agents.tech_research import tech_research_agent
from app.research.sources import TechResearcher, normalize_product
from app.schemas import TechFinding

TODAY = date(2026, 1, 15)
NODE_CYCLES = [
    {"cycle": "22", "eol": "2027-04-30", "latest": "22.12.0", "lts": True},
    {"cycle": "20", "eol": "2026-04-30", "latest": "20.18.1", "lts": True},
    {"cycle": "18", "eol": "2025-04-30", "latest": "18.20.5", "lts": True},
]
DOTNET_CYCLES = [
    {"cycle": "9.0", "eol": "2026-05-12", "latest": "9.0.1"},
    {"cycle": "8.0", "eol": "2026-11-10", "latest": "8.0.12"},
    {"cycle": "3.1", "eol": True, "latest": "3.1.32"},
]


def make(handler=None, offline=False, **kw):
    calls = []

    def default(request: httpx.Request):
        calls.append(str(request.url))
        product = request.url.path.rsplit("/", 1)[-1].removesuffix(".json")
        data = {"nodejs": NODE_CYCLES, "dotnet": DOTNET_CYCLES}.get(product)
        return httpx.Response(200, json=data) if data else httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler or default))
    r = TechResearcher(Settings(tech_research_offline=offline), http_client=client, **kw)
    r._today = lambda: TODAY
    return r, calls


def test_exact_and_major_matching():
    r, calls = make()
    exact = r.lookup("dotnet", "8.0")
    assert exact["status"] == "supported" and exact["eol_date"] == "2026-11-10"
    assert exact["source"] == "https://endoflife.date/api/dotnet.json"
    patch = r.lookup("dotnet", "8.0.4")  # major.minor fallback
    assert patch["eol_date"] == "2026-11-10"
    major = r.lookup("nodejs", "v22.3.1")  # major fallback
    assert major["status"] == "supported" and major["latest_version"] == "22.12.0"
    assert len(calls) == 2  # cached per product
    TechFinding(**exact)  # matches the public contract


@pytest.mark.parametrize("name,version,status", [
    ("nodejs", "18", "eol"),              # date in the past
    ("nodejs", "20", "approaching_eol"),  # within 180 days
    ("nodejs", "22", "supported"),
    ("dotnet", "3.1", "eol"),             # eol: true
    ("dotnet", "9.0", "approaching_eol"),
    ("dotnet", "1.0", "unknown"),         # no such cycle
    ("dotnet", None, "unknown"),          # no version
])
def test_status(name, version, status):
    r, _ = make()
    assert r.lookup(name, version)["status"] == status


def test_alias_normalisation():
    assert normalize_product(".NET") == "dotnet"
    assert normalize_product("ASP.NET Core") == "dotnet"
    assert normalize_product("Node.js") == "nodejs"
    assert normalize_product("postgres") == "postgresql"
    assert normalize_product("Java") == "eclipse-temurin"
    assert normalize_product("Spring Boot") == "spring-boot"
    r, calls = make()
    assert r.lookup("Node.js", "20")["status"] == "approaching_eol"
    assert calls == ["https://endoflife.date/api/nodejs.json"]


def test_untrusted_base_url_is_refused():
    r, calls = make(base_url="https://evil.example.com/api")
    f = r.lookup("nodejs", "18")
    assert calls == []
    assert f["source"] == "bundled-catalog" and "refused" in f["note"]
    assert not r.is_trusted("https://endoflife.date.evil.com/x.json")


def test_http_failure_falls_back_to_offline_catalog():
    def boom(request):
        raise httpx.ConnectError("down")
    r, _ = make(handler=boom)
    f = r.lookup("python", "3.8.10")
    assert f["status"] == "eol" and f["source"] == "bundled-catalog"
    assert "offline catalog" in f["note"]
    missing = r.lookup("cobol", "85")
    assert missing["status"] == "unknown" and missing["note"]


def test_offline_mode_makes_no_http_calls():
    r, calls = make(offline=True)
    assert r.lookup("postgresql", "13")["status"] == "eol"
    assert r.lookup("react", "19")["status"] == "supported"
    assert calls == []


def test_lookup_never_raises_on_bad_payload():
    r, _ = make(handler=lambda req: httpx.Response(200, json=[{"cycle": "1", "eol": "not-a-date"}]))
    f = r.lookup("redis", "1")
    assert f["status"] == "unknown" and "lookup failed" in f["note"]


def test_agent_output_shape():
    r, _ = make()
    state = {"application": {"technologies": [
        {"name": "nodejs", "version": "18", "component": "web"},
        {"name": "nodejs", "version": "18", "component": "api"},  # duplicate
        {"name": "dotnet", "version": "8.0", "component": "api"},
        {"name": "mystery-db", "version": None, "component": "db"},
    ]}}
    out = tech_research_agent(state, r)
    assert set(out) == {"tech_findings", "trace"}
    assert len(out["tech_findings"]) == 3
    for f in out["tech_findings"]:
        TechFinding(**f)
    assert out["trace"] == ["tech_research: checked 3 technologies (1 eol, 1 unknown)"]
    assert tech_research_agent({"application": {}}, r)["tech_findings"] == []
