"""Tech research agent: lifecycle status for every technology the app declares."""
from typing import Any

from app.graph.state import AssessmentState
from app.research.sources import TechResearcher


def tech_research_agent(state: AssessmentState, researcher: TechResearcher) -> dict[str, Any]:
    techs = (state.get("application") or {}).get("technologies") or []
    seen: set[tuple[str, str | None]] = set()
    findings: list[dict[str, Any]] = []
    for tech in techs:
        name = (tech.get("name") or "").strip()
        version = (tech.get("version") or "").strip() or None
        key = (name.lower(), version)
        if not name or key in seen:
            continue
        seen.add(key)
        findings.append(researcher.lookup(name, version))
    eol = sum(f["status"] == "eol" for f in findings)
    unknown = sum(f["status"] == "unknown" for f in findings)
    return {
        "tech_findings": findings,
        "trace": [f"tech_research: checked {len(findings)} technologies ({eol} eol, {unknown} unknown)"],
    }
