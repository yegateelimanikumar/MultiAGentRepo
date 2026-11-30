"""Deterministic, offline "LLM" used for tests, demos and air-gapped runs.

It scores a rubric by token overlap between each level description and the
application evidence. The semantic matcher calls `match()` directly when present.
"""
import re
from typing import Any

from app.graph.agents.evidence_paths import evidence_sources
from app.llm.base import LLMError

STOPWORDS = frozenset("""
a an and are as at be been but by for from has have in into is it its of on or
that the their there these this to was were will with without all any some no not
only per via than then so such can may should must does do using use used very
""".split())
EOL_WORDS = ("unsupported", "outdated", "end-of-life", "end of life", "eol", "deprecated", "obsolete", "legacy")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
_SENTENCE = re.compile(r"[^.;\n]+(?:[.;]|$)")


def tokens(text: str) -> set[str]:
    out = set()
    for tok in _TOKEN.findall(text.lower()):
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        out.add(tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok)
    return out


def _best_snippet(text: str, wanted: set[str]) -> str:
    """Return an exact substring of `text`: whole value if short, else the best sentence."""
    if len(text) <= 160:
        return text.strip()
    sentences = [s.strip() for s in _SENTENCE.findall(text) if s.strip()]
    return max(sentences, key=lambda s: len(tokens(s) & wanted), default=text[:160].strip())


class HeuristicLLM:
    name = "heuristic"

    def complete_json(self, system: str, user: str, schema_hint: dict[str, Any]) -> dict[str, Any]:
        raise LLMError("heuristic provider only supports structured matching via match()")

    def match(self, attribute: dict, application: dict, tech_findings: list) -> dict[str, Any]:
        rubric = sorted(attribute.get("rubric") or [], key=lambda lvl: lvl["score"])
        if not rubric:
            raise LLMError("heuristic: attribute has no rubric")
        sources = [(path, text, tokens(text)) for path, text in evidence_sources(application)]
        evidence_tokens = set().union(*(t for _, _, t in sources)) if sources else set()

        def overlap(level: dict) -> float:
            lt = tokens(level.get("description", "")) | tokens(level.get("label") or "")
            return len(lt & evidence_tokens) / len(lt) if lt else 0.0

        scored = [(overlap(lvl), lvl) for lvl in rubric]
        # Highest overlap wins; ties resolve to the more conservative (lower) score.
        ranked = sorted(scored, key=lambda x: (-x[0], x[1]["score"]))
        best_overlap, chosen = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        confidence = round(min(0.9, max(0.3, 0.4 + (best_overlap - second) * 1.5)), 3)
        notes = [f"best token overlap {best_overlap:.2f} vs runner-up {second:.2f}"]

        eol = [f for f in tech_findings or [] if f.get("status") == "eol"]
        if eol:
            eol_levels = [lvl for lvl in rubric if any(w in lvl.get("description", "").lower() for w in EOL_WORDS)]
            if eol_levels:
                target = eol_levels[0]  # lowest rubric score mentioning EOL/unsupported
                if target["score"] < chosen["score"]:
                    chosen = target
            else:
                idx = rubric.index(chosen)
                chosen = rubric[max(0, idx - 1)]
            notes.append(f"penalised for end-of-life technology: {', '.join(f['name'] for f in eol)}")

        level_tokens = tokens(chosen.get("description", "")) | tokens(chosen.get("label") or "")
        hits = sorted(((len(t & level_tokens), path, text) for path, text, t in sources if t & level_tokens),
                      key=lambda x: -x[0])[:3]
        evidence = [{"source": path, "snippet": _best_snippet(text, level_tokens)} for _, path, text in hits]

        label = chosen.get("label") or f"Level {chosen['score']}"
        rationale = (f"Matched rubric level '{label}' (score {chosen['score']}): {chosen.get('description', '')}. "
                     f"Evidence: {len(evidence)} supporting snippet(s); " + "; ".join(notes) + ".")
        return {
            "score": chosen["score"],
            "matched_level": label,
            "rationale": rationale,
            "confidence": confidence,
            "evidence": evidence,
            "remediation_actions": remediation_actions(rubric, chosen, tech_findings or []),
        }


def remediation_actions(rubric: list[dict], chosen: dict, findings: list[dict]) -> list[str]:
    actions = []
    for f in findings:
        name = f.get("name", "component")
        current = f" {f['version']}" if f.get("version") else ""
        status = f.get("status")
        if status in ("eol", "approaching_eol"):
            target = f" to {f['latest_version']}" if f.get("latest_version") else " to a supported version"
            when = f" (EOL {f['eol_date']})" if f.get("eol_date") else ""
            actions.append(f"Upgrade {name}{current}{target}{when}")
        elif status == "unknown":
            actions.append(f"Confirm vendor support status for {name}{current}")
    top = rubric[-1]
    if chosen["score"] < top["score"]:
        label = top.get("label") or f"score {top['score']}"
        actions.append(f"Close gap to '{label}' (score {top['score']}): {top.get('description', '')}")
    return actions
