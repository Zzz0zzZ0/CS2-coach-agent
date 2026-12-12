"""Read-only manuscript traceability and series-level sensitivity checks."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/paper"
MS = PAPER / "manuscript"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def citation_errors(bib, manuscripts, sources):
    """Each cited work must be evidence for the paragraph that cites it."""
    errors = []
    bindings = re.findall(r"^% \[source:(E\d+)\]\n@\w+\{([^,]+),", bib, re.M)
    evidence = {key: eid for eid, key in bindings}
    if len(evidence) != len(bindings) or set(evidence) != set(re.findall(r"^@\w+\{([^,]+),", bib, re.M)):
        errors.append("bibliography source tags")
    dois = [s["identifiers"]["doi"].strip().casefold() for s in sources]
    for doi, count in Counter(dois).items():
        if doi and count > 1:
            errors.append(f"duplicate DOI: {doi}")
    for name, text in manuscripts.items():
        for number, line in enumerate(text.splitlines(), 1):
            body, _, comment = line.partition("% [claim:")
            ids = set(re.findall(r"\bE\d+\b", comment))
            for group in re.findall(r"\\cite\{([^}]+)\}", body):
                for key in group.split(","):
                    if evidence.get(key.strip()) not in ids:
                        errors.append(f"{name}:{number} citation evidence: {key}")
    return errors


def development_checks():
    """Describe the complete development grid without treating fits as independent."""
    root = ROOT / "datasets/evaluation"
    runs = json.loads((root / "ct_reconstruction_development_report.json").read_bytes())["model_selection"]
    folds = {r["fold"] for r in runs}
    params = {}
    for row in runs:
        key, n = row["condition"], row["parameter_count"]
        if params.setdefault(key, n) != n:
            raise ValueError(f"parameter count varies for {key}")
    seeds = (0, 1, 42)
    g4 = {f for f in folds if f.startswith("G4__")}
    if (len(folds), len(g4), len(params)) != (15, 6, 6) or Counter(
            (r["fold"], r["condition"], r["seed"]) for r in runs
    ) != Counter((f, k, s) for f in folds for k in params for s in seeds):
        raise ValueError("incomplete model grid")
    models = json.loads((root / "ct_context_dominance_report.json").read_bytes())["models"]
    rows = [r for r in models if r["task"] == "G4" and r["variant"] == "graph_gru+context"]
    if Counter((r["fold"], r["seed"]) for r in rows) != Counter((f, s) for f in g4 for s in seeds):
        raise ValueError("incomplete centroid grid")
    shares = [r["centroid_separation_shares"] for r in rows]
    values = [r["equipment"] for r in shares]
    return dict(parameters=params, equipment_range=[min(values), max(values)],
                equipment_mean=mean(values), fits=len(rows),
                equipment_largest=sum(v > max(r["score"], r["utility"], r["state"])
                                      for v, r in zip(values, shares)))


def audit():
    claims = table(PAPER / "claims.csv")
    sources = json.loads((PAPER / "source_manifest.json").read_text(encoding="utf-8"))["sources"]
    ids = {r["evidence_id"] for r in sources}
    registry = {r["claim_id"]: r for r in claims}
    errors, seen, citations = [], [], set()
    if len(registry) != len(claims) or len(ids) != len(sources):
        errors.append("duplicate registry key")
    manuscripts = {name: (MS / name).read_text(encoding="utf-8")
                   for name in ("main.tex", "supplement.tex")}
    bibliography = (MS / "references.bib").read_text(encoding="utf-8")
    errors.extend(citation_errors(bibliography, manuscripts, sources))
    for file, tex in manuscripts.items():
        for keys in re.findall(r"\\cite\{([^}]+)\}", tex):
            citations.update(keys.split(","))
        for line in tex.splitlines():
            if "[claim:" not in line:
                continue
            prefix, tag = line.split("[claim:", 1)
            key, refs = tag.strip().rstrip("]").split("] [evidence:")
            seen.append(key)
            row = registry.get(key, {})
            # The historical registry includes the TeX comment delimiter.
            digest = hashlib.sha256(prefix.strip().encode()).hexdigest()
            if (file != row.get("section") or digest != row.get("claim_text_sha256")
                    or set(refs.split(",")) != set(row.get("evidence_ids", "").split(";"))
                    or not set(refs.split(",")) <= ids):
                errors.append(key)
    if Counter(seen) != Counter(registry.keys()):
        errors.append("claim coverage")
    bib = re.findall(r"^@\w+\{([^,]+),", bibliography, re.M)
    if Counter(bib) != Counter(citations):
        errors.append("bibliography coverage")
    pinned = 0
    for entry in sources:
        loc = entry["locator"]
        match = re.search(r"sha256=([0-9a-f]{64})", loc)
        if match:
            pinned += 1
            path = ROOT / loc.split(";")[0]
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != match[1]:
                errors.append(entry["evidence_id"])
    rows = table(MS / "figures/independent_confirmation_source_data.csv")
    dev = {r["series"] for r in table(MS / "figures/series_data.csv") if r["task"] == "G3"}
    target = {r["series"] for r in rows}
    if len(dev) != 9 or len(target) != 12 or dev & target:
        errors.append("series split")
    maps = Counter(r["map"] for r in rows)
    if len(maps) != 6 or set(maps.values()) != {2}:
        errors.append("map counts")
    for r in rows:
        ratio = float(r["graph_gru"]) / float(r["mlp_gru"])
        if not math.isclose(ratio, float(r["graph_MLP_ratio"]), rel_tol=1e-10):
            errors.append(r["series"])
        r["log"] = math.log(ratio)

    def estimate(group):
        return math.exp(mean(r["log"] for r in group))

    # Descriptive only. Each event deletion retains equal weight across maps.
    events = Counter(r["event_id"] for r in rows)
    omitted = {}
    for event in sorted(events):
        groups = [[r for r in rows if r["event_id"] != event and r["map"] == name] for name in maps]
        omitted[event] = math.exp(mean(mean(r["log"] for r in g) for g in groups)) if all(groups) else None
    return dict(errors=errors, development=development_checks(),
                claims=len(seen), sources=len(ids), pinned=pinned, references=len(bib),
                development_series=len(dev), confirmation_series=len(target), overlap=sorted(dev & target),
                windows=sum(int(r["windows"]) for r in rows), events=events, ratio=estimate(rows),
                graph_lower=sum(r["log"] < 0 for r in rows), omit_event=omitted,
                by_map={m: estimate([r for r in rows if r["map"] == m]) for m in maps})


if __name__ == "__main__":
    report = audit()
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["errors"]))
