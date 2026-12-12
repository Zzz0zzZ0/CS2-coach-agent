"""Recompute frozen paired intervals and descriptive deletion diagnostics."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean

from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]


def audit():
    cohort = json.loads((ROOT / "datasets/selections/ct_independent_cohort.json").read_bytes())
    data = ROOT / "datasets/evaluation"
    report = json.loads((data / "ct_independent_confirmation_report.json").read_bytes())
    acquired = json.loads((data / "ct_independent_acquisition_report.json").read_bytes())
    metadata = {r["match_id"]: r for r in cohort["primary"] + cohort["alternates"]}
    with (ROOT / "docs/paper/manuscript/figures/independent_confirmation_source_data.csv").open(
            encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    series = {r["series"]: r for r in report["per_series"]}
    if not (len(rows) == len(series) == len(report["per_series"]) == 12 and
            {r["series"] for r in rows} == set(series) == {r["match_id"] for r in acquired["files"]}):
        raise ValueError("confirmation series mismatch")
    teams = Counter()
    maps = Counter(r["map"] for r in rows)
    if len(maps) != 6 or set(maps.values()) != {2}:
        raise ValueError("expected two series per map")
    for row in rows:
        meta, saved = metadata[row["series"]], series[row["series"]]
        if (meta["selected_map"] != row["map"] or saved["map"] != row["map"]
                or str(meta["event_id"]) != row["event_id"] or len(set(meta["teams"])) != 2
                or any(float(row[k]) != saved[k] for k in ("graph_gru", "mlp_gru", "windows"))):
            raise ValueError(row["series"])
        row["teams"] = meta["teams"]
        teams.update(row["teams"])
        row["y"] = math.log(saved["graph_gru"]) - math.log(saved["mlp_gru"])
        if abs(row["y"] - float(row["log_ratio"])) > 1e-12:
            raise ValueError("log ratio mismatch")

    def estimate(subset, targets):
        groups = [[r["y"] for r in subset if r["map"] == m] for m in targets]
        return math.exp(mean(mean(g) for g in groups)) if all(groups) else None

    # Each pair's contribution to the variance of its mean is (y1-y2)^2 / 4.
    variances = {}
    for name in maps:
        a, b = [r["y"] for r in rows if r["map"] == name]
        variances[name] = (a - b) ** 2 / 4
    total = sum(variances.values())
    shares = {m: v / total for m, v in variances.items()}
    se = math.sqrt(total) / len(maps)
    df = 1 / sum(s ** 2 for s in shares.values())
    center = math.log(estimate(rows, maps))

    def interval(degrees):
        width = t.ppf(0.975, degrees) * se
        return [math.exp(center - width), math.exp(center + width)]

    pooled, welch = interval(6), interval(df)
    target = report["primary"]
    expected = [target["geometric_loss_ratio"], target["SE"], target["Welch_Satterthwaite_df"],
                *target["pooled_ratio_CI95"], *map(math.exp, target["heteroscedastic_log_CI95"])]
    actual = [math.exp(center), se, df, *pooled, *welch]
    if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-10)
               for a, b in zip(actual, expected, strict=True)):
        raise ValueError("frozen estimates differ")
    repeated = {k: n for k, n in teams.items() if n > 1}
    return dict(ratio=actual[0], se=se, pooled_df=6, pooled_ci=pooled, welch_df=df, welch_ci=welch,
                post_hoc=dict(variance_shares=shares, team_labels=len(teams), repeated_labels=repeated,
                               omit_map={m: estimate(rows, [k for k in maps if k != m]) for m in maps},
                               omit_repeated_team={
                                   k: estimate([r for r in rows if k not in r["teams"]], maps)
                                   for k in repeated}))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
