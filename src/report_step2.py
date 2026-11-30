"""Step 2 report - label normalization and target derivation.

Outputs
  results/step2_label_mapping.csv    raw label -> canonical label / step / flag
  results/step2_attack_steps.json    the adopted ATTACK_STEPS mapping
  results/step2_findings.md          narrative summary
"""
from __future__ import annotations

import json

import pandas as pd

import config
import labels as L


def main() -> None:
    profile = json.loads(
        (config.RESULTS_DIR / "step1_raw_profile.json").read_text(encoding="utf-8")
    )

    # ---- raw label counts over the full 46.7M rows, both partitions --------
    raw_counts: dict[str, int] = {}
    for p in profile["files"].values():
        for lbl, n in p["attack_name_counts"].items():
            raw_counts[lbl] = raw_counts.get(lbl, 0) + n

    rep = L.normalization_report(raw_counts)
    mapping_df = pd.DataFrame(rep["rows"]).sort_values("n_records", ascending=False)
    mapping_df.to_csv(config.RESULTS_DIR / "step2_label_mapping.csv", index=False)

    # ---- assert exactly 34 canonical classes ------------------------------
    L.assert_canonical(rep["canonical_counts"])

    # ---- verify the derived targets against the supplied columns ----------
    # step1_label_crosstab.csv enumerates every (name, step, flag) combination
    # that occurs, so checking it covers all 46,686,579 rows.
    cross = pd.read_csv(config.RESULTS_DIR / "step1_label_crosstab.csv")
    mism_step, mism_flag, checked = [], [], 0
    for r in cross.itertuples():
        canon = L.normalize_label(r.attack_name)
        n = int(getattr(r, "train", 0)) + int(getattr(r, "test", 0))
        checked += n
        if L.attack_step_of(canon) != r.attack_step:
            mism_step.append((r.attack_name, r.attack_step, L.attack_step_of(canon), n))
        if L.attack_flag_of(canon) != int(r.attack_flag):
            mism_flag.append((r.attack_name, r.attack_flag, L.attack_flag_of(canon), n))

    # ---- adopted mapping as a standalone artefact -------------------------
    (config.RESULTS_DIR / "step2_attack_steps.json").write_text(
        json.dumps(
            {
                "source": "derived from the supplied attack_step column; verified 1:1 "
                          "and identical in both partitions over 46,686,579 rows",
                "step_order": L.STEP_ORDER,
                "n_classes": L.N_CANONICAL_CLASSES,
                "attack_steps": L.ATTACK_STEPS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---- findings ---------------------------------------------------------
    counts = pd.Series(rep["canonical_counts"]).sort_values(ascending=False)
    step_counts = (
        pd.Series({k: v for k, v in rep["canonical_counts"].items()})
        .groupby(L.ATTACK_STEPS).sum().reindex(L.STEP_ORDER)
    )
    flag_counts = (
        pd.Series(rep["canonical_counts"])
        .groupby(lambda n: L.attack_flag_of(n)).sum()
    )

    md = ["# Step 2 - Label normalization and target derivation", ""]
    md += [
        "## Canonical mapping",
        "",
        "No separate `ATTACK_STEPS` file was supplied with the assignment. The "
        "delivered CSVs already contain an `attack_step` column, and Step 1 "
        "established that `attack_name -> (attack_step, attack_flag)` is 1:1 and "
        "identical in both partitions across all 46,686,579 records, with zero "
        "ambiguous names. **That mapping is adopted as the canonical "
        "`ATTACK_STEPS` mapping** and is hard-coded in `src/labels.py`, so the "
        "pipeline no longer reads the supplied `attack_step` column: "
        "`attack_flag` and `attack_step` are derived from the canonical "
        "`attack_name` alone. This also keeps the three targets from ever being "
        "used to predict one another.",
        "",
        "Adopted mapping: `results/step2_attack_steps.json`.",
        "",
        "## Normalization",
        "",
        "`normalize_label()` applies, in order: trim, lowercase, whitespace -> `_`, "
        "collapse repeated separators, explicit alias table (including "
        "`benigntraffic -> benign` and `ddos-rstfin_flood -> ddos-rstfinflood` as "
        "required by the assignment), then a separator-insensitive fallback match "
        "against the 34 canonical names.",
        "",
        "| | |",
        "|---|---:|",
        "| distinct raw labels | %d |" % rep["n_raw_labels"],
        "| distinct canonical labels | %d |" % rep["n_canonical_labels"],
        "| records whose label text changed | **%s** |" % format(rep["n_records_relabelled"], ","),
        "| unmapped labels | %d |" % len(rep["unmapped_labels"]),
        "",
        "The raw labels in this release are **already canonical**: all 34 values are "
        "lowercase and separator-consistent, `benigntraffic` does not occur (only "
        "`benign`), and `ddos-rstfin_flood` does not occur (only `ddos-rstfinflood`). "
        "Normalization therefore relabels **0 records** and merges nothing - it is "
        "kept as a defensive guard, and the alias table still covers the variants "
        "named in the assignment should a different release be used. Full raw -> "
        "canonical table: `results/step2_label_mapping.csv`.",
        "",
        "## Verification of the derived targets",
        "",
        "Every `(attack_name, attack_step, attack_flag)` combination that occurs in "
        "the data was checked against the derivation (this covers %s records):"
        % format(checked, ","),
        "",
        "- `attack_step` mismatches: **%d**" % len(mism_step),
        "- `attack_flag` mismatches: **%d**" % len(mism_flag),
        "- `assert_canonical()` passed: exactly **%d** classes, no missing, no extra."
        % L.N_CANONICAL_CLASSES,
        "",
    ]
    if mism_step or mism_flag:
        md += ["**MISMATCHES**", "", "```", repr(mism_step), repr(mism_flag), "```", ""]

    md += ["## Resulting target distributions (full dataset, both partitions)", ""]
    md += ["### Task 1 - `attack_flag`", "", "| flag | meaning | records | share |",
           "|---|---|---:|---:|"]
    tot = int(flag_counts.sum())
    for flag, n in flag_counts.items():
        md.append("| %d | %s | %s | %.3f%% |" % (
            flag, "Benign" if flag == 0 else "Attack (positive class)",
            format(int(n), ","), 100 * n / tot))
    md += ["", "### Task 2 - `attack_step`", "",
           "| step | #attack_names | records | share |", "|---|---:|---:|---:|"]
    n_names = pd.Series(L.ATTACK_STEPS).value_counts()
    for step in L.STEP_ORDER:
        md.append("| %s | %d | %s | %.4f%% |" % (
            step, int(n_names[step]), format(int(step_counts[step]), ","),
            100 * step_counts[step] / tot))
    md += ["", "### Task 3 - `attack_name` (34 classes)", "",
           "| # | attack_name | attack_step | flag | records | share |",
           "|---:|---|---|---:|---:|---:|"]
    for i, (name, n) in enumerate(counts.items(), 1):
        md.append("| %d | `%s` | %s | %d | %s | %.4f%% |" % (
            i, name, L.ATTACK_STEPS[name], L.attack_flag_of(name),
            format(int(n), ","), 100 * n / tot))
    md.append("")

    out = config.RESULTS_DIR / "step2_findings.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
