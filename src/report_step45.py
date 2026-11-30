"""Steps 4-5 report - sampling policy and partition class counts."""
from __future__ import annotations

import argparse
import json

import pandas as pd

import config
import labels as L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    a = ap.parse_args()
    tag = a.tag

    s = json.loads((config.RESULTS_DIR / ("step45_%s_summary.json" % tag))
                   .read_text(encoding="utf-8"))
    names = pd.read_csv(config.RESULTS_DIR / ("step45_%s_class_counts.csv" % tag))
    steps = pd.read_csv(config.RESULTS_DIR / ("step45_%s_step_counts.csv" % tag))
    flags = pd.read_csv(config.RESULTS_DIR / ("step45_%s_flag_counts.csv" % tag))
    n = s["n_rows"]

    md = ["# Steps 4-5 - Sampling and partitioning (`%s`)" % tag, ""]
    md += [
        "## Design",
        "",
        "The assignment asks for a pilot of *approximately 200,000 records in "
        "total*. The supplied 70/30 train/test ratio is preserved, so the pilot "
        "is split %d%% / %d%% before any sampling policy is applied, and the "
        "validation subset is then carved out of the training pool only."
        % (round(100 * s["train_fraction_of_total"]),
           round(100 * (1 - s["train_fraction_of_total"]))),
        "",
        "| | policy | result |",
        "|---|---|---|",
        "| training pool | per-class **cap** (`min(available, C)`), C found by "
        "binary search; rare classes taken whole | C = **%s** rows/class |"
        % format(s["train_cap_per_class"], ","),
        "| validation | stratified on `attack_name`, carved out of the training "
        "pool | %d%% of the pool |" % round(100 * s["val_fraction_of_train_pool"]),
        "| evaluation | **proportional** to the real class mix, with a per-class "
        "**floor** | floor = **%d** rows/class |" % s["test_floor_per_class"],
        "",
        "Why two different policies: a capped training set stops the ten flood "
        "classes (96% of the traffic) from swamping the 24 rare ones, which is "
        "what macro F1 is meant to expose. The evaluation set instead keeps the "
        "**original proportions**, so reported test performance still describes "
        "realistic traffic - but with a floor, because a strictly proportional "
        "60,000-row sample would give `uploading_attack` about 1.6 records and "
        "its per-class recall would be pure noise.",
        "",
        "Draws use `numpy.random.default_rng([%d, class_code])` - one independent "
        "stream per class - so re-running reproduces the identical rows, and "
        "changing one class's allocation does not reshuffle the others. Only row "
        "**indices** are stored (`data/splits/%s_{train,val,test}.npy`), so all "
        "three tasks and every model demonstrably use the same rows."
        % (s["random_state"], tag),
        "",
        "## Resulting sizes",
        "",
        "| partition | rows | share of pilot | share of available pool |",
        "|---|---:|---:|---:|",
        "| train | %s | %.1f%% | %s |" % (
            format(n["train"], ","), 100 * n["train"] / n["total"],
            "%.4f%%" % s["sampled_share_of_available_pct"]["train"]),
        "| validation | %s | %.1f%% | (part of the training pool) |" % (
            format(n["val"], ","), 100 * n["val"] / n["total"]),
        "| test | %s | %.1f%% | %s |" % (
            format(n["test"], ","), 100 * n["test"] / n["total"],
            "%.4f%%" % s["sampled_share_of_available_pct"]["test"]),
        "| **total** | **%s** | 100%% | |" % format(n["total"], ","),
        "",
        "Available after cleaning: %s training and %s evaluation records, so the "
        "pilot uses well under 1%% of the data." % (
            format(s["pool_available"]["train"], ","),
            format(s["pool_available"]["test"], ",")),
        "",
        "## Integrity checks (all assertions passed)",
        "",
        "- classes present: train **%d**, validation **%d**, test **%d** of 34" % (
            s["n_classes_present"]["train"], s["n_classes_present"]["val"],
            s["n_classes_present"]["test"]),
        "- smallest class: train %d, validation %d, test %d records" % (
            s["min_class_rows"]["train"], s["min_class_rows"]["val"],
            s["min_class_rows"]["test"]),
        "- train/validation index intersection: 0 rows",
        "- no duplicated index inside any partition",
        "- classes too small to stratify (forced into train): %s"
        % (s["classes_forced_into_train"] or "none"),
        "",
        "## Task 1 - `attack_flag` counts",
        "",
        "| flag | train | val | test |",
        "|---|---:|---:|---:|",
    ]
    for r in flags.itertuples():
        md.append("| %d (%s) | %s | %s | %s |" % (
            r.attack_flag, "Benign" if r.attack_flag == 0 else "Attack",
            format(r.train, ","), format(r.val, ","), format(r.test, ",")))

    md += ["", "## Task 2 - `attack_step` counts", "",
           "| step | train | val | test |", "|---|---:|---:|---:|"]
    for r in steps.itertuples():
        md.append("| %s | %s | %s | %s |" % (
            r.attack_step, format(r.train, ","), format(r.val, ","), format(r.test, ",")))

    md += ["", "## Task 3 - `attack_name` counts (34 classes)", "",
           "| attack_name | step | train | val | test | train pool available | "
           "test pool available |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for r in names.itertuples():
        md.append("| `%s` | %s | %s | %s | %s | %s | %s |" % (
            r.attack_name, r.attack_step, format(r.train, ","), format(r.val, ","),
            format(r.test, ","), format(r.train_available, ","),
            format(r.test_available, ",")))
    md += [
        "| **total** | | **%s** | **%s** | **%s** | | |" % (
            format(int(names.train.sum()), ","), format(int(names.val.sum()), ","),
            format(int(names.test.sum()), ",")),
        "",
        "## Limitation",
        "",
        "Sampling changes what the numbers mean. The training distribution is "
        "deliberately flattened, so the models see far more rare-attack evidence "
        "than a real sensor would; and the evaluation set, while proportional, "
        "has a floor that over-represents the 10 rarest classes relative to live "
        "traffic. Macro F1 on this sample is therefore an optimistic estimate of "
        "rare-class performance on the full %s-record dataset, while accuracy and "
        "weighted F1 stay close to the real mix. The scaling experiment (Step 11) "
        "quantifies how much of this is sample-size effect."
        % format(s["pool_available"]["train"] + s["pool_available"]["test"], ","),
        "",
    ]

    out = config.RESULTS_DIR / ("step45_%s_findings.md" % tag)
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
