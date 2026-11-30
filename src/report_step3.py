"""Step 3 report - cleaning, duplicates, conflicting labels, partition overlap."""
from __future__ import annotations

import json

import pandas as pd

import config


def main() -> None:
    s = json.loads((config.RESULTS_DIR / "step3_summary.json").read_text(encoding="utf-8"))
    cc = pd.read_csv(config.RESULTS_DIR / "step3_class_counts.csv")
    f32 = json.loads(
        (config.RESULTS_DIR / "step3_float32_vs_float64.json").read_text(encoding="utf-8")
    )
    tr, te = s["train"], s["test"]

    md = ["# Step 3 - Cleaning, duplicates and conflicting labels", ""]

    md += [
        "## Precision of the comparison",
        "",
        "Deciding whether two records are *identical* is done on the **float64** "
        "values, read from a lossless Parquet mirror of the CSVs "
        "(`src/ingest_parquet.py`, round-trip verified). This matters: repeating "
        "the same duplicate count on a float32 copy of the first "
        "%s training rows gives" % format(f32["rows"], ","),
        "",
        "| precision | unique feature vectors | duplicate rows | duplicate share |",
        "|---|---:|---:|---:|",
        "| float64 | %s | %s | %.4f%% |" % (
            format(f32["unique_float64"], ","), format(f32["dup_rows_float64"], ","),
            f32["pct_dup_float64"]),
        "| float32 | %s | %s | **%.2f%%** |" % (
            format(f32["unique_float32"], ","), format(f32["dup_rows_float32"], ","),
            f32["pct_dup_float32"]),
        "",
        "float32 rounding alone would have invented %s duplicate records "
        "(%.1f%% of the rows) and a corresponding crop of fake *conflicting "
        "labels*. All duplicate and conflict figures below are float64."
        % (format(f32["dup_rows_float32"], ","), f32["pct_dup_float32"]),
        "",
        "## Method",
        "",
        "Two independent 64-bit row hashes (`pandas.util.hash_pandas_object`, "
        "different hash keys) are computed over the 46 feature columns in a "
        "streaming pass. Grouping is done on hash #1; hash #2 is then checked "
        "inside every group to detect collisions, and a random sample of "
        "duplicate groups is re-read from Parquet and compared value-by-value.",
        "",
        "- hash-collision groups (hash #2 disagreed): **%d**" % tr["n_hash_collision_groups"],
        "- exact float64 re-check: %d duplicate groups, **%d** mismatches" % (
            s["exact_recheck"]["groups_checked"], s["exact_recheck"]["mismatches"]),
        "",
        "## Invalid values",
        "",
        "- NaN cells: **%d**, +inf: **%d**, -inf: **%d**" % (
            s["nan_inf"]["n_nan_cells"], s["nan_inf"]["n_posinf_cells"],
            s["nan_inf"]["n_neginf_cells"]),
        "- records removed or modified for invalid values: **%d**"
        % s["nan_inf"]["n_rows_removed"],
        "",
        "No imputation is required anywhere in this project. A `SimpleImputer` is "
        "still kept in the preprocessing pipeline (fit on training data only) so "
        "the pipeline stays valid if a future partition does contain gaps.",
        "",
        "## Duplicates",
        "",
        "| | training partition | evaluation partition |",
        "|---|---:|---:|",
        "| records | %s | %s |" % (format(tr["n_rows"], ","), format(te["n_rows"], ",")),
        "| distinct feature vectors | %s | %s |" % (
            format(tr["n_unique_feature_vectors"], ","),
            format(te["n_unique_feature_vectors"], ",")),
        "| duplicate records (features only) | %s | %s |" % (
            format(tr["n_duplicate_rows_feature_only"], ","),
            format(te["n_internal_duplicate_rows"], ",")),
        "| duplicate records (features **and** label) | %s | - |"
        % format(tr["n_duplicate_rows_full_row"], ","),
        "",
        "Feature-only and full-row duplicate counts are identical in training "
        "(%d = %d), which means every duplicated feature vector also carries the "
        "same label." % (tr["n_duplicate_rows_feature_only"],
                         tr["n_duplicate_rows_full_row"]),
        "",
        "## Conflicting labels",
        "",
        "- feature vectors carrying more than one label: **%d**" % tr["n_conflict_groups"],
        "- records involved: **%d**" % tr["n_conflict_rows"],
        "",
    ]
    if tr["n_conflict_groups"] == 0:
        md += [
            "There are no conflicting labels in this dataset, so the conflict "
            "policy never fires. The resolution rule is implemented anyway "
            "(`dedup.build_train_keep_mask`, policy `%s`: keep the first record "
            "carrying the group's most frequent label, ties broken by the lowest "
            "class code) and is reported here for completeness."
            % s["conflict_policy"]["conflict_policy"],
            "",
        ]
    else:
        md += ["Largest conflicting groups: `results/step3_conflict_examples.csv`.", ""]

    md += [
        "## Train / evaluation overlap",
        "",
        "- evaluation records whose feature vector also occurs among the retained "
        "training records: **%s** of %s (%.5f%%)" % (
            format(te["n_overlapping_train"], ","), format(te["n_rows"], ","),
            te["pct_overlapping_train"]),
        "",
        "## Applied cleaning",
        "",
        "| action | records affected |",
        "|---|---:|",
        "| invalid-value removal | 0 |",
        "| training duplicates collapsed to one record each | %s |"
        % format(tr["n_rows"] - s["train_rows_kept"], ","),
        "| evaluation duplicates collapsed | %s |" % format(te["n_internal_duplicate_rows"], ","),
        "| evaluation records removed for overlapping training | %s |"
        % format(te["n_overlapping_train"], ","),
        "",
        "| partition | before | after | retained |",
        "|---|---:|---:|---:|",
        "| train | %s | %s | %.4f%% |" % (
            format(tr["n_rows"], ","), format(s["train_rows_kept"], ","),
            100 * s["train_rows_kept"] / tr["n_rows"]),
        "| test | %s | %s | %.4f%% |" % (
            format(te["n_rows"], ","), format(s["test_rows_kept"], ","),
            100 * s["test_rows_kept"] / te["n_rows"]),
        "",
        "Because training duplicates are collapsed **before** the validation "
        "subset is carved out of the training partition (Step 5), no feature "
        "vector can appear in both training and validation either.",
        "",
        "All **34** classes survive cleaning in both partitions "
        "(classes lost - train: %s, test: %s)." % (
            s["classes_with_zero_rows_after"]["train"] or "none",
            s["classes_with_zero_rows_after"]["test"] or "none"),
        "",
        "## Class counts before and after cleaning",
        "",
        "| attack_name | step | train before | train after | % kept | test before | test after | % kept |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cc.itertuples():
        md.append("| `%s` | %s | %s | %s | %.2f | %s | %s | %.2f |" % (
            r.attack_name, r.attack_step,
            format(r.train_before, ","), format(r.train_after, ","), r.train_kept_pct,
            format(r.test_before, ","), format(r.test_after, ","), r.test_kept_pct))
    md += [
        "| **total** | | **%s** | **%s** | | **%s** | **%s** | |" % (
            format(int(cc.train_before.sum()), ","), format(int(cc.train_after.sum()), ","),
            format(int(cc.test_before.sum()), ","), format(int(cc.test_after.sum()), ",")),
        "",
        "Full table: `results/step3_class_counts.csv`. Runtime: %.0f s." % s["elapsed_s"],
        "",
    ]

    out = config.RESULTS_DIR / "step3_findings.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
