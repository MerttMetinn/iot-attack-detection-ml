"""Turn the Step 1 profiling JSON into the report tables and figures.

Outputs
  results/step1_columns.csv              per-column dtype / NaN / inf / range stats
  results/step1_label_distribution.csv   raw attack_name counts per partition
  results/step1_label_crosstab.csv       attack_name x attack_step x attack_flag
  results/step1_attack_steps_derived.json  ATTACK_STEPS as implied by the data
  results/step1_leakage_screening.csv    per-feature class-separation diagnostics
  results/step1_findings.md              narrative summary
  figures/step1_class_distribution.png   34-class counts, train vs test, log scale
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config

PROFILE_JSON = config.RESULTS_DIR / "step1_raw_profile.json"


def load() -> dict:
    return json.loads(PROFILE_JSON.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- columns ---
def columns_table(report: dict) -> pd.DataFrame:
    rows = []
    for split, p in report["files"].items():
        dtypes = p.get("inferred_dtypes", {})
        for col, s in p["column_stats"].items():
            rows.append({
                "split": split,
                "column": col,
                "dtype_inferred": dtypes.get(col, ""),
                "n_null": s["n_null"],
                "n_posinf": s["n_posinf"],
                "n_neginf": s["n_neginf"],
                "n_distinct": s["n_distinct"],
                "is_constant": s["is_constant"],
                "nondecreasing": s["nondecreasing"],
                "min": s["min"],
                "max": s["max"],
                "mean": s["mean"],
                "std": s["std"],
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- labels ---
def label_distribution(report: dict) -> pd.DataFrame:
    frames = {}
    for split, p in report["files"].items():
        frames[split] = pd.Series(p["attack_name_counts"], name=split)
    df = pd.concat(frames.values(), axis=1).fillna(0).astype("int64")
    for split in frames:
        df[f"{split}_pct"] = 100 * df[split] / df[split].sum()
    return df.sort_values(df.columns[0], ascending=False)


def label_crosstab(report: dict) -> pd.DataFrame:
    rows = []
    for split, p in report["files"].items():
        for key, n in p["name_step_flag_counts"].items():
            name, step, flag = key.split("|")
            rows.append({"split": split, "attack_name": name,
                         "attack_step": step, "attack_flag": flag, "n": n})
    df = pd.DataFrame(rows)
    return (df.pivot_table(index=["attack_name", "attack_step", "attack_flag"],
                           columns="split", values="n", aggfunc="sum", fill_value=0)
              .reset_index())


def derive_attack_steps(crosstab: pd.DataFrame) -> tuple[dict, list]:
    """attack_name -> attack_step, flagging names that carry more than one step."""
    mapping, ambiguous = {}, []
    for name, grp in crosstab.groupby("attack_name"):
        steps = sorted(grp["attack_step"].unique())
        flags = sorted(grp["attack_flag"].unique())
        if len(steps) > 1 or len(flags) > 1:
            ambiguous.append({"attack_name": name, "steps": steps, "flags": flags})
        mapping[name] = {"attack_step": steps[0], "attack_flag": flags[0]}
    return mapping, ambiguous


# ---------------------------------------------------------------- leakage ---
def leakage_screening(report: dict, split: str = "train") -> pd.DataFrame:
    """Per-feature diagnostics for 'does this column give the target away?'

    degenerate_classes : classes whose values never vary (min == max)
    distinct_class_values : how many distinct such per-class constants exist
    range_overlap_ratio : mean pairwise overlap of per-class [min, max] ranges;
                          0.0 means every class occupies its own disjoint band
    """
    p = report["files"][split]
    feats = p["feature_columns"]
    pcs = p["per_class_feature_stats"]
    classes = sorted(pcs)

    mins = np.array([pcs[c]["min"] for c in classes], dtype=float)
    maxs = np.array([pcs[c]["max"] for c in classes], dtype=float)

    rows = []
    for j, col in enumerate(feats):
        lo, hi = mins[:, j], maxs[:, j]
        ok = np.isfinite(lo) & np.isfinite(hi)
        degenerate = ok & (lo == hi)
        consts = np.unique(lo[degenerate]) if degenerate.any() else np.array([])

        # mean pairwise interval overlap among classes with a finite range
        idx = np.where(ok)[0]
        overlaps = []
        for a_i in range(len(idx)):
            for b_i in range(a_i + 1, len(idx)):
                a, b = idx[a_i], idx[b_i]
                inter = min(hi[a], hi[b]) - max(lo[a], lo[b])
                union = max(hi[a], hi[b]) - min(lo[a], lo[b])
                if union <= 0:
                    overlaps.append(1.0 if lo[a] == lo[b] else 0.0)
                else:
                    overlaps.append(max(inter, 0.0) / union)
        rows.append({
            "column": col,
            "n_classes_with_data": int(ok.sum()),
            "degenerate_classes": int(degenerate.sum()),
            "distinct_class_values": int(len(consts)),
            "perfectly_separating": bool(degenerate.all() and len(consts) == len(classes)),
            "range_overlap_ratio": float(np.mean(overlaps)) if overlaps else float("nan"),
            "global_min": float(np.nanmin(lo)) if ok.any() else None,
            "global_max": float(np.nanmax(hi)) if ok.any() else None,
        })
    return pd.DataFrame(rows).sort_values("range_overlap_ratio")


# ----------------------------------------------------------------- figure ---
def plot_class_distribution(dist: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = [c for c in dist.columns if not c.endswith("_pct")]
    d = dist[splits].sort_values(splits[0], ascending=False)
    x = np.arange(len(d))
    width = 0.8 / len(splits)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, s in enumerate(splits):
        ax.bar(x + i * width, d[s].to_numpy(), width, label=s)
    ax.set_yscale("log")
    ax.set_xticks(x + width * (len(splits) - 1) / 2)
    ax.set_xticklabels(d.index, rotation=90, fontsize=8)
    ax.set_ylabel("records (log scale)")
    ax.set_title("Raw class distribution per partition (%d labels)" % len(d))
    ax.legend()
    ax.grid(axis="y", alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- summary ---
def findings_md(report: dict, cols: pd.DataFrame, dist: pd.DataFrame,
                cross: pd.DataFrame, mapping: dict, ambiguous: list,
                leak: pd.DataFrame) -> str:
    lines = ["# Step 1 - Raw data profile", ""]

    lines.append("## Files")
    lines.append("")
    lines.append("| Partition | File | Size (GB) | Rows | Columns | Parse time (s) |")
    lines.append("|---|---|---:|---:|---:|---:|")
    total_rows = 0
    for split, p in report["files"].items():
        total_rows += p["n_rows"]
        lines.append("| %s | `%s` | %.2f | %s | %d | %s |" % (
            split, Path(p["file"]).name, p["size_bytes"] / 1024 ** 3,
            format(p["n_rows"], ","), p["n_columns"], p["elapsed_s"]))
    lines += ["", "Total rows: **%s**" % format(total_rows, ","), ""]

    lines.append("## Data quality")
    lines.append("")
    for split, p in report["files"].items():
        c = cols[cols["split"] == split]
        lines.append("- **%s**: NaN cells %s, +inf %s, -inf %s; label nulls %s" % (
            split, format(int(c["n_null"].sum()), ","),
            format(int(c["n_posinf"].sum()), ","),
            format(int(c["n_neginf"].sum()), ","),
            p["label_nulls"]))
        bad = c[(c["n_null"] > 0) | (c["n_posinf"] > 0) | (c["n_neginf"] > 0)]
        if len(bad):
            lines.append("  - affected columns: %s" % ", ".join(
                "`%s`(NaN=%d, +inf=%d, -inf=%d)" % (r.column, r.n_null, r.n_posinf, r.n_neginf)
                for r in bad.itertuples()))
    lines.append("")

    lines.append("## Constant and ID-like columns")
    lines.append("")
    const = cols[cols["is_constant"]].groupby("column")["split"].apply(list)
    if len(const):
        for col, splits in const.items():
            vals = cols[cols["column"] == col][["split", "min", "max"]].to_dict("records")
            lines.append("- `%s` constant in %s (value %s) - **drop candidate**" % (
                col, splits, {v["split"]: v["min"] for v in vals}))
    else:
        lines.append("- no fully constant column")
    nd = cols[cols["nondecreasing"] & ~cols["is_constant"]]
    if len(nd):
        lines.append("- monotonically non-decreasing (row-order / counter / ID candidates): %s"
                     % ", ".join(sorted(set(nd["column"]))))
    else:
        lines.append("- no monotonically non-decreasing column")
    lines.append("")

    lines.append("## Labels")
    lines.append("")
    splits = [c for c in dist.columns if not c.endswith("_pct")]
    lines.append("- distinct raw `attack_name` values: %s" % {
        s: int((dist[s] > 0).sum()) for s in splits})
    for split, p in report["files"].items():
        lines.append("- **%s** `attack_flag`: %s" % (split, p["attack_flag_counts"]))
        lines.append("- **%s** `attack_step`: %s" % (split, p["attack_step_counts"]))
    imb = dist[splits[0]]
    lines += ["", "- most frequent class: `%s` (%s, %.2f%%)" % (
        imb.index[0], format(int(imb.iloc[0]), ","), 100 * imb.iloc[0] / imb.sum())]
    lines.append("- least frequent class: `%s` (%s, %.4f%%)" % (
        imb.index[-1], format(int(imb.iloc[-1]), ","), 100 * imb.iloc[-1] / imb.sum()))
    lines.append("- imbalance ratio (max/min): **%.0f : 1**" % (imb.iloc[0] / max(imb.iloc[-1], 1)))
    lines.append("")

    lines.append("## attack_name -> attack_step / attack_flag (derived from the data)")
    lines.append("")
    if ambiguous:
        lines.append("**Ambiguous labels (more than one step/flag for one name):**")
        for a in ambiguous:
            lines.append("- `%s`: steps=%s flags=%s" % (a["attack_name"], a["steps"], a["flags"]))
    else:
        lines.append("Every `attack_name` maps to exactly one `attack_step` and one "
                     "`attack_flag` in both partitions - the mapping is consistent.")
    lines.append("")
    by_step: dict[str, list[str]] = {}
    for name, m in sorted(mapping.items()):
        by_step.setdefault(m["attack_step"], []).append(name)
    lines.append("| attack_step | attack_flag | #names | names |")
    lines.append("|---|---|---:|---|")
    for step in sorted(by_step):
        names = by_step[step]
        flags = sorted({mapping[n]["attack_flag"] for n in names})
        lines.append("| %s | %s | %d | %s |" % (
            step, ", ".join(flags), len(names), ", ".join("`%s`" % n for n in names)))
    lines.append("")

    lines.append("## Structure of the supplied train/test partition")
    lines.append("")
    tot = {s: int(dist[s].sum()) for s in splits}
    lines.append("- row counts: %s -> test share **%.2f%%**" % (
        {s: format(v, ",") for s, v in tot.items()},
        100 * tot["test"] / sum(tot.values())))
    share = 100 * dist["test"] / (dist["train"] + dist["test"])
    lines.append("- per-class test share: min %.2f%%, max %.2f%%, std %.2f pp"
                 % (share.min(), share.max(), share.std()))
    lines.append("- all %d classes are present in both partitions; the rarest class is "
                 "`%s` (%s train / %s test)" % (
                     len(dist), dist.index[-1],
                     format(int(dist['train'].iloc[-1]), ","),
                     format(int(dist['test'].iloc[-1]), ",")))
    lines.append("- the near-constant per-class share means the split is a **random, "
                 "class-stratified row split**, not a device-, session-, capture- or "
                 "time-based split (see discussion question 8).")
    lines.append("")

    lines.append("## Quasi-constant features (near-zero variance)")
    lines.append("")
    tr = cols[cols["split"] == "train"].set_index("column")
    nzv = tr[(tr["std"].astype(float) < 0.01) | (tr["n_distinct"].astype(str) == "2")]
    nzv = nzv[nzv["std"].astype(float) < 0.02].sort_values("std")
    if len(nzv):
        lines.append("| column | train std | train distinct | test distinct | mean |")
        lines.append("|---|---:|---|---|---:|")
        for r in nzv.itertuples():
            te_d = cols[(cols["split"] == "test") & (cols["column"] == r.Index)]["n_distinct"]
            lines.append("| `%s` | %.4g | %s | %s | %.4g |" % (
                r.Index, float(r.std), r.n_distinct,
                te_d.iloc[0] if len(te_d) else "?", float(r.mean)))
        lines.append("")
        lines.append("These carry almost no signal. They are **not** dropped automatically; "
                     "any removal is decided once, on the training partition only, and "
                     "documented in Step 3.")
    else:
        lines.append("None.")
    lines.append("")

    lines.append("## Target-leakage screening")
    lines.append("")
    lines.append("`range_overlap_ratio` = mean pairwise overlap of the per-class "
                 "[min, max] intervals. 0 means every class sits in its own disjoint "
                 "band (a column like that would hand the model the label).")
    lines.append("")
    perfect = leak[leak["perfectly_separating"]]
    if len(perfect):
        lines.append("**Perfectly separating columns (one constant value per class):** %s"
                     % ", ".join("`%s`" % c for c in perfect["column"]))
    else:
        lines.append("No column assigns a unique constant value per class.")
    lines.append("")
    lines.append("Ten lowest-overlap columns:")
    lines.append("")
    lines.append("| column | overlap ratio | degenerate classes | distinct class constants |")
    lines.append("|---|---:|---:|---:|")
    for r in leak.head(10).itertuples():
        lines.append("| `%s` | %.4f | %d | %d |" % (
            r.column, r.range_overlap_ratio, r.degenerate_classes, r.distinct_class_values))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    report = load()

    cols = columns_table(report)
    cols.to_csv(config.RESULTS_DIR / "step1_columns.csv", index=False)

    dist = label_distribution(report)
    dist.to_csv(config.RESULTS_DIR / "step1_label_distribution.csv",
                index_label="attack_name")

    cross = label_crosstab(report)
    cross.to_csv(config.RESULTS_DIR / "step1_label_crosstab.csv", index=False)

    mapping, ambiguous = derive_attack_steps(cross)
    (config.RESULTS_DIR / "step1_attack_steps_derived.json").write_text(
        json.dumps({"mapping": mapping, "ambiguous": ambiguous}, indent=2), encoding="utf-8")

    leak = leakage_screening(report)
    leak.to_csv(config.RESULTS_DIR / "step1_leakage_screening.csv", index=False)

    plot_class_distribution(dist, config.FIGURES_DIR / "step1_class_distribution.png")

    md = findings_md(report, cols, dist, cross, mapping, ambiguous, leak)
    (config.RESULTS_DIR / "step1_findings.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
