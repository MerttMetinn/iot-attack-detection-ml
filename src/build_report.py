"""Build the PDF report: report/report.html -> report/report.pdf (Chrome headless).

Every number in the tables is read from results/; the narrative of the
discussion comes from report_text.py (shared with the notebook).

    python build_report.py
"""
from __future__ import annotations

import config  # noqa: F401

import base64
import html
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

import labels as L
import report_text
import run_tuning as T

R, F = config.RESULTS_DIR, config.FIGURES_DIR
OUT = config.REPORT_DIR
TAG = "n2m"
AUTHOR = "Mert Metin"
MODELS = ["knn", "dt", "svm_rbf", "svm_linear", "rf", "xgb"]
TASK_NAME = {"binary": "Binary", "category": "Five-class", "attack_type": "34-class"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def md(text: str) -> str:
    """Minimal Markdown -> HTML for the shared narrative (bold, code, italics)."""
    out = []
    for para in re.split(r"\n\s*\n", text.strip()):
        p = " ".join(line.strip() for line in para.splitlines())
        p = html.escape(p.replace("<->", "↔").replace("->", "→")
                        .replace("<=", "≤").replace(">=", "≥"))
        p = re.sub(r"`([^`]+)`", r"<code>\1</code>", p)
        p = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", p)
        p = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<em>\1</em>", p)
        out.append("<p>%s</p>" % p)
    return "\n".join(out)


def img(path: Path, width: str = "100%", caption: str = "", cls: str = "") -> str:
    svg = path.with_suffix(".svg")
    if svg.exists():  # vector version: stays sharp when the PDF is zoomed
        path, mime = svg, "image/svg+xml"
    else:
        mime = "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    cap = "<figcaption>%s</figcaption>" % caption if caption else ""
    return ('<figure class="%s"><img src="data:%s;base64,%s" style="width:%s">%s'
            "</figure>" % (cls, mime, data, width, cap))


def fmt(v, nd=4):
    if isinstance(v, str):
        return html.escape(v)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "&ndash;"
    if isinstance(v, (int,)) or (isinstance(v, float) and v.is_integer() and abs(v) >= 1000):
        return "{:,}".format(int(v))
    return ("{:.%df}" % nd).format(v)


def table(df: pd.DataFrame, caption: str = "", nd=4, bold_max: list | None = None,
          cls: str = "", note: str = "") -> str:
    """nd: decimals, an int for all columns or a {column: decimals} dict (default 4)."""
    best = {}
    for c in bold_max or []:
        best[c] = df[c].max()
    rows = []
    numeric = {c: pd.api.types.is_numeric_dtype(df[c]) for c in df.columns}
    head = "".join('<th class="%s">%s</th>' % ("num" if numeric[c] else "", html.escape(str(c)))
                   for c in df.columns)
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            k = nd.get(c, 4) if isinstance(nd, dict) else nd
            s = fmt(v, k) if not isinstance(v, str) else v
            if c in best and not isinstance(v, str) and v == best[c]:
                s = "<strong>%s</strong>" % s
            num = not isinstance(v, str)
            cells.append('<td class="%s">%s</td>' % ("num" if num else "", s))
        rows.append("<tr>%s</tr>" % "".join(cells))
    cap = "<caption>%s</caption>" % caption if caption else ""
    nt = '<p class="tnote">%s</p>' % note if note else ""
    return ('<div class="tbl %s"><table>%s<thead><tr>%s</tr></thead><tbody>%s</tbody>'
            "</table>%s</div>" % (cls, cap, head, "".join(rows), nt))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load():
    d = {}
    d["sum"] = pd.read_csv(R / ("final_%s_summary.csv" % TAG))
    d["bt"] = pd.read_csv(R / ("step8_%s_baseline_vs_tuned.csv" % TAG))
    d["hp"] = json.loads((R / ("final_%s_hyperparameters.json" % TAG)).read_text())
    d["env"] = json.loads((R / "environment.json").read_text())
    d["lc"] = pd.read_csv(R / "learning_curve.csv")
    d["counts"] = pd.read_csv(R / ("step45_%s_class_counts.csv" % TAG), index_col=0)
    d["s3"] = pd.read_csv(R / "step3_class_counts.csv", index_col=0)
    d["scaler"] = pd.read_csv(R / "step6_pilot_scaler_table.csv")
    d["diag"] = pd.read_csv(R / "step8_svm_diag.csv")
    d["samples"] = {t: json.loads((R / ("step45_%s_summary.json" % t)).read_text())
                    for t in ("pilot", "n1m", "n2m")}
    d["disc"] = R / "discussion"
    return d


def svm_choice(bt: pd.DataFrame) -> dict:
    """Per task, the SVM variant with the better validation score."""
    out = {}
    for task in T.TASKS:
        g = bt[(bt["task"] == task) & bt["label"].str.startswith("SVM")]
        out[task] = g.sort_values("val_score_tuned", ascending=False)["label"].iloc[0]
    return out


def results_table(d, task: str) -> str:
    s = d["sum"][d["sum"]["task"] == task].copy()
    choice = svm_choice(d["bt"])[task]
    order = ["KNN", "Decision Tree", choice,
             [x for x in s["label"] if x.startswith("SVM") and x != choice][0],
             "Random Forest", "XGBoost (GPU)"]
    s = s.set_index("label").loc[order].reset_index()
    names = []
    for lab in s["label"]:
        if lab == choice:
            names.append("SVM &mdash; %s <span class='tag'>selected on validation</span>"
                         % lab[5:-1])
        elif lab.startswith("SVM"):
            names.append("<span class='muted'>SVM &mdash; %s (other variant)</span>" % lab[5:-1])
        elif lab == "XGBoost (GPU)":
            names.append("XGBoost (additional model)")
        elif lab == "Random Forest":
            names.append("Random Forest (additional model)")
        else:
            names.append(lab)
    if task == "binary":
        cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        hdr = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]
    else:
        cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
        hdr = ["Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1"]
    t = pd.DataFrame({"Model": names, **{h: s[c].to_numpy() for h, c in zip(hdr, cols)}})
    return t


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------
def build(d) -> str:
    env = d["env"]
    S = d["samples"]
    choice = svm_choice(d["bt"])
    parts = []
    A = parts.append

    A("""<header class="title">
<h1>IoT Network Attack Detection Using Machine Learning</h1>
<p class="sub">Binary, five-class and 34-class classification of IoT flow records with KNN,
Decision Tree, SVM, Random Forest and XGBoost</p>
<p class="meta">%s &middot; AI for Cybersecurity &middot; %s</p>
</header>""" % (AUTHOR, date(2026, 10, 21).strftime("%d %B %Y")))

    lc = d["lc"]
    best = d["sum"].assign(score=lambda x: x["f1"].where(x["task"] == "binary", x["macro_f1"]))
    best = best[~best["label"].str.contains("reference")]
    bl = {t: best[best.task == t].sort_values("score").iloc[-1] for t in T.TASKS}
    A("""<section class="abstract"><h2>Summary</h2>
<p>Three supervised tasks were solved on the same 46 flow features and the same row partitions:
attack vs. benign (2 classes), the five assignment categories, and the 34 traffic types.
After a 200,000-record pilot the experiment was scaled to 1 and 2 million records; the
2M sample (1.19M training, 210K validation, 600K test rows, all 34 classes in every
partition) is the largest that fits the time budget, limited by KNN prediction cost. Each of six
models was tuned on the validation partition only and evaluated once on the test partition.
Best test scores on the 2M sample: binary F1 <strong>%.4f</strong> (%s), five-class macro F1
<strong>%.4f</strong> (%s), 34-class macro F1 <strong>%.4f</strong> (%s). Tree ensembles
dominate both in accuracy and in inference time; KNN and SVM fall behind mainly on the rare
web, malware and reconnaissance classes, which accuracy and weighted F1 hide. All metric
values in this report are <strong>proportions in [0, 1]</strong>, not percentages.</p></section>"""
      % (bl["binary"].score, bl["binary"].label, bl["category"].score, bl["category"].label,
         bl["attack_type"].score, bl["attack_type"].label))

    # ---- 1 dataset ---------------------------------------------------------
    A("""<h2>1. Dataset</h2>
<p>The supplied IoT flow dataset has the feature set and labels of CICIoT2023
(Neto et al., 2023): 46 numeric flow statistics per record (e.g. <code>flow_duration</code>,
<code>header_length</code>, TCP flag counts, protocol indicators, packet-size statistics,
<code>iat</code>), plus the three targets <code>attack_name</code> (34 classes),
<code>attack_step</code> (5 categories) and <code>attack_flag</code> (2 classes).
The provided training file has 32,688,174 records (9.27 GB CSV) and the test file
13,998,405 records (3.97 GB). The data are extremely imbalanced: the largest class,
<code>ddos-icmp_flood</code>, has 5,042,066 training records, the smallest,
<code>uploading_attack</code>, 883 (5,710 : 1); the 19 flood classes of the
<code>action</code> category make up 95.8% of all records.</p>""")

    # ---- 2 setup -------------------------------------------------------------
    A("""<h2>2. Experimental setup</h2>
<h3>2.1 Data preparation</h3>
<ul>
<li><strong>Inspection.</strong> One streaming pass over both CSV files (pyarrow record batches)
collected dtypes, NaN/&plusmn;inf counts and ranges per column. All 46 features are
<code>double</code>; there are <strong>0 NaN and 0 &plusmn;inf values</strong> and no null labels.
No column is an identifier or monotonic counter and no single feature separates the classes
perfectly; 12 quasi-constant columns (one, <code>telnet</code>, constant in the test file) were
kept, which is harmless for every model used.</li>
<li><strong>Label normalisation.</strong> Labels are lower-cased, trimmed and separators
(<code>-</code>, <code>_</code>, space) unified, followed by an explicit alias table
(<code>benigntraffic</code>&rarr;<code>benign</code>,
<code>ddos-rstfin_flood</code>&rarr;<code>ddos-rstfinflood</code>). Every label is checked
against <code>ATTACK_STEPS</code> and the code asserts exactly 34 canonical classes. In this release
all 34 raw labels were already canonical: 0 unmapped values, 0 records relabelled.
<code>attack_step</code> and <code>attack_flag</code> are derived from the canonical
<code>attack_name</code>; a check over all 46.7M records found 0 disagreements with the supplied
columns.</li>
<li><strong>Invalid records.</strong> None: 0 records removed or modified. A median
<code>SimpleImputer</code> is still part of every pipeline.</li>
<li><strong>Duplicates and conflicting labels.</strong> Feature vectors are compared at
float64 precision through two independent 64-bit hashes (0 collisions; verified exactly on a
sample). A float32 copy would have rounded values such as <code>iat</code> and produced 22.5%
false duplicates. The training file contains 20 duplicate rows and the test file 3 (removed;
32,688,174&rarr;32,688,154 and 13,998,405&rarr;13,998,402); <strong>0 conflicting-label groups</strong>
exist. A further 11 test records whose feature vector also occurs in training were removed
(test: 13,998,391), so no identical record is present in both training and evaluation partitions. The validation set is drawn from the de-duplicated
training rows.</li>
<li><strong>Target leakage.</strong> All three target columns are dropped from <code>X</code> for
every task; no target is used to predict another.</li>
</ul>""")

    rows = []
    for t, name in (("pilot", "Pilot 200K"), ("n1m", "1M"), ("n2m", "2M (largest)")):
        s = S[t]
        rows.append({"Sample": name, "Train": s["n_rows"]["train"], "Validation": s["n_rows"]["val"],
                     "Test": s["n_rows"]["test"], "Cap per class (train pool)": s["train_cap_per_class"],
                     "Min. class rows train / val / test": "%d / %d / %d" % (
                         s["min_class_rows"]["train"], s["min_class_rows"]["val"],
                         s["min_class_rows"]["test"]),
                     "Classes": "34 / 34 / 34"})
    A("""<h3>2.2 Sampling and partitions</h3>
<p>The supplied train/test split is kept, and every sample keeps its 70/30 ratio. The
<strong>training pool</strong> (train + validation) uses a per-class cap: each class contributes all
its records up to a cap C, with C found by binary search so that the total reaches the target;
rare classes are therefore included in full and no class can be lost. The <strong>test</strong>
sample is proportional to the real class mix, so test metrics describe realistic traffic, with a
floor of 50 records per class so that rare-class metrics are not computed on one or two records.
The validation subset (15% of the pool) is split off stratified by <code>attack_name</code>,
which stratifies both coarser targets as well. Draws use one random stream per class
(<code>default_rng([42, class])</code>); only row indices are stored, and all three tasks and all
models use the same rows. Partition-level class counts of the 2M sample are listed in
Appendix B.</p>""")
    A(table(pd.DataFrame(rows), "Table A. Samples. The 2M sample is the largest feasible one "
            "(Section 3.6); the pilot and 1M results are reported as separate result sets."))
    A("""<p class="small"><em>Consequence of the cap policy:</em> the seven rarest classes
(750&ndash;3,485 training rows) are already complete in the pilot, so a larger sample adds rows only
to the 27 larger classes and the training imbalance grows (about 6:1 at 200K, 35:1 at 1M and 76:1
at 2M). This changes the interpretation of the results: models are trained on a rebalanced 4.3%
subset of the training file and evaluated on the natural mix.</p>""")

    sc = d["scaler"].copy()
    sc.columns = ["Task", "Model", "None", "Standard", "log1p + Standard", "Quantile", "Best scaled"]
    sc["Task"] = sc["Task"].map(TASK_NAME)
    A("""<h3>2.3 Preprocessing and class imbalance</h3>
<p>Every estimator is an sklearn <code>Pipeline</code> (imputer &rarr; optional scaler &rarr;
model), so every transformer is fitted on training rows only and applied unchanged to validation
and test rows. Tree models are not scaled. For KNN and SVM four options were compared on the pilot
validation set (Table B); the final pipelines use the best <em>scaled</em> option per family (highest
mean score over the three tasks), as the assignment requires scaling: <strong>KNN and LinearSVC:
QuantileTransformer</strong> (normal
output), <strong>RBF SVC: signed log1p + StandardScaler</strong>. No resampling is used. Class
weighting: <code>class_weight="balanced"</code> for the Decision Tree and both SVMs,
<code>"balanced_subsample"</code> for Random Forest, and balanced per-row
<code>sample_weight</code> for XGBoost.</p>""")
    A(table(sc, "Table B. Scaling options, pilot validation set (binary: F1; otherwise macro F1)."))

    A("""<h3>2.4 Models, tuning and selection</h3>
<p>Six models were trained separately for each task. The SVM is implemented in two ways:
<code>SVC</code> with an RBF kernel (multiclass strategy <strong>one-vs-one</strong>, 561 binary
problems for 34 classes) and <code>LinearSVC</code> (linear kernel, <strong>one-vs-rest</strong>
through <code>OneVsRestClassifier</code>, primal formulation). Random Forest and XGBoost are the
additional models. Hyperparameters were selected on the <strong>validation partition only</strong>
(binary: F1 with Attack as positive class; five- and 34-class: macro F1); the test partition was
used once, for the selected configurations. Every grid contains the library-default configuration,
which is the <em>baseline</em> of the baseline-vs-tuned comparison (Table 6).</p>""")
    grid = pd.DataFrame([
        ["KNN", "k {3,5,7,11} &times; metric {euclidean, manhattan} &times; weights {uniform, distance}", 16, "all training rows"],
        ["Decision Tree", "max_depth {8,16,24,32,none} &times; min_samples_leaf {1,5,20} &times; criterion {gini, entropy}", 30, "&le; 300,000 stratified; refit on all rows"],
        ["SVM (RBF SVC)", "C {0.1,1,10,100} &times; gamma {scale, 0.005, 0.05, 0.5}", 16, "20,000 stratified (also final model)"],
        ["SVM (LinearSVC)", "C {0.01, 0.1, 1, 10, 100}", 5, "all training rows"],
        ["Random Forest", "n_estimators {100,300} &times; max_depth {none,30,15} &times; max_features {sqrt, 0.5}", 12, "&le; 300,000 stratified; refit on all rows"],
        ["XGBoost", "n_estimators {200,500} &times; max_depth {6,10} &times; learning_rate {0.1,0.3} &times; reg_lambda {1,10}", 16, "&le; 300,000 stratified; refit on all rows"],
    ], columns=["Model", "Search space", "Configs per task", "Training rows for tuning"])
    A(table(grid, "Table C. Hyperparameter grids."))
    A("""<ul class="small">
<li><strong>RBF SVC &mdash; algorithmic capacity constraint.</strong> Kernel SVM training scales
roughly quadratically to cubically with the number of rows, the one-vs-one scheme multiplies the
number of problems, and prediction time grows with the number of support vectors. The RBF SVC is
therefore trained on a 20,000-row stratified subset at every sample size, for tuning and for the
final model. It is evaluated on the same full test set as all other models.</li>
<li><strong>Tree models</strong> were tuned on a stratified subset of at most 300,000 training rows
(same validation set), and the selected configuration was refitted on the full training partition.</li>
<li><strong>KNN</strong>: for each metric, <code>kneighbors</code> is run once with k = 11 on the
validation rows, and predictions for smaller k and both weightings are derived from that neighbour
list with scikit-learn's voting rule (verified identical to <code>predict</code> on the pilot).
The KNN prediction times in Table 4 are measured with a normal <code>predict</code> of the final
model.</li>
<li><strong>LinearSVC</strong> was slow at first (636 s on 119,000 rows, 34 classes). The cause was
the ill-conditioned, heavily skewed input, not the solver choice: after a QuantileTransformer the
primal solver needs 43 instead of thousands of iterations, and the one-vs-rest problems run in
parallel, giving 31 s and a higher macro F1 (0.678 vs. 0.508). <code>SGDClassifier(hinge)</code>
was 7&times; faster but 0.04 worse; Nystroem features + LinearSVC reached 0.718 but were 11&times;
slower and were kept as a pilot finding only (Appendix D).</li>
<li><strong>XGBoost weighting</strong> was added after the 1M run: unweighted, its rare-class F1 fell
as the training imbalance grew (34-class macro F1 0.867 at 200K &rarr; 0.834 at 1M); with balanced
weights it is 0.873 at 1M. All reported XGBoost results are weighted; the unweighted runs are kept.</li>
</ul>""")

    cpu = env["cpu"]
    A("""<h3>2.5 Timing protocol and environment</h3>
<p><em>Train (s)</em> is the wall-clock fit of the whole pipeline (imputer, scaler and model) on the
final training rows. <em>Predict (s)</em> is one <code>predict</code> call on the complete test
partition as a <strong>single batch of 600,000 records</strong>, with preprocessing
<strong>included</strong>; ms/sample = predict seconds / 600,000 &times; 1000. Hardware: AMD laptop CPU
(x86-64, family 25), %d cores / %d threads, %.1f GB RAM, %s (used by XGBoost only), %s %s, Python %s.
CPU-parallel estimators were limited to <strong>8 workers</strong>, after an unexpected
power-off of the laptop under a full 32-thread load. Repeated KNN predictions with identical work varied by about 25%%
(2,174&ndash;2,793 s), so timings are indicative at that precision.</p>"""
      % (cpu["physical_cores"], cpu["logical_cores"], env["memory"]["total_gb"], env["gpu"],
         env["os"]["system"], env["os"]["release"], env["python"]["version"]))

    # ---- 3 results ---------------------------------------------------------------
    A("""<h2 class="pb">3. Results (2M sample, test partition)</h2>
<p>All models were evaluated on the same 600,000 test records (14,110 benign, 585,890 attack).
Two SVM rows are shown: the variant with the better <em>validation</em> score is the reported
"SVM" of the assignment tables; the other variant is listed for completeness. Best value per column
in bold.</p>""")

    t1 = results_table(d, "binary")
    A("<h3>3.1 Task 1 &mdash; Binary classification</h3>")
    A(table(t1, "Table 1. Task 1: binary classification results (Attack = positive class; "
            "proportions).", bold_max=list(t1.columns[1:])))
    A("""<p>All models exceed 0.993 F1, because the test set is 97.6% attacks and the
<code>action</code> floods are trivially separable. The informative differences are in benign
recall and in the score-based metrics: ROC-AUC is low for the Decision Tree (0.895) and the RBF SVC
(0.906), whose scores are nearly binary (pure leaves; one decision value from a model trained on
20,000 rows), while the ensembles reach 0.9995&ndash;0.9998.</p>""")
    A('<div class="row2">%s%s</div>' % (
        img(F / TAG / "report_cm_binary__xgb.png", "100%", "Figure 1a. XGBoost, binary."),
        img(F / TAG / "report_cm_binary__rf.png", "100%", "Figure 1b. Random Forest, binary.")))

    t2 = results_table(d, "category")
    A("<h3 class='pb'>3.2 Task 2 &mdash; Five-class category classification</h3>")
    A(table(t2, "Table 2. Task 2: five-class category classification results (proportions).",
            bold_max=list(t2.columns[1:])))
    pc = pd.read_csv(R / ("final_%s" % TAG) / "category__xgb__per_class.csv")
    pc2 = pd.read_csv(R / ("final_%s" % TAG) / "category__rf__per_class.csv")
    pcd = pd.DataFrame({"Category": pc["class"], "Support": pc["support"],
                        "XGB precision": pc["precision"], "XGB recall": pc["recall"],
                        "XGB F1": pc["f1"], "RF precision": pc2["precision"],
                        "RF recall": pc2["recall"], "RF F1": pc2["f1"]})
    A(table(pcd, "Table 2a. Per-class results of the two best five-class models."))
    A('<div class="row2">%s%s</div>' % (
        img(F / TAG / "report_cm_category__xgb.png", "100%", "Figure 2a. XGBoost, five classes."),
        img(F / TAG / "report_cm_category__rf.png", "100%", "Figure 2b. Random Forest, five classes.")))
    A("""<p><code>action</code> is perfectly separated by every tree model. The hard categories are
<code>benign</code> (recall 0.85&ndash;0.89, confused with reconnaissance and infection) and
<code>persistence</code> (only <code>backdoor_malware</code>, 50 test records, recall 0.58&ndash;0.60,
mostly predicted as infection). Weighted F1 is &ge; 0.98 for every model because
<code>action</code> holds 95.8% of the test records.</p>""")

    rare = pd.read_csv(d["disc"] / "q6_rare_class_f1.csv")
    short = {"SVM (LinearSVC, OvR)": "LinearSVC", "SVM (RBF SVC, OvO)": "RBF SVC",
             "XGBoost (GPU)": "XGBoost"}
    rare.columns = ["Class", "Train rows", "Test rows"] + [short.get(c, c) for c in rare.columns[3:]]
    rare_html = table(rare, "Table 3c. Per-class F1 of the eight rarest classes (34-class task). "
                      "Per-class precision, recall, F1 and support of every model and task: "
                      "results/final_n2m/*__per_class.csv; Random Forest: Appendix E.", nd=3)
    t3 = results_table(d, "attack_type")
    A("<h3 class='pb'>3.3 Task 3 &mdash; 34-class traffic/attack-type classification</h3>")
    A(table(t3, "Table 3. Task 3: 34-class traffic/attack-type classification results "
            "(proportions).", bold_max=list(t3.columns[1:])))
    tc = pd.read_csv(d["disc"] / "q3_top_pairs_count_rf.csv").head(10)
    tcd = pd.DataFrame({"True class": tc["true_class"], "Predicted as": tc["predicted_class"],
                        "Records": tc["records"], "Share of true class": tc["share_of_true_class"],
                        "Same category": tc["same_category"].map({True: "yes", False: "no"})})
    A(table(tcd, "Table 3a. Most frequent 34-class confusions, Random Forest (test records)."))
    tr = pd.read_csv(d["disc"] / "q3_top_pairs_rate_rf.csv").head(8)
    trd = pd.DataFrame({"True class": tr["true_class"], "Predicted as": tr["predicted_class"],
                        "Records": tr["records"], "Share of true class": tr["share_of_true_class"],
                        "Same category": tr["same_category"].map({True: "yes", False: "no"})})
    A(table(trd, "Table 3b. Largest 34-class confusions relative to the true-class size, "
            "Random Forest."))
    A(rare_html)
    A(img(F / TAG / "report_cm_attack_type__rf.png", "100%",
          "Figure 3. Random Forest, 34 classes, row-normalised confusion matrix. Classes are "
          "grouped by category (lines); cells with a share &ge; 0.05 are labelled. Vector "
          "graphic: zoom in for detail.", "full"))
    A(img(F / TAG / "report_cm_attack_type__xgb.png", "100%",
          "Figure 4. XGBoost, 34 classes, row-normalised confusion matrix.", "full pb"))

    bt = d["bt"].copy()
    bt["task"] = bt["task"].map(TASK_NAME)
    bt = bt[["task", "label", "val_score_baseline", "val_score_tuned", "gain", "n_configs",
             "tuning_rows"]]
    bt.columns = ["Task", "Model", "Baseline (val)", "Tuned (val)", "Gain", "Configs",
                  "Tuning rows"]
    A("<h3 class='pb'>3.4 Baseline vs. tuned configuration</h3>")
    A(table(bt, "Table 6. Validation score of the default (baseline) and the selected (tuned) "
            "configuration (binary: F1; otherwise macro F1). Selected hyperparameters: Appendix A."))

    t4 = d["sum"][~d["sum"]["label"].str.contains("reference")].copy()
    t4["o"] = t4["task"].map({t: i for i, t in enumerate(T.TASKS)})
    t4["m"] = t4["label"].map({T.LABELS[m]: i for i, m in enumerate(MODELS)})
    t4 = t4.sort_values(["o", "m"])
    t4d = pd.DataFrame({"Task": t4["task"].map(TASK_NAME), "Model": t4["label"],
                        "Train rows": t4["n_train_final"], "Train (s)": t4["fit_s"],
                        "Predict (s)": t4["predict_s"],
                        "Predict (ms/sample)": t4["predict_ms_per_sample"]})
    A("<h3>3.5 Timing</h3>")
    A(table(t4d, "Table 4. Timing results, one row per task&ndash;model pair (2M sample; "
            "test batch = 600,000 records, preprocessing included).",
            nd={"Train (s)": 1, "Predict (s)": 2, "Predict (ms/sample)": 4}))

    piv = lc.pivot_table(index=["task", "label"], columns="total_records", values="test_score")
    piv = piv.reset_index()
    piv["task"] = piv["task"].map(TASK_NAME)
    piv.columns = ["Task", "Model", "200K", "1M", "2M"]
    A("""<h3>3.6 Scaling experiment: 200K vs. 1M vs. 2M</h3>
<p>Each sample is a separate result set with its own tuning and its own test set (60K / 300K /
600K records drawn with the same policy), so points are not measured on identical test rows.
Larger samples help the models that can use them: Random Forest (34 classes 0.864 &rarr; 0.900),
XGBoost (0.866 &rarr; 0.884) and KNN (0.690 &rarr; 0.723). The RBF SVC cannot, because it stays at
20,000 training rows. LinearSVC and the Decision Tree lose slightly on the rare classes as their
share of the training set falls. 2M was the largest feasible sample: its complete run (tuning of all six
models and the final test evaluation) took 5.7 h of compute, 3.7 h of it in final evaluation, mostly
KNN prediction, whose cost grows with training size times test size. A 5M sample was estimated at
more than 20 h and was not attempted.</p>""")
    A(table(piv, "Table 5. Test score vs. sample size (binary: F1; otherwise macro F1)."))
    A(img(F / "learning_curve_score.png", "100%", "Figure 5. Test score of the tuned models vs. "
          "sample size. Each panel has its own y-range."))
    A(img(F / "learning_curve_fit_time.png", "100%", "Figure 6. Training time of the final model "
          "vs. sample size (log scale; the selected configuration may differ between sizes)."))
    A(img(F / "learning_curve_predict_time.png", "100%", "Figure 7. Prediction time on the test "
          "set vs. sample size (log scale; the test set grows with the sample)."))

    # ---- 4 discussion ----------------------------------------------------------
    A("<h2 class='pb'>4. Discussion</h2>")
    for i, (q, a) in enumerate(report_text.DISCUSSION, 1):
        A("<h3>Q%d. %s</h3>%s" % (i, html.escape(q), md(a)))
        if i == 5:
            A(img(F / "q5_complexity_sweep.png", "100%", "Figure 8. Model complexity vs. "
                  "training and validation macro F1 (pilot, 34 classes)."))
        if i == 7:
            q7 = pd.read_csv(d["disc"] / "q7_tradeoff.csv")
            q7["task"] = q7["task"].map(TASK_NAME)
            q7["pareto"] = q7["pareto"].map({True: "yes", False: ""})
            q7 = q7[["task", "label", "score", "predict_ms_per_sample", "pareto"]]
            q7.columns = ["Task", "Model", "Test score", "Predict (ms/sample)", "Pareto-optimal"]
            A(table(q7, "Table 7. Performance vs. inference time (test, 2M sample)."))

    A("""<h2>5. Conclusion</h2>
<p>On a 2-million-record, class-capped sample of the IoT flow data, gradient-boosted trees and
random forests are the most accurate models for all three targets (binary F1 0.998, five-class
macro F1 0.875, 34-class macro F1 0.900) and, together with the single Decision Tree, by far the
fastest at inference. Accuracy and weighted F1 close to 1 are driven by the flood attacks; the real difficulty lies in a small set of low-volume classes
(web attacks, backdoor malware, reconnaissance scans and benign traffic resembling them), which
only macro-averaged and per-class metrics reveal. Scaling decisions matter for distance and kernel
models in both accuracy and cost, and class weighting becomes essential as larger samples increase
the imbalance. Because the split is random at record level, all scores are optimistic with respect
to unseen devices, sessions or captures.</p>""")

    # ---- appendices ----------------------------------------------------------------
    hp = d["hp"]
    rows = []
    for k, v in hp.items():
        task, m = k.split("/")
        if m == "knn_unscaled":
            continue
        p = ", ".join("%s=%s" % (a, b) for a, b in v["params"].items())
        rows.append({"Task": TASK_NAME[task], "Model": T.LABELS[m], "Scaling": v["scaling"],
                     "Selected hyperparameters": p})
    A("<h2 class='pb'>Appendix A. Final hyperparameters (2M sample)</h2>")
    A(table(pd.DataFrame(rows), "Table A1. Selected configurations. Fixed settings: "
            "random_state=42; DT/SVM class_weight='balanced'; RF class_weight='balanced_subsample', "
            "n_jobs=8; XGBoost tree_method='hist', device='cuda', balanced sample_weight; "
            "LinearSVC dual=False, tol=1e-4, max_iter=5000, OvR n_jobs=8; RBF SVC cache_size=1000. "
            "Pilot and 1M configurations: results/final_{pilot,n1m}_hyperparameters.json."))

    c = d["counts"].copy()
    c = c[["attack_step", "train", "val", "test"]].reset_index()
    c = c.merge(d["s3"][["train_before", "train_after", "test_before", "test_after"]],
                left_on="attack_name", right_index=True)
    c.columns = ["Class", "Category", "Train", "Val", "Test", "Full train before",
                 "Full train after", "Full test before", "Full test after"]
    c["o"] = c["Category"].map({s: i for i, s in enumerate(L.STEP_ORDER)})
    c = c.sort_values(["o", "Class"]).drop(columns="o")
    tot = {"Class": "<strong>total</strong>", "Category": ""}
    for col in c.columns[2:]:
        tot[col] = c[col].sum()
    c = pd.concat([c, pd.DataFrame([tot])], ignore_index=True)
    A("<h2 class='pb'>Appendix B. Record counts per class</h2>")
    A(table(c, "Table B1. Records per class: full files before and after cleaning "
            "(duplicates and train/test overlap removed) and the train / validation / test "
            "partitions of the 2M sample. Counts of the five-class and binary targets follow "
            "from the category column. Pilot and 1M: results/step45_{pilot,n1m}_class_counts.csv.",
            cls="dense"))

    pk = pd.Series(env["packages"]).reset_index()
    pk.columns = ["Package", "Version"]
    A("<h2 class='pb'>Appendix C. Reproducibility</h2>")
    A("""<ul class="small">
<li><strong>Random seeds:</strong> <code>RANDOM_STATE = 42</code> for numpy, Python, every
scikit-learn estimator, XGBoost, the validation split and stratified subsets; per-class sampling
streams <code>default_rng([42, class_code])</code> (test sample: seed 43).</li>
<li><strong>Code:</strong> <code>src/</code> (one script per step), orchestrated and documented by
<code>notebooks/iot_attack_detection.ipynb</code>; with <code>RUN_EXPERIMENTS = True</code> the
notebook re-runs the complete pipeline (about 8 h; every result is written to
<code>results/runs/</code> as soon as it is finished and existing results are skipped).</li>
<li><strong>Hardware/OS:</strong> %s; %d cores / %d threads; %.1f GB RAM; %s; %s %s; Python %s.</li>
</ul>""" % (cpu["processor"], cpu["physical_cores"], cpu["logical_cores"],
            env["memory"]["total_gb"], env["gpu"], env["os"]["system"], env["os"]["release"],
            env["python"]["version"]))
    A(table(pk, "Table C1. Package versions.", cls="narrow"))

    dg = d["diag"]
    dg = dg[dg["n_train"] == 119000][["description", "fit_s", "predict_s", "macro_f1",
                                       "n_iter_max", "convergence_warnings"]].sort_values("fit_s")
    dg.columns = ["Variant (34 classes, 119,000 training rows)", "Fit (s)", "Predict (s)",
                  "Macro F1 (val)", "Max. iterations", "Convergence warnings"]
    A("<h2>Appendix D. SVM formulation study (pilot)</h2>")
    A(table(dg, "Table D1. SVM variants on the pilot. Baseline LinearSVC with StandardScaler: "
            "636 s, macro F1 0.508.", nd=3))

    pe = pd.read_csv(R / ("final_%s" % TAG) / "attack_type__rf__per_class.csv")
    pe["o"] = pe["class"].map(lambda x: (L.STEP_ORDER.index(L.ATTACK_STEPS[x]), x))
    pe = pe.sort_values("o").drop(columns="o")
    pe.insert(1, "category", pe["class"].map(L.ATTACK_STEPS))
    pe.columns = ["Class", "Category", "Precision", "Recall", "F1", "Support"]
    A("<h2 class='pb'>Appendix E. Per-class results, Random Forest, 34 classes</h2>")
    A(table(pe, "Table E1. Per-class precision, recall, F1 and test support (2M sample).",
            nd=3, cls="dense"))

    A("""<h2>References</h2>
<ol class="refs">
<li>Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023).
CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment.
<em>Sensors</em>, 23(13), 5941. https://doi.org/10.3390/s23135941</li>
<li>Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. <em>Journal of Machine
Learning Research</em>, 12, 2825&ndash;2830.</li>
<li>Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <em>Proceedings of the
22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em>, 785&ndash;794.</li>
<li>Williams, C. K. I., Seeger, M. (2001). Using the Nystr&ouml;m method to speed up kernel machines.
<em>Advances in Neural Information Processing Systems</em>, 13, 682&ndash;688.</li>
<li>Libraries used without modification: pandas, NumPy, SciPy, pyarrow, matplotlib, seaborn,
joblib (versions in Appendix C). No external code was copied; all project code was written for
this assignment.</li>
</ol>""")
    return "\n".join(parts)


CSS = """
@page { size: A4; margin: 17mm 15mm 18mm 15mm;
  @bottom-center { content: counter(page); font: 8.5pt 'Segoe UI', Arial, sans-serif; color: #777; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Cambria, Georgia, 'Times New Roman', serif; font-size: 10.3pt; line-height: 1.42;
  color: #111; max-width: 180mm; margin: 0 auto; }
h1 { font-size: 20pt; margin: 0 0 4pt; line-height: 1.2; }
h2 { font-size: 13.5pt; margin: 16pt 0 6pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; }
h2, h3 { font-family: 'Segoe UI', Arial, sans-serif; break-after: avoid; }
p { margin: 4pt 0 6pt; text-align: justify; hyphens: auto; }
ul { margin: 4pt 0 6pt 0; padding-left: 16pt; } li { margin-bottom: 3pt; }
.small, .small li { font-size: 9.4pt; }
.title { border-bottom: 2px solid #2a78d6; padding-bottom: 8pt; margin-bottom: 8pt; }
.title .sub { font-size: 11pt; color: #333; margin: 0; text-align: left; }
.title .meta { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.5pt; color: #555; margin: 4pt 0 0; }
.abstract { background: #f4f7fb; border-left: 3px solid #2a78d6; padding: 2pt 10pt 4pt; margin: 8pt 0; }
.abstract h2 { border: none; margin-top: 6pt; font-size: 11.5pt; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.9pt; background: #f2f2f0;
  padding: 0 2px; border-radius: 2px; }
.tbl { margin: 8pt 0 10pt; break-inside: avoid; }
.tbl.dense, .tbl.pb { break-inside: auto; }
table { border-collapse: collapse; width: 100%; font-family: 'Segoe UI', Arial, sans-serif;
  font-size: 8.4pt; }
.dense table { font-size: 7.6pt; }
.narrow table { width: 50%; }
caption { caption-side: top; text-align: left; font-size: 8.8pt; font-weight: 600;
  margin-bottom: 3pt; color: #222; }
th.num { text-align: right; }
th { text-align: left; border-top: 1.2px solid #222; border-bottom: 0.8px solid #222;
  padding: 3pt 5pt; font-weight: 600; vertical-align: bottom; }
td { padding: 2.2pt 5pt; border-bottom: 0.4px solid #ddd; vertical-align: top; }
tbody tr:last-child td { border-bottom: 1.2px solid #222; }
td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
thead { display: table-header-group; } tr { break-inside: avoid; }
.tnote { font-size: 8.4pt; color: #444; margin-top: 2pt; }
.tag { font-size: 7pt; color: #1d5fae; border: 0.6px solid #1d5fae; border-radius: 3px;
  padding: 0 3px; margin-left: 3px; white-space: nowrap; }
.muted { color: #666; }
figure { margin: 8pt 0 10pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.6pt; color: #333;
  margin-top: 3pt; text-align: left; }
.row2 { display: flex; gap: 10pt; align-items: flex-start; }
.row2 figure { flex: 1; }
.pb { break-before: page; }
figure.full img { max-height: 235mm; width: auto !important; }
.refs li { font-size: 9.4pt; margin-bottom: 4pt; }
"""


def chrome() -> str:
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if Path(p).exists():
            return p
    found = shutil.which("chrome") or shutil.which("msedge")
    if not found:
        raise SystemExit("no Chrome/Edge found for PDF printing")
    return found


def main() -> None:
    d = load()
    body = build(d)
    doc = ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
           "<title>IoT Network Attack Detection Using Machine Learning</title>"
           "<style>%s</style></head><body>%s</body></html>" % (CSS, body))
    OUT.mkdir(exist_ok=True)
    html_path = OUT / "report.html"
    html_path.write_text(doc, encoding="utf-8")
    pdf_path = OUT / "report.pdf"
    subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--print-to-pdf=%s" % pdf_path, html_path.resolve().as_uri()],
                   check=True, capture_output=True, timeout=300)
    print("wrote", html_path, "and", pdf_path, "(%.1f MB)" % (pdf_path.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
