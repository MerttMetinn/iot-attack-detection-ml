"""Narrative text shared by the notebook and the PDF report (single source).

The numbers quoted here are those of the recorded run (results/ as committed):
largest sample = 2,000,000 records (tag ``n2m``) unless stated otherwise.
All metric values are proportions in [0, 1].
"""

DISCUSSION = [
    ("Which model performs best for each task? Is the same model best for all three?",
     """On the 2M-record sample, **XGBoost** gives the best test score for the binary task
(F1 0.9984) and the five-class task (macro F1 0.8751), and **Random Forest** for the
34-class task (macro F1 0.9002, XGBoost 0.8835). So the best model is not the same for
all three targets, although the two tree ensembles are always the top two and the gap
between them is small: in the binary task XGBoost, Random Forest and the Decision Tree
lie within 0.0013 F1 of each other, and on the *validation* set Random Forest is even
marginally ahead (0.9936 vs. 0.9933). Differences of this size are within sampling noise
and should not be read as a ranking. What is robust is the gap between the tree-based
models and the distance/kernel models: on the 34-class task KNN reaches 0.72 and both
SVMs about 0.60 macro F1."""),

    ("How does performance change as the target becomes more detailed? Why are metric "
     "values across target definitions not identical prediction problems?",
     """Scores fall as the target becomes finer: the best model reaches F1 0.998 on the binary
task, macro F1 0.875 on five categories and 0.900 on 34 types (Random Forest; for XGBoost
0.875 -> 0.884, for the SVMs 0.55-0.64 -> 0.59-0.60). The numbers are not comparable across
targets for several reasons. (i) They are different metrics: binary F1 is computed for the
Attack class only, the multiclass scores are unweighted means over 5 or 34 classes.
(ii) The class balance differs: in the test set 97.6% of the records are attacks, so a
binary F1 near 1 is easy to reach, while the macro average gives the 50-record
`persistence` category (only `backdoor_malware`) the same weight as the 574,550-record
`action` category. (iii) The error sets differ: a 34-class error between two
reconnaissance scans is not an error at all in the five-class task, whereas the binary
task ignores every confusion between attack types. (iv) The category labels are a manual
grouping chosen for this assignment, not a property of the traffic, so a category can
group behaviourally dissimilar attacks (`infection` contains web attacks and spoofing).
The 34-class macro F1 can therefore even exceed the five-class one (Random Forest
0.900 vs 0.865): the five-class average is dominated by two hard categories
(`benign` recall 0.85, `persistence` recall 0.58), while the 34-class average is lifted by
the many DDoS/DoS/Mirai classes that are almost perfectly separable."""),

    ("Which attack types are most frequently confused in Task 3? Do the confusions "
     "disappear in the five categories?",
     """By number of records (Random Forest, 2M test set) the largest confusions are
`benign` -> `recon-osscan` (677), `benign` -> `dns_spoofing` (390),
`benign` -> `recon-portscan` (250), `mitm-arpspoofing` -> `dns_spoofing` (216) and the two
directions between `recon-osscan` and `recon-portscan` (136 and 106). Relative to the size of
the true class, the rare web and malware attacks are the most affected:
`sqlinjection` -> `recon-portscan` (21% of its test records), `commandinjection` ->
`recon-hostdiscovery` (17%), `uploading_attack` (14%), `browserhijacking` (13%) and
`backdoor_malware` (12%) -> `recon-hostdiscovery`. XGBoost shows the same pairs.
Only **25%** of all 34-class errors of Random Forest (XGBoost 27%) stay inside one
category; those disappear when the types are grouped (e.g. `recon-osscan` <->
`recon-portscan`, `mitm-arpspoofing` -> `dns_spoofing`). The remaining three quarters cross
category borders and survive the grouping: the dedicated five-class Random Forest still
labels 9.5% of benign records as reconnaissance and 5.5% as infection, and 30% of the
`persistence` records as infection. Collapsing the 34-class predictions to categories gives
the same picture (benign recall 0.885, persistence 0.62). Grouping therefore removes the
fine-grained confusions between similar scans, but not the underlying problem that low-
volume reconnaissance, spoofing and web-attack flows look like benign traffic."""),

    ("How does feature scaling affect KNN and SVM?",
     """All features are non-negative and heavily right-skewed (skewness up to 345,
`header_length` up to 9.8e6), so their raw ranges differ by up to seven orders of
magnitude. On the pilot validation set (34-class macro F1) the unscaled RBF SVC collapses
to 0.012: with `gamma="scale"` the kernel is dominated by a few huge-range columns. With
StandardScaler it reaches 0.566, with signed log1p + StandardScaler 0.628. For LinearSVC
scaling is also a matter of *cost*: with StandardScaler the primal solver needed thousands
of iterations (636 s for 119,000 rows), with a QuantileTransformer 43 iterations (31 s)
and a higher macro F1 (0.508 -> 0.678), because quantile mapping removes the outliers that
make the problem ill-conditioned. KNN behaves differently: it is best *unscaled*
(34-class validation macro F1 0.774 vs. 0.683 Standard, 0.666 log1p, 0.725 Quantile), and
the unscaled reference model keeps that lead on the test set (1M sample, 34 classes:
0.743 vs. 0.706; the reference was not repeated at 2M to save 2.75 h of KNN prediction). Our interpretation, not a tested claim: in raw units the distance is
dominated by a few large-range, highly discriminative columns, which acts as an implicit
feature weighting, whereas any scaler gives all 46 columns, including 12 quasi-constant
ones, the same weight. Because the assignment requires scaling for KNN and SVM, the final
pipelines use the best *scaled* option per family (KNN and LinearSVC: Quantile, RBF SVC:
log1p + Standard), all fitted on training rows only."""),

    ("How do hyperparameter choices influence overfitting, generalization and "
     "computational cost?",
     """The complexity sweeps on the pilot (complexity-sweep figure:
`figures/q5_complexity_sweep.png`) show the classic patterns. A Decision
Tree without a depth limit fits the training rows perfectly (macro F1 1.000, 8,512 leaves)
while validation stops at 0.868; up to depth 16 the two curves coincide (no overfitting,
but underfitting: 0.73). KNN with k = 1 memorises the training set (1.000) and a larger
k narrows the gap at the price of rare-class recall (validation 0.728 at k = 1 -> 0.683 at
k = 51). For the RBF SVC a larger `gamma` makes the kernel more local: training macro F1 rises
from 0.65 to 0.96 while validation peaks at gamma = 0.05 (0.664) and drops to 0.55 at
gamma = 5. Tuning gains on validation (2M) were largest for the models whose defaults are
far from their optimum: RBF SVC +0.045 (34 classes), Random Forest +0.046, KNN +0.014; the
Decision Tree and LinearSVC defaults were already optimal (gain <= 0.003). Cost follows
complexity: on the same 300,000 tuning rows the selected Random Forest (300 trees,
`max_features=0.5`) trains in 103 s against 11 s for the 100-tree `sqrt` baseline (+0.046
macro F1 for 9x the cost), and 582 s when refitted on all 1.19M training rows; 500 boosting
rounds of depth 10 cost XGBoost 150 s; for LinearSVC a smaller `C` (stronger
regularisation) converges faster (291 s at C = 0.01 vs. 375 s at C = 100 on 1.19M rows). For KNN the cost is
entirely at prediction time and grows with the training set (3.6 ms per record at 2M).
In this dataset the most expressive settings (unlimited depth, many trees) still generalise
best on validation, because most classes are close to deterministic functions of the
features; the overfitting cost shows up as model size and time rather than as lower
validation scores."""),

    ("What do macro F1 and weighted F1 reveal about minority-class performance?",
     """Weighted F1 averages per-class F1 with the class support as weight, so it is dominated by
the `action` category, which holds 95.8% of the five-class test records (DDoS, DoS and Mirai
floods that every model separates almost perfectly). As a result weighted F1 is between
0.98 and 0.996 for *every* model on the five-class task, including LinearSVC, whose macro
F1 is only 0.545 (gap 0.436). Macro F1 gives each class the same weight and therefore
exposes the rare classes: on the 34-class task the seven rarest classes
(750-3,485 training rows, 50-75 test rows) obtain F1 0.68-0.78 with Random Forest, 0.50-0.57
with the Decision Tree, 0.12-0.38 with KNN and below 0.12 with both SVMs (`uploading_attack`
0.008 and 0.000). Accuracy hides this in the same way (34-class accuracy 0.946 for
LinearSVC). The macro-weighted gap is therefore a compact indicator of how much a model
relies on the frequent classes; it is smallest for Random Forest (0.094 on 34 classes) and
largest for the SVMs (0.26-0.44). Two caveats: per-class F1 on 50 test records is noisy
(one record = 2 recall points), and the training set is class-capped while the test set
keeps the natural mix, so precision on rare classes is measured against far more
negatives than the model saw during training."""),

    ("Which model offers the best balance between predictive performance and inference "
     "time for each task?",
     """Per-record prediction time on the 2M test set (one batch, pipeline included, 8 CPU
workers or GPU for XGBoost): the tree models need 0.0004-0.012 ms, LinearSVC 0.004-0.006 ms,
RBF SVC 0.2-0.8 ms and KNN 3.6-4.7 ms. On the Pareto front (no other model both faster and
better) are: binary - XGBoost alone (best F1 and 0.0009 ms); five-class - XGBoost (0.875,
0.0013 ms) and the Decision Tree (0.810, 0.0004 ms); 34-class - Random Forest (0.900,
0.012 ms), XGBoost (0.884, 0.006 ms) and the Decision Tree (0.840, 0.0005 ms). XGBoost is the
best overall compromise: within 0.017 macro F1 of the best model on 34 classes at half the
Random Forest latency and a quarter of its training time. A single Decision Tree is the
choice when latency or model transparency dominate. KNN and RBF SVC are dominated in every
task: they are both slower by two to four orders of magnitude and less accurate."""),

    ("What limitations does random row-based splitting introduce for network traffic? How "
     "could device-, session-, capture- or time-based evaluation be stronger?",
     """The supplied train/test partition and our validation split are random at the level of
individual flow records. Records of the same capture, attack run, session and device
therefore appear on both sides. We removed exact duplicates across partitions (11 test
rows), but near-duplicates remain: consecutive windows of one flood differ only slightly
in their statistics, so the test set largely measures *interpolation* within attack runs
the model has already seen, not detection of a new run, a new device or a new network.
Features such as `iat`, `rate` or `header_length` can additionally encode
capture-specific conditions (testbed timing, link speed) rather than attack behaviour.
The scores reported here are therefore optimistic upper bounds. Stronger protocols would
hold out whole groups: **capture-based** (all flows of a pcap file in one partition),
**session/flow-based** (all windows of a connection together), **device-based**
(leave-devices-out, testing on IoT devices never seen in training) and **time-based**
(train on earlier captures, test on later ones, which also exposes concept drift). These
require group or timestamp metadata that the provided CSV files do not contain; with it,
`GroupKFold` or a forward-chaining split would replace the stratified random split. Our
own sampling adds a further limitation: training uses a class-capped subset of 4.3% of the
training partition (rare classes complete, frequent classes capped), so results describe
models trained on a rebalanced sample and evaluated on the natural class mix."""),
]
