"""Render the academic report and vector figures from regenerated aggregate metrics."""
from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results/metrics"
OUT = Path(__file__).with_name("BayesGuard.pdf")
W, H = A4
L, R = 45, W - 45
B = "Helvetica-Bold"
F = "Helvetica"
NAVY, TEAL, BLUE = "#142E47", "#00796B", "#4169A3"
GRAY, PALE, INK = "#536A7A", "#EBF4F4", "#233D50"
c = Canvas(str(OUT), pagesize=A4)
c.setTitle("BayesGuard | Fault diagnosis and maintenance under uncertainty")
c.setAuthor("BayesGuard project")
c.setCreator("BayesGuard report builder")
c.setSubject("Bayesian diagnosis of a hydraulic test rig")


def read(name):
    return pd.read_csv(METRICS / (name + ".csv"))


def text(x, y, value, size=11, font=F, color=INK, right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    (c.drawRightString if right else c.drawString)(x, H-y, str(value))


def box(x, top, width, height, color):
    c.setFillColor(HexColor(color))
    c.rect(x, H-top-height, width, height, stroke=0, fill=1)


def page(num, label, title):
    if num > 1:
        c.showPage()
    box(0, 0, W, 6, TEAL)
    text(L, 39, "BAYESGUARD   /   APPLIED ARTIFICIAL INTELLIGENCE", 9, B, TEAL)
    text(R, 39, label.upper(), 9, B, GRAY, True)
    box(L, 787, R-L, 1, "#CDDDE2")
    text(L, 806, "Hydraulic condition monitoring    /    Academic research report", 9, F, GRAY)
    text(R, 806, f"{num:02d}   /   08", 9, B, TEAL, True)
    text(L, 87, title, 24, B, NAVY)


def para(y, value, size=11, color=INK):
    for line in simpleSplit(value, F, size, R-L):
        text(L, y, line, size, F, color)
        y += size * 1.42
    return y + 9


def heading(y, title):
    text(L, y, title, 14, B, TEAL)


def table(y, labels, rows, first=135, step=24):
    width = (R-L-first) / (len(labels)-1)
    for i, row in enumerate([labels, *rows]):
        top = y+i*step
        box(L, top, R-L, step, NAVY if i == 0 else (PALE if i % 2 else "#F6F9FA"))
        for k, val in enumerate(row):
            x = L+9 if k == 0 else L+first+width*k-9
            text(x, top+step/2+3.5, val, 10, B if not i or not k else F,
                 "#FFFFFF" if not i else INK, k != 0)


def bars(y, names, first, second, caption, labels=("V1", "V2")):
    """Paired percentage bars, zero baseline and direct numeric labels."""
    text(L, y, caption, 11, B, NAVY)
    for j, color in enumerate([BLUE, TEAL]):
        x = R - 114 + j*60
        box(x, y-9, 10, 9, color)
        text(x+15, y, labels[j], 9, B, color)
    for i, name in enumerate(names):
        top = y+17+i*44
        text(L, top+18, name, 10, B)
        for j, data in enumerate([first, second]):
            pos = top+j*15
            box(L+107, pos, 333, 11, "#E6EDF1")
            box(L+107, pos, 333*data[i], 11, [BLUE, TEAL][j])
            text(R, pos+9, f"{data[i]:.1%}", 9, B, [BLUE, TEAL][j], True)


def pct(x):
    return f"{x:.2%}"


targets = ["cooler", "valve", "pump", "accumulator"]
names = [n.title() for n in targets]
diagnosis = read("diagnosis")
test = diagnosis.groupby("missing").mean(numeric_only=True)
cost = read("maintenance")
cv = read("severity_cv")
primary = cv[cv.gap.eq(0)]
complete = primary[primary.dropout.eq(0)]
comp = complete.groupby(["model", "component"]).mean(numeric_only=True)
pair = primary.groupby(["model", "dropout"]).mean(numeric_only=True)
models = ["V1", "V2 severity"]
summary = [pair.loc[m, 0.0] for m in models]
v1, v2 = summary
gain = 1 - v2.cost/v1.cost

page(1, "Overview", "BayesGuard")
text(L, 119, "Bayesian fault diagnosis and maintenance decisions", 18, B, NAVY)
text(L, 143, "under incomplete sensor evidence", 18, B, NAVY)
heading(189, "Abstract")
para(214, "How much can a maintenance agent infer when readings disappear? We studied 2,205 cycles from a hydraulic test rig [1]. A joint Bayesian network (V1) estimates four component conditions. A second design (V2) learns a separate severity tree for each component. Both choose actions by minimizing expected simulated loss.")
para(299, f"On 331 held-out cycles, V1 reached {pct(test.iloc[0].f1)} macro fault F1. A separate five-fold development comparison favored V2 on average. Its performance advantage was smaller for decisions than for fault detection. The recording schedule made some labels predictable even without sensor measurements.")
box(L, 381, R-L, 88, NAVY)
for j, (value, label) in enumerate([(pct(v2.f1), "V2 fault F1"), (pct(v2.severity_accuracy), "V2 severity accuracy"), (pct(gain), "Mean cost reduction")]):
    text(L+15+j*166, 421, value, 23, B, "#FFFFFF")
    text(L+15+j*166, 446, label, 10, F, "#BFE9E6")
para(490, "These three estimates use paired development folds. The cost comparison uses V1 as its baseline. All cost figures are in simulated units.", 10, GRAY)
heading(559, "Main finding")
para(585, "Valve diagnosis improved sharply when the model could select one-second pressure and flow windows. Cooler detection was already easy, but estimating cooler severity remained consequential. A correct fault flag alone cannot determine whether inspection or replacement is preferable.")
heading(681, "Scope")
para(707, "The system estimates current condition. It does not estimate remaining useful life, establish real maintenance savings or control equipment. The dashboard illustrates model behavior on recorded examples.")

page(2, "Data and study design", "What counts as an unseen case?")
para(122, "The UCI hydraulic dataset [1] records 60-second cycles from one test rig. The 17 sensor channels span three sampling rates. Each file uses the same row position as the cycle identifier. Shape checks cannot identify a silently reordered file.")
table(187, ["Channels", "Rate", "Samples per cycle"], [
    ("PS1-PS6, EPS1", "100 Hz", "6,000"),
    ("FS1, FS2", "10 Hz", "600"),
    ("TS1-TS4, VS1, CE, CP, SE", "1 Hz", "60")], 218)
heading(321, "Partition before learning")
para(347, "Each combination of cooler, valve, pump and accumulator labels belongs to exactly one partition, even when it recurs. A seeded search balances marginal class shares. The stability flag stays outside the inputs. Labels define groups and supervised targets only.")
manifest = pd.read_csv(ROOT / "data/splits.csv")
table(421, ["Partition", "Cycles", "Combinations", "Share"], [
    (name.title(), len(g), g.group_id.nunique(), pct(len(g)/len(manifest)))
    for name in ("train","validation","test") for g in [manifest[manifest.split.eq(name)]]])
heading(555, "Two distinct evaluation questions")
para(581, "The original test measures V1 on unseen combinations. The final 441 cycles all have healthy coolers, so a chronological holdout of that size could not measure cooler fault recall.")
para(649, "After seeing the original results, we compared alternatives using 1,874 development cycles in 116 groups. Each group appears in one of five evaluation folds. All cuts, rankings and fitted probabilities are learned again inside each fold. V2 has no independent confirmation set. The earlier V1 structure reflects prior work on the development data.")

page(3, "Methods", "From readings to severity")
heading(128, "V1   /   Joint Bayesian network")
para(155, "We computed cycle mean, population standard deviation and range for each channel. The resulting 51 summaries contained no missing values. Training tertiles discretized the selected readings. The graph factors into four independent component priors and four conditional sensor distributions.")
table(247, ["Observed variable", "Condition parents"], [
    ("TS4 mean temperature", "Cooler"),
    ("FS1 mean flow", "Cooler, pump, valve"),
    ("PS1 mean pressure", "Cooler, pump, accumulator"),
    ("PS2 pressure spread", "Cooler, valve, accumulator")], 198)
para(395, "For state s and parent combination u we use P(s | u) = (count(s, u) + 1) / (count(u) + K), with K possible states. Six of 123 sensor parent configurations were unseen. Each gets a uniform distribution over the three bins. Training data retained 0.126 nats of conditional mutual information between pressure summaries, so confidence may be overstated.")
heading(507, "V2   /   Tree-augmented severity models")
para(534, "Following the tree-augmented Naive Bayes formulation [2], each component has a multiclass severity variable and four dependent features. The tree connects predictors by a maximum spanning tree of conditional mutual information given severity. Every feature also depends on severity.")
para(621, "Each channel contributes one selected summary from 60 one-second means, a full-cycle mean, standard deviation and range. Selection uses mutual information with the target. Quantile cuts give up to six bins. Add-one smoothing keeps the tables defined when training counts are sparse.")
para(710, "Four separate trees support additive decisions. They do not identify the joint probability of simultaneous faults across components.", 10, GRAY)

page(4, "Inference and decisions", "Reasoning with incomplete evidence")
heading(126, "Exact and approximate inference")
para(151, "V1 restricts factors to observed bins, multiplies the factors containing each hidden variable, sums it out and normalizes the query distribution. Unobserved sensor leaves sum to one. V2 sums its small joint tables over missing dimensions, including hidden parents of observed features.")
para(238, "Likelihood weighting samples hidden states and weights each draw by the likelihood of the observations. We compared V1 with exact elimination on all 256 combinations of absent or three-bin readings. Five seeds per budget yield 3,840 runs. The table reports absolute errors over 14 probabilities and median query times.")
inference = read("inference")
table(320, ["Samples", "Mean error", "Worst error", "Sampled", "Exact"], [
    (f"{n:,}", f"{r.mae.mean()*100:.2f} pp", f"{r.worst.max()*100:.2f} pp",
     f"{r.lw_ms.median():.3f} ms", f"{r.exact_ms.median():.3f} ms")
    for n, r in inference.groupby("samples")], 107)
para(443, "Errors are percentage points against the exact model. Timings vary by machine. Exact inference is practical at this scale. Agreement alone says nothing about the quality of diagnosis.", 10, GRAY)
heading(514, "Choosing an action")
para(539, "Healthy, mild, severe and near-failure conditions incur simulated losses of 0, 500, 1,200 and 2,000 units. Let L be the posterior mean loss. The agent takes the minimum of L for continuing, 100 + 0.35L for inspection with corrective work, and 700 for replacement. Effects on the next cycle are outside the model.")
para(627, "For each missing channel the agent averages the reoptimized cost over its possible bins. It subtracts that average and the acquisition fee from current minimum cost. It requests only a reading with positive net value. V2 adds expected savings across components and charges a channel once.")
para(716, "Example: V1 with high TS4 and low FS1 assigns PS1 a gross value of 1.68 units. PS2 leaves every action unchanged. If PS1 costs two units, neither reading pays for itself.", 10, GRAY)

page(5, "Original test set", "V1 under simulated sensor outages")
para(122, "For each of the four channels, assume independent dropout with probability p. A specific mask with k missing channels has weight p to the power k times (1 - p) to the power 4 - k. We integrate over all 16 masks and apply identical evidence to each policy.")
heading(213, "Full evidence   /   331 held-out cycles")
table(231, ["Component", "Precision", "Recall", "Fault F1", "Brier"], [
    (r.component.title(), pct(r.precision), pct(r.recall), pct(r.f1), f"{r.brier:.4f}")
    for r in diagnosis[diagnosis.missing.eq(0)].itertuples()], 133)
para(378, "A fault is any nonhealthy code. At a posterior threshold of 0.5 we pool weighted confusion counts per component before computing F1. Macro scores average the four components equally. The Brier score is mean squared probability error. Lower is better.", 10, GRAY)
d = diagnosis.pivot(index="component", columns="missing", values="f1").loc[targets]
bars(463, names, d[0].tolist(), d[.5].tolist(), "Figure 1    Fault F1 by dropout probability", ("0%", "50%"))
para(684, f"Macro F1 fell from {pct(test.iloc[0].f1)} to {pct(test.iloc[-1].f1)}. At 50% dropout valve recall was 43.16%. Accumulator F1 rose as predictions shifted toward the majority fault class. A single aggregate score can obscure these changes.")

page(6, "Development comparison", "Where V2 improves the decision")
para(122, "We refitted both models on the same grouped folds, holding out complete condition combinations. Each row below averages over folds with all readings available. The severity metric requires the most probable code to equal the observed code.")
bars(204, names, *[[comp.loc[m, t].severity_accuracy for t in targets] for m in models],
     "Figure 2    Exact severity classification accuracy")
table(414, ["Component", "V1 fault F1", "V2 fault F1", "V1 cost", "V2 cost"], [
    (name.title(), *[pct(comp.loc[m, name].f1) for m in models],
     *[f"{comp.loc[m, name].cost:.2f}" for m in models]) for name in targets])
para(565, "Valve diagnosis benefited from short pressure and flow windows. The cooler tells a different story. Its binary F1 improved, yet more severity errors raised the simulated cost. Pump F1 also fell slightly. A high fault score alone is insufficient grounds to change an operating policy.")
heading(666, "Calibration")
para(692, f"Mean binary Brier score fell from {v1.brier:.4f} to {v2.brier:.4f}. The weighted absolute gap between predicted risk and observed frequency across ten equal-width bins fell from {v1.ece:.4f} to {v2.ece:.4f}. Severity calibration remains unverified.")

page(7, "Robustness", "How stable are the improvements?")
rates = [0, .1, .3, .5]
bars(131, [f"{r:.0%} missing" for r in rates],
     *[[pair.loc[m, r].f1 for r in rates] for m in models],
     "Figure 3    Macro fault F1 across paired folds")
heading(354, "Simulated cost per cycle")
table(372, ["Dropout", "V1", "V2", "Reduction"], [
    (f"{r:.0%}", *[f"{pair.loc[m,r].cost*4:,.2f}" for m in models],
     pct(1 - pair.loc[models[1],r].cost/pair.loc[models[0],r].cost)) for r in rates])
para(520, "The agent chooses actions before scoring them against actual condition codes. Costs sum the four component actions without optional acquisition fees. V2 reduced full-evidence cost in four of five folds. Fold 2 favored V1. The remaining difference depends on assumed loss levels and inspection effectiveness.")
heading(620, "Fixed policies on the original test")
r = cost.iloc[0]
para(649, f"With all readings, V1 cost {r.agent:,.2f} units per cycle against {r.threshold:,.2f} for a fixed rule that inspects above or at 50% fault probability and continues otherwise. Inspecting every component cost {r.inspect_all:,.2f}. These are simulation outputs. The pump loss scale always makes inspection cheaper than replacement.")
para(737, "Do not compare V2 development costs directly with V1 test costs. Their case mix differs.", 10, GRAY)

page(8, "Discussion and references", "What the results can support")
heading(125, "Recording order remains a confounder")
grouped = read("grouped_cv")
control = grouped.query("model == 'ID control' and component == 'cooler'").f1.mean()
para(152, f"Copying the nearest training label by cycle number alone gave {pct(control)} cooler F1 across development folds. IDs never enter the diagnostic models. The result shows how predictably the rig moved through cooler conditions. Temperature may identify operating blocks as well as the fault itself.")
gap = cv[(cv.gap == 10) & (cv.dropout == 0)].groupby("model").f1.mean()
para(238, f"Removing training cycles within ten positions of each held-out cycle gave {pct(gap['V1'])} macro F1 for V1 and {pct(gap['V2 severity'])} for V2. This check reduces short-range overlap but cannot remove the longer recording schedule.")
heading(327, "Comparison with conventional classifiers")
baseline = grouped.groupby("model").f1.mean()
para(354, f"The earlier binary study reached {pct(baseline['Naive Bayes'])} macro F1 with categorical Naive Bayes, {pct(baseline['Decision Tree'])} with a decision tree and {pct(baseline['Random Forest'])} with a random forest. Those classifiers used summaries chosen for a binary target. The severity experiment changes the target and feature selection. Small score differences cannot isolate the value of the graph structure.")
heading(468, "Recommendation")
para(495, "Retain V1 as the reference and use V2 for comparative simulation. Test both on an independent rig with reordered conditions, correlated outages and measured repair costs. Report uncertainty by experimental run. Repeated cycles from one rig are not independent replications.")
heading(596, "References and reproducibility")
para(620, "[1] Helwig, N., Pignanelli, E. and Schütze, A. (2015). Condition monitoring of hydraulic systems. UCI Machine Learning Repository. doi:10.24432/C5CW21. CC BY 4.0.", 10)
para(670, "[2] Friedman, N., Geiger, D. and Goldszmidt, M. (1997). Bayesian network classifiers. Machine Learning 29, 131-163. doi:10.1023/A:1007465528199.", 10)
text(L, 724, "Code, run instructions and validation checks", 11, B, TEAL)
url = "https://github.com/tassicko/bayesguard"
text(L, 747, url, 11, F, BLUE)
c.linkURL(url, (L, H-751, L+250, H-730))
c.save()
