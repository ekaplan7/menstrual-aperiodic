"""
mechanism3.py -- Does the aperiodic exponent differ by HC FORMULATION, compared with naturally cycling women?

Newer version of mechanism2.py (sections B/C), rewritten for the refit outputs from menstrual-analysis.ipynb
(1-100 Hz bandpass, fixed-mode fit 3-40 Hz, 2 s and 4 s epochs, eyes-open primary).
Cycle phase is NOT used anywhere here (phase in HC users is only a self-report estimate).

Groups (current HC use comes from participants.tsv `group`: 1 = current HC, 2 = past HC, 3 = never; formulation
comes from hc_usage.tsv `main_prev`: 1 = progestin-only, 2 = combined / estrogen-containing):
    Naturally cycling         group 2 + 3  (past + never users; NOT currently on HC)
    HC progestin-only         group 1, main_prev == 1
    HC combined (estrogen)    group 1, main_prev == 2
Formulation is only defined for current HC users, so it is coded explicitly (no "missing -> 0" shortcut).

Analyses (subject-level mean exponent across channels, one value per subject):
    A. 3 groups: ANOVA, + age, + age + subject-mean alpha power (contrasts vs naturally cycling);
       combined vs progestin-only within HC users; any-HC vs naturally cycling
    B. Sensitivity: reference group = NEVER users only (group 3)
    C. Sensitivity: 4 groups, past and never users split
Each analysis is run for every epoch length x condition x version (unmasked / alpha-masked fits).

Inputs : derivatives/<epoch folder>/specparam_{2s|4s}_fixed_3-40Hz[ _alphamask7-14 ]/aperiodic_per_subject_channel.csv
         participants.tsv, phenotype/hc_usage.tsv
Outputs: derivatives/mechanism3_results/mechanism3_results.txt, mechanism3_results.csv, mechanism3_groups_{acq}.png

Requires: numpy pandas scipy statsmodels matplotlib
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ============================================================
# CONFIG
# ============================================================
BIDS_ROOT  = "/Users/elizabethkaplan/Desktop/ds007615/ds007615"
PHENO_DIR  = os.path.join(BIDS_ROOT, "phenotype")
if not os.path.isdir(PHENO_DIR):
    PHENO_DIR = os.path.expanduser("~/Desktop/phenotype")

EPOCH_DIRS = {"2s": "preproc_bp1-100", "4s": "preproc_bp1-100_4s"}   # same keys as menstrual-analysis.ipynb
ACQS       = ["eo"]                                                    # primary condition (4 s epochs are EO only); add "ec" for 2 s
MODE       = "fixed"                                                   # knee-mode exponents are not comparable across channels/subjects
FIT_RANGE  = (3.0, 40.0)
VERSIONS   = {"unmasked": "", "alpha-masked": "_alphamask7-14"}        # suffix of the specparam folder
MIN_N      = 3                                                         # skip a group with fewer subjects than this

OUT_DIR = os.path.join(BIDS_ROOT, "derivatives", "mechanism3_results")
os.makedirs(OUT_DIR, exist_ok=True)

LOG, ROWS = [], []
def out(msg=""):
    print(msg); LOG.append(str(msg))

def add_row(epoch, acq, version, analysis, term, beta, p, n):
    ROWS.append(dict(epoch=epoch, acq=acq, version=version, analysis=analysis, term=term, beta=beta, p=p, n=n))

def joint_p(full, reduced):
    return float(full.compare_f_test(reduced)[1])

# ============================================================
# METADATA
# ============================================================
prt = pd.read_csv(os.path.join(BIDS_ROOT, "participants.tsv"), sep="\t", na_values="n/a")
prt["subject"] = prt["participant_id"].str.replace("sub-", "", regex=False)
hcu = pd.read_csv(os.path.join(PHENO_DIR, "hc_usage.tsv"), sep="\t", na_values="n/a")
hcu["subject"] = hcu["participant_id"].str.replace("sub-", "", regex=False)
meta = prt[["subject", "age", "group"]].merge(hcu[["subject", "main_prev"]], on="subject", how="left").set_index("subject")

# explicit group coding -- formulation only exists for CURRENT users
cur = meta["group"] == 1
assert meta.loc[cur, "main_prev"].isin([1, 2]).all(), "a current HC user has no formulation value"
meta["g3"] = "Naturally cycling"
meta.loc[cur & (meta["main_prev"] == 1), "g3"] = "HC progestin-only"
meta.loc[cur & (meta["main_prev"] == 2), "g3"] = "HC combined (estrogen)"
meta["g4"] = meta["g3"]
meta.loc[meta["group"] == 2, "g4"] = "Past HC"
meta.loc[meta["group"] == 3, "g4"] = "Never HC"
NC, PO, CO = "Naturally cycling", "HC progestin-only", "HC combined (estrogen)"

out("mechanism3.py -- aperiodic exponent by HC formulation vs naturally cycling women")
out(f"mode={MODE}, fit {FIT_RANGE[0]:g}-{FIT_RANGE[1]:g} Hz, subject-level mean exponent across channels\n")
out("Group sizes:  " + ", ".join(f"{k} n={v}" for k, v in meta["g4"].value_counts().items()))
out("Formulation by group (main_prev; NaN = not a current user, so it is never coded as 'progestin-only'):")
out(pd.crosstab(meta["group"], meta["main_prev"].fillna(-1)).rename(columns={-1: "NaN", 1.0: "1 progestin-only", 2.0: "2 combined"}).to_string())

def contrasts(model, ref_label, tag, analysis, epoch, acq, version, n):
    for k in model.params.index:
        if k.startswith("C(grp"):
            lab = k.split("[T.")[1].rstrip("]")
            out(f"      {lab:<26} vs {ref_label:<18} beta={model.params[k]:+.3f}  p={model.pvalues[k]:.3f}")
            add_row(epoch, acq, version, f"{analysis} {tag}", f"{lab} vs {ref_label}", model.params[k], model.pvalues[k], n)

# ============================================================
# RUN
# ============================================================
store = {}
for epoch, edir in EPOCH_DIRS.items():
    for acq in ACQS:
        for version, suf in VERSIONS.items():
            path = os.path.join(BIDS_ROOT, "derivatives", edir,
                                f"specparam_{epoch}_{MODE}_{FIT_RANGE[0]:g}-{FIT_RANGE[1]:g}Hz{suf}",
                                "aperiodic_per_subject_channel.csv")
            if not os.path.exists(path):
                out(f"\n[skip] {epoch} {acq} {version}: {path} not found"); continue
            ap = pd.read_csv(path, dtype={"subject": str})
            ap = ap[ap["acq"] == acq]
            if ap.empty:
                out(f"\n[skip] {epoch} {acq} {version}: no rows for acq-{acq}"); continue
            s = ap.groupby("subject").agg(exp=("exponent", "mean"), alpha=("alpha_rel_power", "mean")).join(meta)
            s = s.dropna(subset=["exp", "age"])
            store[(epoch, acq, version)] = s

            out("\n" + "=" * 78)
            out(f"{epoch} epochs | acq-{acq} | {version} fits | n = {len(s)}")
            out("=" * 78)

            # ---------- A. three groups ----------
            out("\nA. Naturally cycling vs HC progestin-only vs HC combined")
            s["grp"] = pd.Categorical(s["g3"], categories=[NC, PO, CO])
            for g in [NC, PO, CO]:
                v = s.loc[s["g3"] == g]
                out(f"   {g:<24} n={len(v):2d}  exponent mean={v['exp'].mean():.3f}  sd={v['exp'].std():.3f}  alpha_rel={v['alpha'].mean():.3f}")
            groups = [s.loc[s["g3"] == g, "exp"].values for g in [NC, PO, CO]]
            if min(len(g) for g in groups) >= MIN_N:
                F, p = stats.f_oneway(*groups)
                out(f"   one-way ANOVA: F={F:.2f}  p={p:.4f}")
                add_row(epoch, acq, version, "A anova", "3 groups", F, p, len(s))
                tk = pairwise_tukeyhsd(s["exp"], s["g3"])
                out("   Tukey HSD (raw means; meandiff = group2 minus group1):"); [out("      " + l) for l in str(tk.summary()).splitlines()]
                m0 = smf.ols("exp ~ age", data=s).fit()
                m1 = smf.ols(f"exp ~ C(grp, Treatment('{NC}')) + age", data=s).fit()
                pj = joint_p(m1, m0); out(f"   + age:          joint group p={pj:.4f}")
                add_row(epoch, acq, version, "A +age", "joint group", np.nan, pj, len(s))
                contrasts(m1, "Naturally cycling", "+age", "A", epoch, acq, version, len(s))
                m0a = smf.ols("exp ~ age + alpha", data=s).fit()
                m2 = smf.ols(f"exp ~ C(grp, Treatment('{NC}')) + age + alpha", data=s).fit()
                pja = joint_p(m2, m0a); out(f"   + age + alpha:  joint group p={pja:.4f}   (alpha p={m2.pvalues['alpha']:.3f})")
                add_row(epoch, acq, version, "A +age+alpha", "joint group", np.nan, pja, len(s))
                contrasts(m2, "Naturally cycling", "+age+alpha", "A", epoch, acq, version, len(s))

                hc = s[s["g3"].isin([PO, CO])].copy(); hc["combined"] = (hc["g3"] == CO).astype(int)
                a, b = hc.loc[hc["combined"] == 1, "exp"], hc.loc[hc["combined"] == 0, "exp"]
                d = (a.mean() - b.mean()) / np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
                mh = smf.ols("exp ~ combined + age", data=hc).fit(); mha = smf.ols("exp ~ combined + age + alpha", data=hc).fit()
                out(f"   within HC, combined (n={len(a)}) minus progestin-only (n={len(b)}): Cohen d={d:+.2f}  "
                    f"+age beta={mh.params['combined']:+.3f} p={mh.pvalues['combined']:.4f} | "
                    f"+age+alpha beta={mha.params['combined']:+.3f} p={mha.pvalues['combined']:.4f}")
                add_row(epoch, acq, version, "A within-HC +age", "combined vs progestin-only", mh.params["combined"], mh.pvalues["combined"], len(hc))
                add_row(epoch, acq, version, "A within-HC +age+alpha", "combined vs progestin-only", mha.params["combined"], mha.pvalues["combined"], len(hc))

                s["hc"] = s["g3"].isin([PO, CO]).astype(int)
                ma = smf.ols("exp ~ hc + age", data=s).fit(); maa = smf.ols("exp ~ hc + age + alpha", data=s).fit()
                out(f"   any HC vs naturally cycling:  +age beta={ma.params['hc']:+.3f} p={ma.pvalues['hc']:.4f} | "
                    f"+age+alpha beta={maa.params['hc']:+.3f} p={maa.pvalues['hc']:.4f}")
                add_row(epoch, acq, version, "A any-HC +age", "HC vs NC", ma.params["hc"], ma.pvalues["hc"], len(s))
                add_row(epoch, acq, version, "A any-HC +age+alpha", "HC vs NC", maa.params["hc"], maa.pvalues["hc"], len(s))

            # ---------- B. reference = never users only ----------
            out("\nB. Sensitivity: reference = NEVER users only (past users dropped)")
            sb = s[s["g4"].isin(["Never HC", PO, CO])].copy()
            sb["grp"] = pd.Categorical(sb["g4"], categories=["Never HC", PO, CO])
            for g in ["Never HC", PO, CO]:
                v = sb.loc[sb["g4"] == g]; out(f"   {g:<24} n={len(v):2d}  exponent mean={v['exp'].mean():.3f}  sd={v['exp'].std():.3f}")
            gb = [sb.loc[sb["g4"] == g, "exp"].values for g in ["Never HC", PO, CO]]
            if min(len(g) for g in gb) >= MIN_N:
                F, p = stats.f_oneway(*gb); out(f"   one-way ANOVA: F={F:.2f}  p={p:.4f}")
                add_row(epoch, acq, version, "B anova", "never/prog/comb", F, p, len(sb))
                m0 = smf.ols("exp ~ age", data=sb).fit()
                m1 = smf.ols("exp ~ C(grp, Treatment('Never HC')) + age", data=sb).fit()
                pj = joint_p(m1, m0); out(f"   + age: joint group p={pj:.4f}")
                add_row(epoch, acq, version, "B +age", "joint group", np.nan, pj, len(sb))
                contrasts(m1, "Never HC", "+age", "B", epoch, acq, version, len(sb))
                m0a = smf.ols("exp ~ age + alpha", data=sb).fit()
                m2 = smf.ols("exp ~ C(grp, Treatment('Never HC')) + age + alpha", data=sb).fit()
                pja = joint_p(m2, m0a); out(f"   + age + alpha: joint group p={pja:.4f}")
                add_row(epoch, acq, version, "B +age+alpha", "joint group", np.nan, pja, len(sb))
                contrasts(m2, "Never HC", "+age+alpha", "B", epoch, acq, version, len(sb))

            # ---------- C. four groups ----------
            out("\nC. Sensitivity: past and never users split (4 groups)")
            s["grp"] = pd.Categorical(s["g4"], categories=["Never HC", "Past HC", PO, CO])
            for g in ["Never HC", "Past HC", PO, CO]:
                v = s.loc[s["g4"] == g]; out(f"   {g:<24} n={len(v):2d}  exponent mean={v['exp'].mean():.3f}  sd={v['exp'].std():.3f}")
            g4 = [s.loc[s["g4"] == g, "exp"].values for g in ["Never HC", "Past HC", PO, CO]]
            if min(len(g) for g in g4) >= MIN_N:
                F, p = stats.f_oneway(*g4); out(f"   one-way ANOVA: F={F:.2f}  p={p:.4f}")
                add_row(epoch, acq, version, "C anova", "4 groups", F, p, len(s))
                m0 = smf.ols("exp ~ age", data=s).fit()
                m1 = smf.ols("exp ~ C(grp, Treatment('Never HC')) + age", data=s).fit()
                pj = joint_p(m1, m0); out(f"   + age: joint group p={pj:.4f}")
                add_row(epoch, acq, version, "C +age", "joint group", np.nan, pj, len(s))
                contrasts(m1, "Never HC", "+age", "C", epoch, acq, version, len(s))
                tt = stats.ttest_ind(s.loc[s["g4"] == "Past HC", "exp"], s.loc[s["g4"] == "Never HC", "exp"], equal_var=False)
                out(f"   past vs never users (Welch t): t={tt.statistic:.2f} p={tt.pvalue:.3f}")
                add_row(epoch, acq, version, "C past-vs-never", "Past vs Never", np.nan, tt.pvalue, int(s["g4"].isin(["Past HC", "Never HC"]).sum()))

# ============================================================
# SAVE + FIGURE
# ============================================================
pd.DataFrame(ROWS).to_csv(os.path.join(OUT_DIR, "mechanism3_results.csv"), index=False)
with open(os.path.join(OUT_DIR, "mechanism3_results.txt"), "w") as f:
    f.write("\n".join(LOG))

for acq in ACQS:
    keys = [(e, acq, "unmasked") for e in EPOCH_DIRS if (e, acq, "unmasked") in store]
    if not keys:
        continue
    fig, axs = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4), squeeze=False, sharey=True)
    rs = np.random.RandomState(0)
    for ax, (e, a, v) in zip(axs[0], keys):
        s = store[(e, a, v)]
        for i, g in enumerate([NC, PO, CO]):
            y = s.loc[s["g3"] == g, "exp"].values
            ax.scatter(i + rs.uniform(-.14, .14, len(y)), y, s=16, color="0.35", alpha=.8)
            ax.hlines(np.median(y), i - .25, i + .25, color="tab:red", lw=2)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Naturally\ncycling", "HC\nprogestin-only", "HC combined\n(estrogen)"], fontsize=8)
        ax.set_title(f"{e} {a} (unmasked), n={len(s)}")
    axs[0][0].set_ylabel(f"{MODE}-mode exponent ({FIT_RANGE[0]:g}-{FIT_RANGE[1]:g} Hz, subject mean)")
    plt.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"mechanism3_groups_{acq}.png"), dpi=200); plt.close(fig)

print(f"\nSaved results to {OUT_DIR}")
