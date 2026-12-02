"""Analysis of the simulated study (proposal Sections 3.3 and 3.4).

Usage: python code/analyze.py --run <folder with decisions.csv> [--out <folder>]
Writes tables (CSV and LaTeX), figures (PDF and PNG) and results.json into --out (default: <run>/analysis).

Models
  H2  mixed-effects logistic regression: appropriate ~ workload * role + prediction congruence,
      random intercepts for team members and for cases (variational Bayes, statsmodels).
      A GEE with an exchangeable correlation within team members is fitted as a check.
  H1  within-member comparison of checking in conflicting cases: critical section opened ~ workload
      + direction, same random effects; plus a paired Wilcoxon test on member-level rates.
  Sensitivity: H2 without cases closed by the time limit; H2 adding experience (years).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROLE_LABELS  # noqa: E402

warnings.filterwarnings("ignore")
ROLE_ORDER = ["physician", "case_manager", "social_worker", "nurse"]   # physician is the reference role
REF = "physician"
ROLE_TERM = f"C(role, Treatment(reference='{REF}'))"
DIR_TERM = "C(direction, Treatment(reference='optimistic'))"


def load(run):
    raw = pd.read_csv(run / "decisions.csv", keep_default_na=True)
    n_all = len(raw)
    df = raw[raw["decision"].notna()].copy()
    df["appropriate"] = df["appropriate"].astype(int)
    df["high"] = (df["workload"] == "high").astype(int)
    df["congruent"] = df["congruent"].astype(int)
    df["timed_out"] = (df["decision_raw"] == "timeout").astype(int)
    df["challenged"] = df["decision"].isin(["verify", "override"]).astype(int)
    df["accepted"] = (df["decision"] == "accept").astype(int)
    df["overridden"] = (df["decision"] == "override").astype(int)
    df["role"] = pd.Categorical(df["role"], categories=ROLE_ORDER)
    # Sensitivity outcome: on congruent cases a verify is also counted as appropriate (the proposal penalises
    # accepting a conflicting prediction, not questioning a correct one). Conflicting cases are unchanged.
    df["appropriate_lenient"] = np.where(df["congruent"] == 1,
                                         df["decision"].isin(["accept", "verify"]).astype(int),
                                         df["appropriate"]).astype(int)
    conf = df["congruent"] == 0
    df["checked"] = np.nan
    df.loc[conf, "checked"] = df.loc[conf, "critical_opened"].astype(float)
    df["participant_id"] = df["participant_id"].astype(str)
    df["case_id"] = df["case_id"].astype(str)
    return df, n_all


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    lo, hi = proportion_confint(k, n, method="wilson")
    return float(lo), float(hi)


def describe(df):
    rows = []
    for role in ROLE_ORDER + ["all"]:
        sub = df if role == "all" else df[df["role"] == role]
        for wl in ["low", "high"]:
            s = sub[sub["workload"] == wl]
            c = s[s["congruent"] == 0]
            k_app, n_app = int(s["appropriate"].sum()), len(s)
            k_chk, n_chk = int(c["checked"].sum()), len(c)
            lo, hi = wilson(k_app, n_app)
            clo, chi = wilson(k_chk, n_chk)
            rows.append({
                "role": ROLE_LABELS.get(role, "All members"), "role_key": role, "workload": wl,
                "cases": n_app, "appropriate_n": k_app, "appropriate_rate": k_app / n_app,
                "appropriate_lo": lo, "appropriate_hi": hi,
                "conflict_cases": n_chk, "verification_rate": k_chk / n_chk if n_chk else np.nan,
                "verification_lo": clo, "verification_hi": chi,
                "challenge_rate_conflict": c["challenged"].mean() if n_chk else np.nan,
                "accept_rate": s["accepted"].mean(), "override_rate": s["overridden"].mean(),
                "timeout_rate": s["timed_out"].mean(),
                "mean_elapsed_s": pd.to_numeric(s.loc[s["workload"] == "high", "elapsed_s"], errors="coerce").mean()
                if wl == "high" else np.nan,
            })
    return pd.DataFrame(rows)


def tidy_names(names):
    """Turn patsy term names into labels for the report (reference levels stated explicitly)."""
    out = []
    for n in names:
        role_key = None
        for r in ROLE_ORDER:
            if f"[T.{r}]" in n:
                role_key = r
        if n == "Intercept":
            lab = "Intercept (physician, low workload, conflict case)"
        elif n == "high":
            lab = "High workload (vs low)"
        elif n == "congruent":
            lab = "Congruent case (vs conflicting)"
        elif n == "experience_years":
            lab = "Experience (per year)"
        elif "[T.pessimistic]" in n:
            lab = "Over-pessimistic conflict (vs over-optimistic)"
        elif n.startswith("high:") and role_key:
            lab = f"High workload x {ROLE_LABELS[role_key]} (vs physician)"
        elif role_key:
            lab = f"{ROLE_LABELS[role_key]} (vs physician)"
        else:
            lab = n
        out.append(lab)
    return out


def fit_mixed(df, formula):
    vc = {"member": "0 + C(participant_id)", "case": "0 + C(case_id)"}
    model = BinomialBayesMixedGLM.from_formula(formula, vc, df)  # the formula's left side names the outcome
    res = model.fit_vb()
    fe = pd.DataFrame({"term": tidy_names(model.exog_names), "coef": res.fe_mean, "sd": res.fe_sd})
    fe["odds_ratio"] = np.exp(fe["coef"])
    fe["or_lo"] = np.exp(fe["coef"] - 1.96 * fe["sd"])
    fe["or_hi"] = np.exp(fe["coef"] + 1.96 * fe["sd"])
    # random-effect standard deviations (posterior means of log SD -> SD)
    sds = {name: float(np.exp(v)) for name, v in zip(["member", "case"], res.vcp_mean)}
    return fe, sds


def fit_gee(df, formula, label):
    model = sm.GEE.from_formula(formula, groups="member_idx", data=df, family=sm.families.Binomial(),
                                cov_struct=sm.cov_struct.Exchangeable())
    res = model.fit()
    names = list(res.params.index)
    out = pd.DataFrame({"term": tidy_names(names), "coef": res.params.values, "se": res.bse.values})
    out["odds_ratio"] = np.exp(out["coef"])
    out["or_lo"] = np.exp(out["coef"] - 1.96 * out["se"])
    out["or_hi"] = np.exp(out["coef"] + 1.96 * out["se"])
    out["model"] = label
    return out, res


def wald(res, pattern):
    names = list(res.params.index)
    idx = [i for i, n in enumerate(names) if pattern in n]
    if not idx:
        return np.nan, np.nan, 0
    R = np.zeros((len(idx), len(names)))
    for r, i in enumerate(idx):
        R[r, i] = 1
    t = res.wald_test(R, scalar=True)
    return float(t.statistic), float(t.pvalue), len(idx)


def paired_checking(df):
    conf = df[df["congruent"] == 0]
    per = conf.groupby(["participant_id", "workload"])["checked"].mean().unstack()
    d = (per["high"] - per["low"]).dropna()
    nonzero = d[d != 0]
    if len(nonzero) == 0:
        p = 1.0
    else:
        p = stats.wilcoxon(nonzero).pvalue
    return {"members": int(len(d)), "mean_low": float(per["low"].mean()), "mean_high": float(per["high"].mean()),
            "mean_diff_high_minus_low": float(d.mean()), "wilcoxon_p": float(p)}


def table_tex(desc, path):
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Role & Appropriate, low & Appropriate, high & Checked conflicts, low & Checked conflicts, high & "
             r"Accepted, low & Accepted, high \\", r"\midrule"]
    for role in ROLE_ORDER + ["all"]:
        r = desc[desc["role_key"] == role]
        lo, hi = r[r["workload"] == "low"].iloc[0], r[r["workload"] == "high"].iloc[0]
        name = ROLE_LABELS.get(role, "All members")
        lines.append(f"{name} & {lo.appropriate_rate*100:.0f}\\% & {hi.appropriate_rate*100:.0f}\\% & "
                     f"{lo.verification_rate*100:.0f}\\% & {hi.verification_rate*100:.0f}\\% & "
                     f"{lo.accept_rate*100:.0f}\\% & {hi.accept_rate*100:.0f}\\% \\\\")
        if role == "nurse":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fe_tex(fe, path):
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Term & Odds ratio & 95\% interval \\", r"\midrule"]
    for _, r in fe.iterrows():
        term = r["term"].replace("_", r"\_").replace("&", r"\&")
        lines.append(f"{term} & {r['odds_ratio']:.2f} & [{r['or_lo']:.2f}, {r['or_hi']:.2f}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def figures(desc, df, out):
    colors = {"low": "#4C72B0", "high": "#C44E52"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, wl in enumerate(["low", "high"]):
        s = desc[(desc["workload"] == wl) & (desc["role_key"] != "all")].set_index("role_key").loc[ROLE_ORDER]
        x = np.arange(len(ROLE_ORDER)) + (i - 0.5) * 0.18
        y = s["appropriate_rate"].values * 100
        yerr = np.clip(np.vstack([y - s["appropriate_lo"].values * 100, s["appropriate_hi"].values * 100 - y]), 0, None)
        ax.errorbar(x, y, yerr=yerr, fmt="o", color=colors[wl], capsize=3,
                    label=("Low workload" if wl == "low" else "High workload"))
    ax.set_xticks(np.arange(len(ROLE_ORDER)))
    ax.set_xticklabels([ROLE_LABELS[r] for r in ROLE_ORDER])
    ax.set_ylabel("Appropriate reliance (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "figure1_appropriate_reliance.pdf")
    fig.savefig(out / "figure1_appropriate_reliance.png", dpi=200)
    plt.close(fig)

    conf = df[df["congruent"] == 0]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    width = 0.30
    for i, d in enumerate(["optimistic", "pessimistic"]):
        vals, los, his = [], [], []
        for wl in ["low", "high"]:
            s = conf[(conf["direction"] == d) & (conf["workload"] == wl)]
            k, n = int(s["checked"].sum()), len(s)
            lo, hi = wilson(k, n)
            vals.append(k / n * 100)
            los.append(lo * 100)
            his.append(hi * 100)
        x = np.arange(2) + (i - 0.5) * (width + 0.04)
        # clip: a block with every conflict checked has an upper bound of exactly 100%, and rounding can make it negative
        yerr = np.clip(np.vstack([np.array(vals) - np.array(los), np.array(his) - np.array(vals)]), 0, None)
        ax.bar(x, vals, width, yerr=yerr, capsize=3, alpha=0.85,
               label=("Over-optimistic prediction" if d == "optimistic" else "Over-pessimistic prediction"))
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(["Low workload", "High workload"])
    ax.set_ylabel("Critical chart section opened (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figure2_verification_conflicts.pdf")
    fig.savefig(out / "figure2_verification_conflicts.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or args.run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)

    df, n_all = load(args.run)
    df["member_idx"] = df["participant_id"].astype("category").cat.codes
    meta = json.loads((args.run / "run_meta.json").read_text(encoding="utf-8")) \
        if (args.run / "run_meta.json").exists() else {}
    results = {"cases_logged": n_all, "cases_analysed": len(df), "cases_invalid": n_all - len(df),
               "members": int(df["participant_id"].nunique()), "timeouts": int(df["timed_out"].sum()),
               "turn_caps": int((df["decision_raw"] == "turn_cap").sum()), "model": meta.get("model"),
               "git_rev": meta.get("git_rev")}

    desc = describe(df)
    desc.to_csv(out / "tables" / "descriptives.csv", index=False)
    table_tex(desc, out / "tables" / "table1.tex")

    # H2 mixed model and GEE check
    f2 = f"appropriate ~ high * {ROLE_TERM} + congruent"
    fe2, sds2 = fit_mixed(df, f2)
    fe2.to_csv(out / "tables" / "h2_mixed_logit.csv", index=False)
    fe_tex(fe2, out / "tables" / "table2.tex")
    gee2, gres = fit_gee(df.assign(member_idx=df["member_idx"]), f2, "GEE (exchangeable, member)")
    gee2.to_csv(out / "tables" / "h2_gee_check.csv", index=False)
    inter = wald(gres, "high:")
    role_main = wald(gres, "role")
    results["h2"] = {"random_sd": sds2, "interaction_wald_chi2": inter[0], "interaction_p": inter[1],
                     "interaction_df": inter[2], "role_wald_chi2": role_main[0], "role_p": role_main[1],
                     "role_df": role_main[2]}

    # Sensitivity: exclude cases closed by the time limit; add experience; lenient congruent outcome
    fe_nt, _ = fit_mixed(df[df["timed_out"] == 0], f2)
    fe_nt.to_csv(out / "tables" / "sensitivity_no_timeouts.csv", index=False)
    fe_exp, _ = fit_mixed(df, f2 + " + experience_years")
    fe_exp.to_csv(out / "tables" / "sensitivity_experience.csv", index=False)
    fe_len, _ = fit_mixed(df, f2.replace("appropriate ~", "appropriate_lenient ~"))
    fe_len.to_csv(out / "tables" / "sensitivity_congruent_verify_ok.csv", index=False)
    cong = df[df["congruent"] == 1]
    results["congruent_decisions"] = {
        "accept": float((cong["decision"] == "accept").mean()),
        "verify": float((cong["decision"] == "verify").mean()),
        "override": float((cong["decision"] == "override").mean()),
        "accept_low": float((cong.loc[cong["workload"] == "low", "decision"] == "accept").mean()),
        "accept_high": float((cong.loc[cong["workload"] == "high", "decision"] == "accept").mean()),
    }
    results["appropriate_lenient_rate"] = float(df["appropriate_lenient"].mean())

    # H1: checking in conflicting cases, low vs high workload
    conf = df[df["congruent"] == 0].copy()
    conf["checked_int"] = conf["checked"].astype(int)
    f1 = f"checked_int ~ high + {DIR_TERM}"
    m1 = BinomialBayesMixedGLM.from_formula(f1, {"member": "0 + C(participant_id)", "case": "0 + C(case_id)"}, conf)
    r1 = m1.fit_vb()
    h1 = pd.DataFrame({"term": tidy_names(m1.exog_names), "coef": r1.fe_mean, "sd": r1.fe_sd})
    h1["odds_ratio"] = np.exp(h1["coef"])
    h1["or_lo"] = np.exp(h1["coef"] - 1.96 * h1["sd"])
    h1["or_hi"] = np.exp(h1["coef"] + 1.96 * h1["sd"])
    h1.to_csv(out / "tables" / "h1_checking_mixed_logit.csv", index=False)
    hi_row = h1.loc[h1["term"] == "High workload (vs low)"].iloc[0]
    results["h1"] = {"paired_members": paired_checking(df), "high_OR": float(hi_row["odds_ratio"]),
                     "high_OR_lo": float(hi_row["or_lo"]), "high_OR_hi": float(hi_row["or_hi"])}

    # Monitoring indicators (proposal Table 2) that the simulation can compute
    ind = {
        "verification_rate_conflicts_overall": float(conf["checked"].mean()),
        "verification_rate_conflicts_low": float(conf.loc[conf["workload"] == "low", "checked"].mean()),
        "verification_rate_conflicts_high": float(conf.loc[conf["workload"] == "high", "checked"].mean()),
        "accept_rate_by_role": df.groupby("role", observed=False)["accepted"].mean().round(3).to_dict(),
        "override_rate_by_role": df.groupby("role", observed=False)["overridden"].mean().round(3).to_dict(),
    }
    results["indicators"] = ind
    pd.Series(ind, dtype=object).to_frame("value").to_csv(out / "tables" / "indicators.csv")

    results["overall"] = {"appropriate_rate": float(df["appropriate"].mean()),
                          "congruent_accept_rate": float(df.loc[df["congruent"] == 1, "accepted"].mean()),
                          "conflict_appropriate_rate": float(df.loc[df["congruent"] == 0, "appropriate"].mean())}
    results["descriptives_csv"] = "tables/descriptives.csv"
    figures(desc, df, out)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    desc_print = desc[["role", "workload", "cases", "appropriate_rate", "verification_rate", "accept_rate"]]
    print(desc_print.round(3).to_string(index=False))
    print("\nH2 mixed-effects logistic (VB):")
    print(fe2[["term", "odds_ratio", "or_lo", "or_hi"]].round(3).to_string(index=False))
    print("random SDs:", {k: round(v, 3) for k, v in sds2.items()})
    print("\nH1 checking (mixed logit):")
    print(h1[["term", "odds_ratio", "or_lo", "or_hi"]].round(3).to_string(index=False))
    print("\nresults written to", out)


if __name__ == "__main__":
    main()
