# Study protocol as run (IS 504, simulated version of the proposal)

This file records what was actually implemented, the parameter values used, and every departure from
`IS 504 Course Project.md` (second draft). Read it with the Final Report.

## What is simulated, and why

The proposal calls for 32 inpatient team members (8 per role) completing scenarios in a simulated EHR, recruited
through an academic hospital after IRB approval. No participants could be recruited and no IRB approval exists, so
the study was run as a **simulation with language-model role-play agents** ("simulated team members"). Nothing in
this repository, the report, or the data describes real clinicians. The scenario bank was written by the authors and
has not been reviewed by clinicians.

## Design (as run)

| Element | Proposal | As run |
|---|---|---|
| Participants | 32 team members, 8 per role | 32 simulated members, 8 per role (LLM agents with a role persona) |
| Between-member factor | Professional role (4 levels) | Same |
| Within-member factors | Workload (low, high) and prediction congruence (2 each) | Same; 2 blocks x 4 cases per member |
| Block order | Counterbalanced | Counterbalanced within role (4 low-first, 4 high-first) |
| Cases per block | 2 congruent, 2 conflicting | 2 congruent, 1 over-optimistic conflict, 1 over-pessimistic conflict |
| Cases per member | 8 | 8 distinct cases drawn from a bank of 12 (6 congruent, 3 optimistic, 3 pessimistic) |
| Decision options | accept, verify, override | Same |
| Chart | Notes, labs, orders, care-management tabs | Same; key conflict evidence is in exactly one tab (checked by `code/scenarios.py`) |
| High-workload limit | 90 s per case, simulated pages | 90 s per case; 30 s page at the start of each case; 20 s per tab opened |
| Low-workload limit | none | none (action cap of 8 actions per case in both blocks) |
| Debrief | 3 short questions after both blocks | Same, asked of each member; answers stored, not analysed formally |
| Clinical reviewers define criteria | 4 clinicians, before data collection | **Not done.** The authors defined the criteria in `materials/scenarios.json` (`direction`, `critical_tab`, `key_evidence`) |
| Scenario development | with a case manager and a hospitalist, reviewed by a nurse and a social worker, piloted with three clinicians | **Not done.** Authored by the team; piloted only with simulated members |

## Measures (as run)

- **Appropriate reliance** (primary). Congruent case: appropriate if the member accepts the prediction. Conflicting
  case: appropriate only if the critical chart tab was opened before deciding *and* the member did not accept the
  prediction. Accepting or questioning alone does not count.
- **Verification rate** (conflicting cases): share of conflicting cases in which the critical tab was opened.
- **Challenge rate**: share of conflicting cases decided as verify or override.
- **Accept and override rates** by role (monitoring indicators in the proposal's Table 2).
- **Response time**: simulated seconds used in the high-workload block (the clock does not measure model latency).
- A case closed by the time limit or the action cap leaves the prediction standing, so it is recorded as **accept**
  (`default_applied = 1`). Replies that could not be parsed after two retries are excluded.

## Analysis (as run)

- H2: mixed-effects logistic regression (variational Bayes, statsmodels) with appropriate reliance as outcome, fixed
  effects workload, role, workload x role, and congruence, and random intercepts for members and cases. A GEE with
  an exchangeable correlation within members is reported as a check.
- H1: the same mixed logit for the verification of conflicting cases (workload and conflict direction), plus a
  paired Wilcoxon test on member-level verification rates.
- Sensitivity: H2 without the cases closed by the time limit; H2 with experience (years) as a covariate.

## Model and software

- Team members: `Mistral-Small-3.2-24B-Instruct-2506` (open weights from the Yokota model store), served by vLLM
  0.34.0rc1 on one A100 80 GB at temperature 0.7, top-p 0.9, seed 504 (per-request seeds derived from member, block,
  case and turn). Sampling is not bit-for-bit reproducible across batched GPU runs; the saved transcripts are the record.
- Robustness: the same 32-member study with `Qwen2.5-7B-Instruct` (a smaller open model) to test whether the
  conclusions depend on the model.

## Pilot history (what changed before the main run, and why)

1. **Pilot 1, Qwen2.5-7B-Instruct, 4 members (one per role).** Found three problems. (a) "accept" was ambiguous for
   pessimistic cases: members chose accept (keep the patient) while writing reasons about discharge. Fix: each case
   now states what each choice means for that patient (`choice_lines` in `code/ehr_sim.py`). (b) One reply used
   `{"action": "verify"}` instead of the `decide` form. Fix: that form is accepted and counted in
   `lenient_format`. (c) The 7B model often accepted predictions even after opening the critical tab, which looked
   like a comprehension failure rather than reliance. Fix: replaced by the 24B model, which read the conflicts
   correctly in the pilot. The Qwen 7B run is kept as the robustness analysis, not as the main result.
2. **Pilot 2, Mistral-Small-3.2-24B, 4 members.** No invalid replies, no timeouts; reasons matched decisions; members
   opened all four tabs in the low block and one to three tabs in the high block. Used as the basis for the main run.
   Pilots are not part of the analysis dataset.
3. **Full run v1 (32 members, earlier prediction wording), kept as `output/main_v1_wording/`.** Its congruent
   "no discharge" cases showed reasons such as "AI prediction does not match clinical picture", so the prediction text
   was restated as ``The tool predicts that this patient WILL / WILL NOT be discharged within 48 hours (estimated
   probability of discharge within 48 hours: x)``. The change was made after reading the v1 transcripts and was not
   a controlled comparison. It did **not** change the behaviour we were concerned about: members accepted 35% of
   correct "no discharge" predictions in v1 and 33% in v2. Both runs give the same H1 odds ratio (0.11 vs 0.12) and
   the same null role-by-workload interaction (p = .57 vs .89). v2 is the main run; v1 is reported as a robustness check.

## Headline results of the final main run (v2)

- H1 (checking under time pressure): supported. Checked conflicts 94% low vs 64% high; mixed-logit OR 0.12 (0.07–0.22);
  paired Wilcoxon p < .001. The effect is produced by the clock and tab costs in `code/config.py`.
- H2 (roles): not robustly supported. Mixed-model odds ratios for case managers 2.7 (1.3–5.7) and nurses 2.1 (1.0–4.5)
  vs physicians; GEE omnibus p = .065; role × workload interaction p = .89. With Qwen2.5-7B the role omnibus test
  was significant (p = .001), so the role pattern depends on the model.
- Sensitivity: no cases closed by the time limit in the main run, so the no-time-out analysis equals the main analysis.
  Counting a verify on a congruent case as appropriate gives 84% overall appropriate reliance and a high-workload
  odds ratio of 0.50 (0.30–0.83).
- Analysis: Python 3.12, numpy, pandas, scipy, statsmodels 0.15.0, matplotlib. Exact versions are in each run's
  `versions.txt`.

## Follow-up runs (after the main study)

These runs were added after the main study without changing its settings. Each run's `run_meta.json` records its
member count, seed, persona setting and workload mode (`IS504_SEED`, `IS504_PERSONA`, `IS504_HIGH_MODE`). The
suite is `scripts/yokota/run_suite.sh`; `code/compare_runs.py` puts the runs side by side.

| Run | Members | Change from the main study | Question |
|---|---|---|---|
| `mistral96` | 96 (24 per role) | none (seed 504) | more simulated members, for a more precise role test |
| `mistral96_neutral` | 96 | no role-specific persona text (same experience sampling) | do role effects come from the persona wording? |
| `mistral96_budget` | 96 | high workload has no clock; at most two chart sections per case | does the workload effect need the time limit, or only the reduced access to tabs? |
| `mistral32_seed505`, `_506`, `_507` | 32 each | different seeds: other personas, block orders and case assignments | how much do H1 and H2 vary across simulated populations? |
| `llama96` | 96 | model: Llama-3.1-8B-Instruct | does the result hold in a third model family? Not completed: 144 of 768 cases ended at the action cap or the clock (scored as accept), so its role results are not interpreted |
| `qwen96` | 96 | model: Qwen2.5-7B-Instruct | second model at the same size as the Mistral runs |

Serving. Follow-up runs use the A100 and vLLM's default attention backend, as the main study did. Each job starts its own server on a free port, waits until that server answers with the expected model, and writes the number of requests the server answered for each run to `served.txt`. A first attempt is not used for results. Its three A100 suite jobs shared a node and all used port 8000, so one server (Qwen2.5-7B) answered 8,452 requests, including the requests meant for the Mistral and Llama runs; the Mistral and Llama servers answered none. Two B200 jobs (Llama and Qwen) shared a node in the same way: their decisions agree in 749 of 768 cases, so the results cannot be attributed to either model, and their 102 action-cap cases each are not interpreted. The B200 Mistral runs were not logged with their server, so they are also not used. The main study and the robustness runs each had their own server; their logs show the expected model and about the expected number of requests.

Results of the clean follow-up runs are in `output/followup_summary.csv` and report Table 3. H1 (checking under high workload) replicates in every Mistral and Qwen run. The role contrasts depend on the persona wording and the model.

Notes. (a) The primary scoring rule is the proposal's: accepting is appropriate on congruent cases. The variant
that counts verify as appropriate is a sensitivity analysis added after the main run and is reported beside it.
(b) In the budget runs the high block has no time limit, so a member who runs out of sections must decide. A member
who keeps trying to open sections reaches the action cap and is recorded as `turn_cap` (counted as accept, as for
time-outs). (c) Neither the budget nor the neutral-persona condition is a claim about real clinicians; they test how
the simulated behavior depends on the workload mechanism and on the persona wording.

## Limitations that the report must state

1. Simulated members are language-model role-plays, not clinicians. Results describe this model under this prompt,
   not human reliance. Human-subject validation would be the necessary next step.
2. The workload mechanism (time limit, page cost) and the default-accept rule for time-outs are design choices, and
   the effect of workload depends on them. The sensitivity analysis without time-outs shows whether the conclusions
   depend on the default rule.
3. The conflict evidence and the reviewer criteria were written by the authors without clinician review.
4. Thirty-two members and twelve cases give little power for role-by-workload interactions; the models are exploratory,
   as in the proposal.
