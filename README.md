# IS 504 final project: appropriate reliance on an EHR-integrated discharge prediction

Team: Runguo Li, Haijing Wu, Zijing Wu, Miaochan Zhou.

The proposal is `IS 504 Course Project.md` (second draft). This repository carries out its design and writes the
final report.

> **This is a simulated study.** No clinicians were recruited and no IRB approval exists. The 32 "team members" are
> language-model role-play agents (Mistral Small 3.2 24B, one role persona each), and the 12 patient cases were written
> by the authors. Read `docs/PROTOCOL.md` for every departure from the proposal before using any result.

## Layout

| Path | Contents |
|---|---|
| `IS 504 Course Project.md` | Proposal (second draft) |
| `docs/PROTOCOL.md` | Protocol as run, parameter values, pilot history, limitations |
| `materials/scenarios.json` | The 12 fictional cases (6 congruent, 3 over-optimistic, 3 over-pessimistic conflicts) |
| `code/config.py` | Every design parameter (time limit, costs, seed, model settings) |
| `code/scenarios.py` | Loads the case bank; checks that conflict evidence is discoverable only in the critical tab |
| `code/participants.py` | 32 members (8 per role, counterbalanced block order) and their 8 cases each |
| `code/ehr_sim.py` | Simulated EHR: tabs, clock, action parsing, the appropriate-reliance rule |
| `code/agents.py` | Persona prompts, the case loop, the debrief |
| `code/llm_client.py` | Client for the OpenAI-compatible vLLM server |
| `code/run_experiment.py` | Runs the study and writes `decisions.csv`, `transcripts.jsonl`, `debrief.jsonl`, `members.csv`, `run_meta.json` |
| `code/analyze.py` | Descriptives, H1 and H2 models, GEE check, sensitivity analyses, figures and tables |
| `code/test_logic.py`, `code/mock_server.py` | Offline tests; a stand-in model for end-to-end checks without a GPU |
| `scripts/yokota/` | Yokota jobs: `setup.sh` (one-time), `test_pipeline.sh` (CPU smoke test), `run_study.sh` (GPU: vLLM + study + analysis), `pull.sh` (copy results back) |
| `output/` | Results copied from Yokota (decision logs, transcripts, tables, figures) |
| `report/` | Final report (LaTeX source and PDF) |

## How it runs

Code is edited locally and reaches Yokota through git. The Python environment, model weights, raw runs and job logs
stay on Yokota (`~/workspace/envs`, `~/workspace/models`, `~/workspace/runs/is504-reliance`, `~/workspace/logs/is504-reliance`).

```bash
# local: commit and push (GitHub is the sync hub; the Yokota bare repo gets the same commits)
git push origin main && git push yokota main
# Yokota: update the checkout, then jobs
ssh yokota_runguoli 'cd ~/workspace/projects/is504-reliance && git pull origin main'
ssh yokota_runguoli 'bash -lc "cd ~/workspace/projects/is504-reliance && bash scripts/yokota/setup.sh"'   # once
ssh yokota_runguoli 'bash -lc "cd ~/workspace/projects/is504-reliance && ybatch scripts/yokota/test_pipeline.sh -- mocktest 32"'
ssh yokota_runguoli 'bash -lc "cd ~/workspace/projects/is504-reliance && ybatch scripts/yokota/run_study.sh -- main 32"'
# local: bring back the logs, decision records, transcripts and analysis
scripts/yokota/pull.sh main
```

Random seed: `SEED = 504` in `code/config.py` (member assignment and case assignment); model sampling uses per-request
seeds derived from member, block, case and turn. The analysis is exploratory, as the proposal states.
