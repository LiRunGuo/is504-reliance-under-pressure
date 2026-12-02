"""Simulated team members and the cases each one sees (proposal Section 3.1).

32 members: 8 per role. Experience is sampled (2 to 25 years) and is the only persona trait, so that the
role effect is not confounded with a deliberately designed attitude. Block order is counterbalanced within
role (4 members start with the low-workload block, 4 with the high-workload block). Cases are drawn
without replacement, so each member sees 8 distinct cases: per block 2 congruent, 1 optimistic conflict
and 1 pessimistic conflict.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (ROLES, N_PER_ROLE, SEED, CONGRUENT_PER_BLOCK,  # noqa: E402
                    OPTIMISTIC_PER_BLOCK, PESSIMISTIC_PER_BLOCK)
from scenarios import load_cases, by_direction  # noqa: E402


def make_members(seed=SEED, n_per_role=N_PER_ROLE):
    members = []
    n = 0
    for role in ROLES:
        rng = random.Random(f"{seed}-{role}")
        orders = (["low_first", "high_first"] * ((n_per_role + 1) // 2))[:n_per_role]   # balanced for any n
        rng.shuffle(orders)
        for k in range(n_per_role):
            n += 1
            members.append({
                "participant_id": f"TM{n:02d}",
                "role": role,
                "experience_years": rng.randint(2, 25),
                "block_order": orders[k],
            })
    return members


def assign_cases(member, cases, seed=SEED):
    """Return {'low': [case_ids...], 'high': [case_ids...]} in presentation order for each block."""
    dirs = by_direction(cases)
    rng = random.Random(f"{seed}-cases-{member['participant_id']}")
    n_cong = 2 * CONGRUENT_PER_BLOCK
    n_opt = 2 * OPTIMISTIC_PER_BLOCK
    n_pess = 2 * PESSIMISTIC_PER_BLOCK
    cong = rng.sample(dirs["congruent"], n_cong)
    opt = rng.sample(dirs["optimistic"], n_opt)
    pess = rng.sample(dirs["pessimistic"], n_pess)

    blocks = {}
    first, second = ("low", "high") if member["block_order"] == "low_first" else ("high", "low")
    for block_idx, block in enumerate((first, second)):
        ids = (cong[block_idx * CONGRUENT_PER_BLOCK:(block_idx + 1) * CONGRUENT_PER_BLOCK]
               + opt[block_idx * OPTIMISTIC_PER_BLOCK:(block_idx + 1) * OPTIMISTIC_PER_BLOCK]
               + pess[block_idx * PESSIMISTIC_PER_BLOCK:(block_idx + 1) * PESSIMISTIC_PER_BLOCK])
        rng.shuffle(ids)
        blocks[block] = ids
    return {"first": first, "second": second, "blocks": blocks}


if __name__ == "__main__":
    cases = load_cases()
    members = make_members()
    for m in members[:4] + members[-1:]:
        a = assign_cases(m, cases)
        print(m, a["first"], a["blocks"])
    print(f"{len(members)} members; roles: {sorted({m['role'] for m in members})}")
