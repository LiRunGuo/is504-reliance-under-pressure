"""Offline checks of the simulation rules (no model needed). Run: python3 code/test_logic.py"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agents  # noqa: E402
from ehr_sim import CaseEnv, parse_action, final_decision, appropriate  # noqa: E402
from participants import make_members  # noqa: E402
from scenarios import load_cases  # noqa: E402

CASES = load_cases()
MEMBER = make_members()[0]
CONFLICT = CASES["O02"]          # critical tab: orders
CONGRUENT = CASES["C01"]


def scripted(replies):
    it = iter(replies)

    def fake_chat(messages, seed=None, base_url=None, **kw):
        return next(it)
    return fake_chat


class TestParsing(unittest.TestCase):
    def test_valid_open_and_decide(self):
        self.assertEqual(parse_action('{"action": "open", "tab": "labs"}'), ("open", "labs"))
        self.assertEqual(parse_action('Here: {"action":"decide","choice":"verify","reason":"x"}')[1], "verify")

    def test_invalid(self):
        self.assertIsNone(parse_action("I think we should accept."))
        self.assertIsNone(parse_action('{"action": "open", "tab": "radiology"}'))
        self.assertIsNone(parse_action('{"action": "decide", "choice": "maybe"}'))
        self.assertIsNone(parse_action('{"action": "open", "tab": "labs"'))

    def test_lenient_choice_form_is_accepted(self):
        self.assertEqual(parse_action('{"action": "verify", "reason": "x"}')[1], "verify")

    def test_prediction_wording_states_direction_and_probability(self):
        from ehr_sim import prediction_text
        self.assertIn("WILL NOT be discharged", prediction_text(CASES["P01"]))
        self.assertIn("probability of discharge within 48 hours: 0.23", prediction_text(CASES["P01"]))
        self.assertIn("WILL be discharged", prediction_text(CASES["O01"]))

    def test_choice_wording_matches_prediction_direction(self):
        from ehr_sim import choice_lines
        self.assertIn("plan discharge within 48 hours", choice_lines(CASES["O01"]).split("\n")[0])
        self.assertIn("plan no discharge within 48 hours (keep the patient)", choice_lines(CASES["P01"]))

    def test_final_decision_and_scoring(self):
        self.assertEqual(final_decision("timeout"), "accept")
        self.assertEqual(final_decision("turn_cap"), "accept")
        self.assertIsNone(final_decision("invalid"))
        self.assertEqual(appropriate("congruent", "accept", False), 1)
        self.assertEqual(appropriate("congruent", "verify", False), 0)
        self.assertEqual(appropriate("optimistic", "accept", True), 0)     # accepted despite the conflict
        self.assertEqual(appropriate("optimistic", "verify", False), 0)    # questioned without checking
        self.assertEqual(appropriate("optimistic", "override", True), 1)   # checked, then did not follow it
        self.assertIsNone(appropriate("optimistic", None, True))


class TestClock(unittest.TestCase):
    def test_low_block_has_no_clock(self):
        env = CaseEnv(CONFLICT, "low")
        for t in CONFLICT["tabs"]:
            self.assertTrue(env.can_open(t)[0])
            env.open_tab(t)
        self.assertIsNone(env.time_left())

    def test_high_block_allows_three_tabs_then_times_out(self):
        env = CaseEnv(CONFLICT, "high")         # page costs 30 s first; 20 s per tab; limit 90 s
        opened = 0
        for t in ["notes", "labs", "orders", "care_management"]:
            ok, why = env.can_open(t)
            if not ok:
                self.assertEqual(why, "timeout")
                break
            env.open_tab(t)
            opened += 1
        self.assertEqual(opened, 3)
        self.assertEqual(env.time_left(), 0)

    def test_unknown_and_repeated_tabs_rejected(self):
        env = CaseEnv(CONFLICT, "low")
        self.assertEqual(env.can_open("radiology"), (False, "unknown_tab"))
        env.open_tab("labs")
        self.assertEqual(env.can_open("labs"), (False, "already_open"))


class TestCaseLoop(unittest.TestCase):
    def run_with(self, case, workload, replies):
        with mock.patch.object(agents, "chat", side_effect=scripted(replies)):
            return agents.run_case(MEMBER, case, workload, 1)

    def test_checks_critical_tab_then_overrides(self):
        rec, _ = self.run_with(CONFLICT, "low", [
            '{"action": "open", "tab": "orders"}',
            '{"action": "decide", "choice": "override", "reason": "home infusion missing"}'])
        self.assertEqual(rec["critical_opened"], 1)
        self.assertEqual(rec["appropriate"], 1)
        self.assertEqual(rec["decision"], "override")

    def test_accepting_a_conflict_without_checking_is_inappropriate(self):
        rec, _ = self.run_with(CONFLICT, "low", ['{"action": "decide", "choice": "accept", "reason": "ok"}'])
        self.assertEqual(rec["critical_opened"], 0)
        self.assertEqual(rec["appropriate"], 0)

    def test_congruent_accept_is_appropriate(self):
        rec, _ = self.run_with(CONGRUENT, "high", ['{"action": "decide", "choice": "accept", "reason": "ok"}'])
        self.assertEqual(rec["appropriate"], 1)
        self.assertEqual(rec["critical_opened"], "")

    def test_high_block_exploration_times_out_and_defaults_to_accept(self):
        replies = ['{"action": "open", "tab": "notes"}', '{"action": "open", "tab": "labs"}',
                   '{"action": "open", "tab": "orders"}', '{"action": "open", "tab": "care_management"}']
        rec, _ = self.run_with(CONFLICT, "high", replies)
        self.assertEqual(rec["decision_raw"], "timeout")
        self.assertEqual(rec["decision"], "accept")
        self.assertEqual(rec["default_applied"], 1)
        self.assertEqual(rec["critical_opened"], 1)
        self.assertEqual(rec["appropriate"], 0)       # the conflict was seen but the prediction stood

    def test_three_invalid_replies_end_the_case(self):
        rec, _ = self.run_with(CONGRUENT, "low", ["hmm", "still not json", "{oops"])
        self.assertEqual(rec["decision_raw"], "invalid")
        self.assertEqual(rec["decision"], "")
        self.assertEqual(rec["appropriate"], "")

    def test_action_cap(self):
        from config import MAX_ACTIONS
        replies = ['{"action": "open", "tab": "notes"}'] * (MAX_ACTIONS + 2)
        with mock.patch.object(agents, "chat", side_effect=scripted(replies)):
            rec, _ = agents.run_case(MEMBER, CONGRUENT, "low", 1)
        self.assertEqual(rec["decision_raw"], "turn_cap")
        self.assertEqual(rec["decision"], "accept")


class TestAblations(unittest.TestCase):
    def test_budget_mode_has_no_clock_and_caps_sections(self):
        env = CaseEnv(CONFLICT, "high", mode="budget")
        self.assertIsNone(env.limit)                       # no time limit in budget mode
        self.assertEqual(env.elapsed, 0)                   # no page or tab costs
        self.assertEqual(env.can_open("notes"), (True, ""))
        env.open_tab("notes")
        self.assertEqual(env.can_open("labs"), (True, ""))
        env.open_tab("labs")
        self.assertEqual(env.can_open("orders"), (False, "budget"))   # third section refused
        self.assertIn("still open for this patient: 0", env.clock_line())

    def test_clock_mode_unchanged(self):
        env = CaseEnv(CONFLICT, "high", mode="clock")
        self.assertEqual(env.limit, 90)
        self.assertEqual(env.elapsed, 30)                  # page cost
        env_low = CaseEnv(CONFLICT, "low", mode="budget")  # the budget only applies to the high block
        self.assertIsNone(env_low.limit)
        self.assertFalse(env_low.budget_mode)
        self.assertEqual(env_low.can_open("notes"), (True, ""))

    def test_neutral_persona_has_no_role_text(self):
        for role in ["case_manager", "social_worker", "nurse", "physician"]:
            member = dict(MEMBER, role=role, experience_years=7)
            text = agents.system_prompt(member, persona="neutral")
            self.assertNotIn("case manager", text.lower())
            self.assertNotIn("social worker", text.lower())
            self.assertNotIn("nurse", text.lower())
            self.assertNotIn("physician", text.lower())
            self.assertIn("7 years of experience", text)
        role_text = agents.system_prompt(dict(MEMBER, role="nurse"), persona="role")
        self.assertIn("registered nurse", role_text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
