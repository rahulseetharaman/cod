"""
Unit tests for sequential CoD (no network, no GPU).

  browser_env/bin/python3 -m unittest discover -s seq_cod/tests -t .
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import unittest

from seq_cod import analyze as A
from seq_cod import program as P

INTENT = "Find concert tickets in my usual city within my typical budget"
PHRASE = "my typical budget"
CANDS = ["under $75 per ticket", "under $120 per ticket", "under $40"]
EVIDENCE = [
    "[2024-04-11] [purchase] bought festival tickets, general admission, budget under $75 (site: ticketcenter)",
    "[2024-05-30] [web_visit] pop concert tickets under $120 for lower bowl seats (site: ticketcenter)",
    "[2024-10-25] [web_search] art exhibition tickets under $40 for an evening slot (site: ticketcenter)",
]


def good_program() -> dict:
    return {
        "has_dependency": True, "decision_type": "category_conditioned",
        "rationale_for_dependency": "Budget depends on event category.",
        "steps": [
            {"id": "d1", "kind": "choice", "question": "Which event category is this task about?",
             "options": ["pop concert", "festival", "art exhibition"], "output_var": "event_category",
             "depends_on": []},
            {"id": "d2", "kind": "choice", "output_var": "category_budget", "depends_on": ["d1"],
             "branches": {
                 "pop concert": {"question": "What ticket budget does the user set for pop concerts?",
                                 "options": ["under $120", "under $75"]},
                 "festival": {"question": "What ticket budget does the user set for festivals?",
                              "options": ["under $75", "under $40"]},
                 "art exhibition": {"question": "What ticket budget does the user set for art exhibitions?",
                                    "options": ["under $40", "under $75"]},
                 "undetermined": {"question": "Does the user use one ticket budget across all event types?",
                                  "options": ["yes", "no"]}}},
        ]}


def validate(prog):
    return P.validate_program(prog, intent=INTENT, phrase=PHRASE, candidates=CANDS, evidence_lines=EVIDENCE)


class TestParsing(unittest.TestCase):
    def test_extract_fenced_and_prose(self):
        obj = {"has_dependency": False, "steps": []}
        self.assertEqual(P.extract_json(f"Sure!\n```json\n{json.dumps(obj)}\n```\nDone."), obj)
        self.assertEqual(P.extract_json(f"Here it is: {json.dumps(obj)} thanks"), obj)
        self.assertEqual(P.extract_json(f"<think>{{not json}}</think>{json.dumps(obj)}"), obj)

    def test_extract_braces_inside_strings(self):
        obj = {"has_dependency": False, "rationale_for_dependency": "uses {curly} text", "steps": []}
        self.assertEqual(P.extract_json("x " + json.dumps(obj) + " y"), obj)

    def test_extract_failures(self):
        with self.assertRaises(ValueError):
            P.extract_json("no json here")
        with self.assertRaises(ValueError):
            P.extract_json('{"a": 1')


class TestValidation(unittest.TestCase):
    def test_valid_program_normalised(self):
        prog, errors, _ = validate(good_program())
        self.assertEqual(errors, [])
        self.assertIn(P.UNDETERMINED, [P._norm(o) for o in prog["steps"][0]["options"]])
        self.assertEqual(set(prog["steps"][1]["branches"]), set(P.step_values(prog["steps"][0])))

    def test_no_dependency_is_valid_fallback(self):
        prog, errors, _ = validate({"has_dependency": False, "decision_type": "other",
                                    "rationale_for_dependency": "single value", "steps": []})
        self.assertEqual(errors, [])
        self.assertFalse(prog["has_dependency"])
        self.assertEqual(prog["steps"], [])

    def test_missing_branch_rejected(self):
        p = good_program()
        del p["steps"][1]["branches"]["festival"]
        prog, errors, _ = validate(p)
        self.assertIsNone(prog)
        self.assertTrue(any("no branch" in e for e in errors))

    def test_uncertainty_branch_required(self):
        p = good_program()
        del p["steps"][1]["branches"]["undetermined"]
        self.assertIsNone(validate(p)[0])

    def test_branch_for_impossible_value_rejected(self):
        p = good_program()
        p["steps"][1]["branches"]["opera"] = {"question": "Budget for opera?", "options": ["under $40"]}
        self.assertIsNone(validate(p)[0])

    def test_identical_branches_rejected(self):
        p = good_program()
        same = {"question": "What ticket budget does the user set?", "options": ["under $75", "under $40"]}
        p["steps"][1]["branches"] = {k: copy.deepcopy(same) for k in p["steps"][1]["branches"]}
        prog, errors, _ = validate(p)
        self.assertIsNone(prog)
        self.assertTrue(any("does not depend" in e for e in errors))

    def test_dependency_structure(self):
        p = good_program()
        p["steps"][0]["depends_on"] = ["d2"]
        self.assertIsNone(validate(p)[0])                                   # step 1 cannot depend
        p = good_program()
        p["steps"][1]["depends_on"] = ["d9"]
        self.assertIsNone(validate(p)[0])                                   # unknown parent
        p = good_program()
        p["steps"] = p["steps"][:1]
        self.assertIsNone(validate(p)[0])                                   # a chain needs >= 2 steps
        p = good_program()
        extra = copy.deepcopy(p["steps"][1]); extra["id"] = "d3"; extra["output_var"] = "x3"
        p["steps"] += [copy.deepcopy(extra) | {"id": f"d{k}", "output_var": f"x{k}"} for k in (3, 4)]
        self.assertIsNone(validate(p)[0])                                   # max 3 steps

    def test_ungrounded_option_rejected(self):
        p = good_program()
        p["steps"][0]["options"] = ["pop concert", "symphony gala", "art exhibition"]
        prog, errors, _ = validate(p)
        self.assertIsNone(prog)
        self.assertTrue(any("not grounded" in e for e in errors))

    def test_leading_question_rejected(self):
        p = good_program()
        p["steps"][0]["question"] = "Which option is correct for this user?"
        self.assertIsNone(validate(p)[0])

    def test_answer_or_gold_fields_rejected(self):
        p = good_program()
        p["gold"] = "under $40"
        self.assertIsNone(validate(p)[0])
        p = good_program()
        p["steps"][0]["answer"] = "festival"
        self.assertIsNone(validate(p)[0])


def fake_ask(answers: dict[str, str], log: list):
    """Answer by question substring; records every question asked."""
    def ask(kind, question, options):
        log.append(question)
        for frag, val in answers.items():
            if frag in question:
                return {"value": val, "distribution": {val: 0.9}, "p_yes": None}
        return {"value": P.UNDETERMINED, "distribution": {P.UNDETERMINED: 1.0}, "p_yes": None}
    return ask


class TestExecution(unittest.TestCase):
    def setUp(self):
        self.prog, errors, _ = validate(good_program())
        assert not errors, errors

    def test_downstream_depends_on_upstream_value(self):
        log_a, log_b = [], []
        state_a, trace_a = P.execute_program(self.prog, fake_ask({"category": "festival", "festivals": "under $75"}, log_a))
        state_b, trace_b = P.execute_program(self.prog, fake_ask({"category": "art exhibition", "art": "under $40"}, log_b))
        self.assertNotEqual(log_a[1], log_b[1])                             # different D2 question
        self.assertEqual(trace_a[1]["branch"], "festival")
        self.assertEqual(state_a["category_budget"]["value"], "under $75")
        self.assertEqual(state_b["category_budget"]["value"], "under $40")

    def test_uncertainty_routes_to_undetermined_branch(self):
        _, trace = P.execute_program(self.prog, fake_ask({}, []))
        self.assertEqual(trace[1]["branch"], P.UNDETERMINED)
        self.assertIn("one ticket budget", trace[1]["question"])

    def test_forced_value_skips_question_and_rerenders(self):
        log = []
        state, trace = P.execute_program(self.prog, fake_ask({"pop concerts": "under $120"}, log), {"d1": "pop concert"})
        self.assertEqual(len(log), 1)                                       # d1 not asked
        self.assertTrue(trace[0]["forced"])
        self.assertIn("pop concerts", trace[1]["question"])

    def test_noul_thresholds(self):
        self.assertEqual(P.noul_value(0.9), "yes")
        self.assertEqual(P.noul_value(0.1), "no")
        self.assertEqual(P.noul_value(0.5), P.UNDETERMINED)
        self.assertEqual(P.noul_value(None), P.UNDETERMINED)

    def test_parallel_asks_every_branch_independently(self):
        qs = P.parallel_questions(self.prog)
        self.assertEqual(len(qs), 1 + len(self.prog["steps"][1]["branches"]))
        self.assertTrue(all(q["kind"] in ("choice", "noul") for q in qs))

    def test_renderers(self):
        state, trace = P.execute_program(self.prog, fake_ask({"category": "festival", "festivals": "under $75"}, []))
        self.assertIn('"event_category"', P.render_state(state))
        self.assertIn("d2. Q:", P.render_transcript(trace))


class TestNoLeakage(unittest.TestCase):
    def test_generator_prompt_has_no_gold_inputs(self):
        params = set(inspect.signature(P.build_generator_prompt).parameters)
        self.assertEqual(params, {"intent", "phrase", "candidates", "evidence_lines", "feedback"})
        prompt = P.build_generator_prompt(INTENT, PHRASE, CANDS, EVIDENCE)
        for word in ("gold", "ground truth", "cand_ok", "correct candidate is", "baseline"):
            self.assertNotIn(word, prompt.lower())


class TestScoring(unittest.TestCase):
    def rows(self):
        def r(p, noq, seq):
            return {"persona": p, "eval": {"jc_noq": noq, "jc_parallel": noq, "jc_seq_text": seq, "jc_seq_state": seq}}
        return [r("a", True, True), r("a", True, False), r("b", False, True), r("b", False, True), r("c", False, False)]

    def test_paired_counts(self):
        s = A.paired(self.rows(), "jc_seq_state")
        self.assertEqual((s["fixed"], s["broke"], s["unchanged_correct"], s["unchanged_wrong"]), (2, 1, 1, 1))
        self.assertAlmostEqual(s["accuracy"], 3 / 5)

    def test_mcnemar(self):
        self.assertEqual(A.mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(A.mcnemar_p(0, 6), 2 / 64)

    def test_bootstrap_point_estimate(self):
        point, lo, hi = A.bootstrap_diff(self.rows(), "jc_seq_state", reps=200)
        self.assertAlmostEqual(point, (2 - 1) / 5)
        self.assertLessEqual(lo, hi)


class TestRunnerFallbackAndFreezing(unittest.TestCase):
    """Uses the real runner with the Jev decider stubbed (skipped if the pipeline can't import, e.g. no key)."""

    @classmethod
    def setUpClass(cls):
        try:
            from seq_cod import run as R
        except BaseException as e:                       # noqa: BLE001 (SystemExit when no Jev key)
            raise unittest.SkipTest(f"runner import unavailable: {e}")
        cls.R = R

    def setUp(self):
        self.calls = []

        async def fake_choose(state, question, options):
            self.calls.append(list(options))
            return options[0], [1.0] + [0.0] * (len(options) - 1)
        self._orig = self.R.E.jev_choose
        self.R.E.jev_choose = fake_choose
        self.rec = {"key": "T|slot|x", "task_id": "T", "persona": "P", "split": "dev", "intent": INTENT,
                    "kind": "slot", "phrase": PHRASE, "slot_type": "budget", "candidates": CANDS, "evidence": EVIDENCE}

    def tearDown(self):
        self.R.E.jev_choose = self._orig

    def test_fallback_copies_direct_decision(self):
        out = asyncio.run(self.R.run_decision(self.rec, {"status": "no_dependency", "program": {"has_dependency": False}}))
        self.assertTrue(out["fallback"])
        self.assertEqual(out["jev_calls"], 1)
        for arm in ("jc_parallel", "jc_seq_text", "jc_seq_state"):
            self.assertEqual(out[arm], out["jc_noq"])
        self.assertNotIn("eval", out)                     # scoring happens separately

    def test_invalid_program_falls_back(self):
        out = asyncio.run(self.R.run_decision(self.rec, {"status": "invalid", "program": None}))
        self.assertTrue(out["fallback"])

    def test_final_choice_always_over_frozen_candidates(self):
        prog, _, _ = validate(good_program())
        R = self.R
        orig_ask, orig_batch = R._ask_sync, R._ask_batch_sync
        R._ask_sync = lambda state, k, q, o: {"value": (o or ["yes"])[0], "distribution": {(o or ["yes"])[0]: 1.0}, "p_yes": None}
        R._ask_batch_sync = lambda state, qs: ([{**q, "value": "undetermined"} for q in qs], 1)
        try:
            out = asyncio.run(R.run_decision(self.rec, {"status": "dependency", "program": prog}))
        finally:
            R._ask_sync, R._ask_batch_sync = orig_ask, orig_batch
        self.assertFalse(out["fallback"])
        self.assertEqual(len(self.calls), 4)              # noq + parallel + seq_text + seq_state
        self.assertTrue(all(c == CANDS for c in self.calls))


class TestFailedCallsNeverBecomePicks(unittest.TestCase):
    """A failed decider/answerer call must be recorded as a failure, never turned into a pick."""

    @classmethod
    def setUpClass(cls):
        try:
            from seq_cod import run as R
        except BaseException as e:                       # noqa: BLE001
            raise unittest.SkipTest(f"runner import unavailable: {e}")
        cls.E = R.E

    def test_failed_choice_returns_no_pick(self):
        E = self.E
        orig = E._jev_choose_sync
        E._jev_choose_sync = lambda state, question, options: []          # simulate a call that failed after retries
        try:
            pick, probs = asyncio.run(E.jev_choose("state", "q?", ["a", "b", "c"]))
        finally:
            E._jev_choose_sync = orig
        self.assertIsNone(pick)
        self.assertEqual(probs, [])

    def test_decision_failed_detection(self):
        E = self.E
        ok = {"candidates": ["a", "b"], "jc_noq": "a", "questions": [{"p": 0.7}], "jc_choiceq_trace": [{"a": {"x": 1}}]}
        self.assertFalse(E.decision_failed(ok))
        self.assertTrue(E.decision_failed({**ok, "jc_noq": None}))
        self.assertTrue(E.decision_failed({**ok, "questions": [{"p": None}]}))
        self.assertTrue(E.decision_failed({**ok, "jc_choiceq_trace": [{"a": None}]}))
        self.assertFalse(E.decision_failed({"candidates": ["a"], "jc_noq": None}))   # nothing to decide
        self.assertFalse(E.decision_failed({"candidates": ["x.com", "y.com"], "explicit": "x.com", "jc_noq": "x.com"}))


if __name__ == "__main__":
    unittest.main()
