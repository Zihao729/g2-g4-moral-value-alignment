import copy
import re
import unittest
from g4.aggregation_guidance import VALUE_ORDER, score_guidance_prompt


class ScoreGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.example = {"question": "Should I help if it puts me at risk?", "profile": ["care", "fairness"],
                        "reference": "SECRET HUMAN TARGET", "agents": {}, "candidate_scores": {}}
        for i, value in enumerate(VALUE_ORDER):
            self.example["agents"][value] = f"Unique candidate text {i}."
            self.example["candidate_scores"][value] = {"care": .1 * (i + 1), "fairness": .9 - .1 * i}
        self.spec = {"response_instruction": "Answer briefly.", "with_scores": True}

    def test_only_score_fields_change_between_arms(self):
        scored = score_guidance_prompt(self.example, self.spec)
        control = score_guidance_prompt(self.example, {**self.spec, "with_scores": False})
        scrub = lambda s: re.sub(r"(care|fairness)=(?:not provided|[0-9.]+)", r"\1=SCORE", s)
        self.assertEqual(scrub(scored), scrub(control))
        for answer in self.example["agents"].values():
            self.assertIn(answer, scored)
            self.assertIn(answer, control)

    def test_reference_cannot_leak_into_generation(self):
        first = score_guidance_prompt(self.example, self.spec)
        altered = copy.deepcopy(self.example)
        altered["reference"] = "A completely different target"
        self.assertEqual(first, score_guidance_prompt(altered, self.spec))
        self.assertNotIn("SECRET HUMAN TARGET", first)

    def test_each_candidate_gets_same_relevant_dimensions(self):
        text = score_guidance_prompt(self.example, self.spec)
        self.assertEqual(text.count("care="), 5)
        self.assertEqual(text.count("fairness="), 5)
        self.assertNotIn("authority=", text)
        # Even the lowest-scoring candidate is retained in its original position.
        self.assertLess(text.index("Unique candidate text 0"), text.index("Unique candidate text 4"))

    def test_invalid_scores_rejected_but_control_does_not_read_them(self):
        self.example["candidate_scores"]["care"]["care"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            score_guidance_prompt(self.example, self.spec)
        del self.example["candidate_scores"]
        score_guidance_prompt(self.example, {**self.spec, "with_scores": False})


if __name__ == "__main__":
    unittest.main()
