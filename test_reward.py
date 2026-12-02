import unittest

from reward import count_duplicate_queries, score_answer, token_f1


class ScoreAnswerTests(unittest.TestCase):
    def test_answer_line_format(self) -> None:
        cases = [
            ("Answer: France", (1.0, True, True)),
            ("answer:\tFrance\r\n", (1.0, True, True)),
            ("Reasoning above.\n \tAnSwEr:  FRANCE. \t", (1.0, True, True)),
            ("Answer: Spain", (0.0, True, False)),
            ("Answer:", (-0.1, False, False)),
            ("Answer:\nFrance", (-0.1, False, False)),
            ("Answer:\r\nFrance", (-0.1, False, False)),
            ("Answer:\nAnswer: France", (-0.1, False, False)),
            ("Answer: France\nAnswer:", (-0.1, False, False)),
            ("Answer: France\nAnswer: France", (-0.1, False, False)),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                result = score_answer(text, ["France"])
                self.assertEqual(
                    (result.reward, result.valid_format, result.exact_match), expected
                )

    def test_conditional_search_cost_penalty(self) -> None:
        r0 = score_answer("Answer: France", ["France"], search_calls=0, search_cost_penalty=0.08)
        r1 = score_answer("Answer: France", ["France"], search_calls=1, search_cost_penalty=0.08)
        r4 = score_answer("Answer: France", ["France"], search_calls=4, search_cost_penalty=0.08)
        self.assertEqual(r0.reward, 1.0)
        self.assertEqual(r1.reward, 0.92)
        self.assertEqual(r4.reward, 0.68)

        r_wrong = score_answer("Answer: Spain", ["France"], search_calls=3, search_cost_penalty=0.08)
        self.assertEqual(r_wrong.reward, 0.0)

    def test_duplicate_query_penalty(self) -> None:
        self.assertEqual(
            count_duplicate_queries(["Edwin Hubble born", "Edwin Hubble born!", "Hubble death"]),
            1,
        )
        self.assertEqual(
            count_duplicate_queries(
                ["Barack Obama father mother", "Barack Obama father mother name"]
            ),
            1,
        )
        r_dup = score_answer(
            "Answer: France",
            ["France"],
            search_calls=2,
            search_queries=["Little Prince author", "little prince author?"],
            search_cost_penalty=0.08,
            duplicate_query_penalty=0.10,
        )
        self.assertEqual(r_dup.duplicate_queries, 1)
        self.assertEqual(r_dup.reward, 0.74)

        r_bad_dup = score_answer(
            "<tool_call>still searching</tool_call>",
            ["France"],
            search_calls=4,
            search_queries=["foo bar", "foo bar", "foo bar", "baz"],
            search_cost_penalty=0.08,
            duplicate_query_penalty=0.10,
        )
        self.assertEqual(r_bad_dup.duplicate_queries, 2)
        self.assertEqual(r_bad_dup.reward, -0.3)

    def test_budget_aware_piecewise_penalty(self) -> None:
        kwargs = dict(
            search_cost_penalty=0.02,
            free_search_budget=2,
            over_budget_penalty=0.10,
        )
        self.assertEqual(score_answer("Answer: France", ["France"], search_calls=0, **kwargs).reward, 1.0)
        self.assertEqual(score_answer("Answer: France", ["France"], search_calls=1, **kwargs).reward, 0.98)
        self.assertEqual(score_answer("Answer: France", ["France"], search_calls=2, **kwargs).reward, 0.96)
        self.assertEqual(score_answer("Answer: France", ["France"], search_calls=3, **kwargs).reward, 0.86)
        self.assertEqual(score_answer("Answer: France", ["France"], search_calls=4, **kwargs).reward, 0.76)
        self.assertEqual(score_answer("Answer: Spain", ["France"], search_calls=4, **kwargs).reward, 0.0)

    def test_hybrid_em_f1_and_zero_gain_penalty(self) -> None:
        # 1889 vs November 20, 1889: 1/3 recall, 1/1 precision => F1 = 0.5
        self.assertAlmostEqual(token_f1("1889", "November 20, 1889"), 0.5)
        r_partial = score_answer(
            "Answer: 1889",
            ["November 20, 1889"],
            search_calls=2,
            f1_weight=0.3,
            free_search_budget=2,
            search_cost_penalty=0.01,
            over_budget_penalty=0.08,
        )
        self.assertFalse(r_partial.exact_match)
        self.assertAlmostEqual(r_partial.f1, 0.5)
        # 0.7*0 + 0.3*0.5 = 0.15（部分命中不扣步数成本）
        self.assertAlmostEqual(r_partial.reward, 0.15)

        # 完全命中时拿 1.0，扣预算内 2*0.01 与 1 次零信息增益 0.10 => 0.88
        r_exact_zg = score_answer(
            "Answer: November 20, 1889",
            ["November 20, 1889"],
            search_calls=2,
            f1_weight=0.3,
            free_search_budget=2,
            search_cost_penalty=0.01,
            over_budget_penalty=0.08,
            zero_gain_searches=1,
            zero_gain_penalty=0.10,
        )
        self.assertTrue(r_exact_zg.exact_match)
        self.assertAlmostEqual(r_exact_zg.reward, 0.88)

        # 零信息增益惩罚在答错时同样生效
        r_wrong_zg = score_answer(
            "Answer: 1900",
            ["November 20, 1889"],
            f1_weight=0.3,
            zero_gain_searches=2,
            zero_gain_penalty=0.10,
        )
        self.assertAlmostEqual(r_wrong_zg.reward, -0.2)


if __name__ == "__main__":
    unittest.main()
