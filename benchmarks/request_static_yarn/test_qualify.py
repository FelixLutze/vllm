# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

from qualify import CASES, check_delta, check_usage, factor_counts, make_prompt


class QualificationTests(unittest.TestCase):
    def test_aggregate_counter_labels(self):
        metrics = '\n'.join([
            '# TYPE vllm:request_static_yarn_factor_total counter',
            'vllm:request_static_yarn_factor_total{factor="1",engine="0"} 2.0',
            'vllm:request_static_yarn_factor_total{engine="1",factor="1"} 3.0',
            'vllm:request_static_yarn_factor_total{factor="2"} 0',
            'vllm:request_static_yarn_factor_total{factor="4"} 1',
        ])
        self.assertEqual(factor_counts(metrics), {1: 5, 2: 0, 4: 1})

    def test_counter_missing_or_invalid(self):
        for metrics in ('', 'vllm:request_static_yarn_factor_total{factor="1"} NaN'):
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                factor_counts(metrics)

    def test_counter_poll_and_wrong_profile(self):
        before = {1: 2, 2: 3, 4: 0}
        self.assertFalse(check_delta(before, before, 2))
        self.assertTrue(check_delta(before, {1: 2, 2: 4, 4: 0}, 2))
        for after in ({1: 3, 2: 3, 4: 0}, {1: 2, 2: 5, 4: 0},
                      {1: 1, 2: 3, 4: 0}):
            with self.subTest(after=after), self.assertRaises(ValueError):
                check_delta(before, after, 2)

    def test_exact_prompt_lengths_and_boundaries(self):
        self.assertEqual(make_prompt([1, 2, 3], 5), [1, 2, 3, 1, 2])
        self.assertEqual(len(make_prompt([1, 2, 3], 999999)), 999999)
        for total, expected, _ in CASES:
            self.assertEqual(next(f for f in (1, 2, 4) if total <= 262144*f),
                             expected)
        with self.assertRaises(ValueError):
            make_prompt([], 1)

    def test_cache_isolation_and_same_profile_reuse(self):
        response = {"usage": {"prompt_tokens": 8192, "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 0}},
                    "choices": [{"finish_reason": "stop"}]}
        self.assertEqual(check_usage(response, 8192, False), 0)
        with self.assertRaises(ValueError):
            check_usage(response, 8192, True)
        response["usage"]["prompt_tokens_details"]["cached_tokens"] = 4096
        self.assertEqual(check_usage(response, 8192, True), 4096)
        with self.assertRaises(ValueError):
            check_usage(response, 8192, False)
        with self.assertRaises(ValueError):
            check_usage(response, 4096, True)
        response["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            check_usage(response, 8192, True)


if __name__ == "__main__":
    unittest.main()
