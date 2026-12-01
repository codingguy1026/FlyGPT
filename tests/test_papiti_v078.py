import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import train_papiti_v078 as experiment


class Tokenizer:
    def encode(self, text):
        return [9, 10] if text.endswith(" ") else [9, 10, 11]

    def prompt(self, text):
        return [1, 2, 3]


class Model:
    config = SimpleNamespace(context=5)
    training = True

    def train(self, mode):
        self.training = mode


class EnglishMiningTests(unittest.TestCase):
    def test_only_selected_english_train_prefixes_are_eligible(self):
        def row(ident, language, text):
            return {"id": ident, "lang": language, "text": text}

        selected = [
            row("en", "en", "A little bird flew."),
            row("ko", "ko", "나는 오늘 학교에 갔다."),
            row("overlap", "en", "We saw something."),
            row("diagnostic", "en", "They were outside."),
        ]
        rows = {
            "train": selected + [row("unselected", "en", "Never use this.")],
            "valid": [row("held", "en", "We saw a bird.")],
            "old_valid": [],
        }
        dev = [SimpleNamespace(lang="en", good="They were here.", bad="They was here.")]
        with patch.object(experiment, "PREFIXES", {"en": ()}), patch.object(
            experiment, "NEW_PREFIXES", {"en": ()}
        ):
            candidates, natural = experiment.mining_inputs(
                Tokenizer(), [([], [8] * 6)], selected, rows, dev
            )
        self.assertEqual(candidates, [("en", "A little ", [9, 10, 11])])
        self.assertEqual(natural, {(8,)})

    def test_refresh_uses_current_model_and_greedy_sliding_context(self):
        model = Model()
        candidates = [("en", "A little ", [9, 10, 11])]

        def rollout(current, tok, prompt, prefix, temperature, seed):
            self.assertIs(current, model)
            self.assertEqual((prompt, prefix, temperature), (experiment.PROMPTS["en"], "A little ", 0.))
            current.train(False)
            return {"generated_token_ids": [current.bad] * 8}

        with patch.object(experiment, "trace", side_effect=rollout):
            model.bad = 7
            first = experiment.mine(model, Tokenizer(), candidates, set(), 1, 42)
            model.bad = 8
            second = experiment.mine(model, Tokenizer(), candidates, set(), 1, 42)
        self.assertEqual(first, [{"lang": "en", "source_id": "en", "context": [7] * 5, "bad": 7}])
        self.assertEqual(second[0]["bad"], 8)
        self.assertTrue(model.training)

    def test_natural_loops_and_matching_gold_are_excluded(self):
        candidates = [("en", "A little ", [9, 10] + [7] * 6)]
        with patch.object(experiment, "trace", return_value={"generated_token_ids": [7] * 6}):
            self.assertEqual(experiment.mine(Model(), Tokenizer(), candidates, set(), 1, 42), [])
            candidates = [("en", "A little ", [9, 10, 11])]
            self.assertEqual(experiment.mine(Model(), Tokenizer(), candidates, {(7,)}, 1, 42), [])
