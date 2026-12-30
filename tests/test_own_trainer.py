"""Experiment 006: split, batching and schedule need only the standard library."""
import importlib.util
import itertools
import json
import math
import pathlib
import sys
import tempfile
import unittest

EXPERIMENT = pathlib.Path(__file__).resolve().parent.parent / "experiments" / "006-own-trainer"


def load(name, filename):
    # Under its own name: experiment folders share file names such as train.py.
    spec = importlib.util.spec_from_file_location(name, EXPERIMENT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


data = load("own_data", "data.py")
schedule = load("own_schedule", "schedule.py")


class Layouts(unittest.TestCase):
    def test_every_block_is_used_and_no_other(self):
        for order in schedule.LAYOUTS.values():
            self.assertEqual(set(order), set(range(6)))

    def test_looped_layouts_match_in_depth(self):
        self.assertEqual(schedule.LAYOUTS["flat"], tuple(range(6)))
        self.assertEqual(len(schedule.LAYOUTS["loop2"]), 12)
        self.assertEqual(len(schedule.LAYOUTS["sandwich"]), 12)


class CarvedTest(unittest.TestCase):
    text = "".join(f"line {i:04d}\n" for i in range(1000))  # 10 bytes a line

    def test_blocks_are_spread_and_whole_lines(self):
        kept, test = data.carve_test(self.text, 500, blocks=5)
        lines = self.text.splitlines()
        held = test.splitlines()
        self.assertEqual(sorted(kept.splitlines() + held), lines)
        self.assertTrue(400 <= len(test) <= 600)
        numbers = [int(line.split()[1]) for line in held]
        for fifth in range(5):
            self.assertTrue(any(fifth * 200 <= n < (fifth + 1) * 200 for n in numbers))
        self.assertEqual((kept.splitlines()[0], kept.splitlines()[-1]), (lines[0], lines[-1]))

    def test_bad_sizes(self):
        for size in (0, -5, 6000):
            with self.assertRaises(ValueError):
                data.carve_test(self.text, size, blocks=5)

    def test_no_line_ends(self):
        with self.assertRaises(ValueError):
            data.carve_test("a" * 1000, 100, blocks=5)


class Split(unittest.TestCase):
    def test_tail_is_a_tenth(self):
        text = "".join(chr(97 + i % 26) for i in range(1005))
        train, held = data.split_tail(text)
        self.assertEqual((train + held, len(held)), (text, 101))

    def test_tail_is_capped(self):
        train, held = data.split_tail("a" * 3_000_000)
        self.assertEqual((len(train), len(held)), (3_000_000 - 262144, 262144))

    def test_cut_does_not_split_a_character(self):
        train, held = data.split_tail("é" * 10, fraction=0.15)
        self.assertEqual((train, held), ("é" * 9, "é"))

    def test_too_short(self):
        with self.assertRaises(ValueError):
            data.split_tail("a")

    def test_corpus_must_be_one_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "part.jsonl"
            path.write_text(json.dumps({"text": "x" * 100}) + "\n", encoding="utf-8")
            self.assertEqual(data.load_corpus(directory), ("x" * 90, "x" * 10))
            path.write_text(2 * (json.dumps({"text": "x"}) + "\n"), encoding="utf-8")
            with self.assertRaises(ValueError):
                data.load_corpus(directory)

    def test_no_files(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            data.read_records(directory)


class Batching(unittest.TestCase):
    def test_ids(self):
        self.assertEqual((data.PAD_ID, data.BOS_ID, data.EOS_ID), (0, 1, 2))
        self.assertEqual(data.encode("Aé"), [68, 198, 172, 2])

    def test_stream_repeats_the_record_and_crosses_its_end(self):
        # "abc" frames as 100 101 102 EOS; neighbouring windows share one id.
        windows = list(itertools.islice(data.training_windows("abc", 3), 3))
        self.assertEqual([w for w, _ in windows],
                         [[100, 101, 102, 2], [2, 100, 101, 102], [102, 2, 100, 101]])
        self.assertEqual([m for _, m in windows], [[1.0] * 3] * 3)

    def test_micro_batches_keep_stream_order(self):
        text = "abcdefghij" * 7
        batches = itertools.islice(data.micro_batches(text, 4, 8), 5)
        flat = [window for batch in batches for window in batch]
        self.assertEqual(flat, list(itertools.islice(data.training_windows(text, 4), 40)))

    def test_evaluation_windows_cover_each_target_once(self):
        windows = data.evaluation_windows("abcde", 4)  # five bytes and EOS
        self.assertEqual(windows, [([100, 101, 102, 103, 104], [1.0] * 4),
                                   ([104, 2, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])])
        self.assertEqual(len(data.evaluation_windows("abcd", 4)), 1)


class Schedule(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(schedule.STEPS, 1250)

    def test_learning_rate(self):
        low = schedule.LEARNING_RATE * schedule.MINIMUM_RATE_RATIO
        self.assertAlmostEqual(schedule.learning_rate(1), 4e-5)
        self.assertAlmostEqual(schedule.learning_rate(25), 1e-3)
        self.assertAlmostEqual(schedule.learning_rate(1250), low)
        self.assertAlmostEqual(schedule.learning_rate(5000), low)
        self.assertAlmostEqual(schedule.learning_rate(15, 25, warmup=5, minimum_rate_ratio=0.0),
                               1e-3 * 0.5 * (1 + math.cos(math.pi / 2)))

    def test_dropout_seed(self):
        self.assertEqual(schedule.dropout_seed(42, 2, 3), 42 ^ 2_000_009)
        self.assertEqual(schedule.dropout_seed(42, 2, 0, accumulation=1), 40)

    def test_evaluation_steps(self):
        due = [step for step in range(1, 121) if schedule.evaluation_due(step, 120)]
        self.assertEqual(due, [1, 50, 100, 120])

    def test_profile_differences(self):
        profile = {
            "steps": 1250, "batch_size": 64, "gradient_accumulation_steps": 8,
            "sequence_length": 256, "learning_rate": 0.001, "evaluate_every": 50,
            "optimizer": {"name": "adamw", "beta1": 0.9, "beta2": 0.95,
                          "epsilon": 1e-8, "weight_decay": 0.1},
            "schedule": {"name": "cosine", "warmup_steps": 25,
                         "minimum_rate_ratio": schedule.MINIMUM_RATE_RATIO},
        }
        self.assertEqual(schedule.profile_differences(profile), [])
        profile["optimizer"]["beta2"] = 0.999
        self.assertEqual(len(schedule.profile_differences(profile)), 1)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "mlx is not installed")
class Model(unittest.TestCase):
    def test_parameters_and_shape(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        sys.path.insert(0, str(EXPERIMENT))
        self.addCleanup(sys.path.remove, str(EXPERIMENT))  # model.py imports data.py
        model = load("own_model", "model.py").DecoderLM()
        model.eval()
        self.assertEqual(sum(v.size for _, v in tree_flatten(model.parameters())), 10_721_280)
        self.assertEqual(model(mx.zeros((2, 5), dtype=mx.int32)).shape, (2, 5, 259))


if __name__ == "__main__":
    unittest.main()
