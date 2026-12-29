"""Repository rules. Runs without a GPU, waldo or third-party packages."""
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Experiments(unittest.TestCase):
    def test_every_experiment_has_a_note(self):
        folders = [p for p in (ROOT / "experiments").iterdir() if p.is_dir()]
        self.assertTrue(folders)
        self.assertEqual([p.name for p in folders if not (p / "README.md").is_file()], [])


if __name__ == "__main__":
    unittest.main()
