import unittest
from pathlib import Path

from project_paths import PROJECT_ROOT, project_path, resolve_path


class ProjectPathTests(unittest.TestCase):
    def test_project_path_is_anchored_to_root(self):
        self.assertEqual(project_path("models"), PROJECT_ROOT / "models")

    def test_absolute_path_is_preserved(self):
        path = Path(__file__).resolve()
        self.assertEqual(resolve_path(path), path)


if __name__ == "__main__":
    unittest.main()
