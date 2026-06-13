import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"

REQUIRED_KEYS = {
    "DATA_SOURCE",
    "SHUFFLE_SEED",
    "ADVANTAGE_ESTIMATOR",
    "NUM_GENERATIONS",
    "NUM_BATCHES",
    "BETA",
    "EPSILON",
    "LEARNING_RATE",
    "LENGTH_PENALTY_WEIGHT",
    "WANDB_NAME",
}


def parse_env(path):
    values = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            raise AssertionError(f"malformed env line in {path}: {raw_line!r}")
        values[key] = value
    return values


class ExperimentManifestTests(unittest.TestCase):
    def test_every_experiment_has_config_and_results(self):
        dirs = [p for p in EXPERIMENTS.iterdir() if p.is_dir()]
        self.assertGreaterEqual(len(dirs), 1)
        for exp_dir in dirs:
            with self.subTest(experiment=exp_dir.name):
                self.assertTrue((exp_dir / "config.env").is_file())
                self.assertTrue((exp_dir / "results.md").is_file())

    def test_configs_have_required_keys(self):
        for config_path in EXPERIMENTS.glob("*/config.env"):
            with self.subTest(config=config_path):
                values = parse_env(config_path)
                missing = REQUIRED_KEYS - values.keys()
                self.assertFalse(missing, f"missing keys: {sorted(missing)}")

    def test_configs_do_not_embed_personal_paths(self):
        for config_path in EXPERIMENTS.glob("*/config.env"):
            values = parse_env(config_path)
            for key, value in values.items():
                with self.subTest(config=config_path, key=key):
                    self.assertNotIn("/home/", value)
                    self.assertNotIn("/Users/", value)

    def test_wandb_names_are_unique(self):
        names = []
        for config_path in EXPERIMENTS.glob("*/config.env"):
            names.append(parse_env(config_path)["WANDB_NAME"])
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
