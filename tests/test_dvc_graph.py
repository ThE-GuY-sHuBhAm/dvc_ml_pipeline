"""Offline checks of dvc.yaml against the local code, parameters and file contracts."""

import ast
from graphlib import TopologicalSorter
from pathlib import Path
import shlex
import unittest

import yaml

import pipeline_contract as c


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {
    "data_ingestion": "data/data_ingestion.py",
    "data_preprocessing": "data/data_preprocessing.py",
    "model_building": "models/model_building.py",
    "feature_engineering": "features/feature_engineering.py",
    "model_evaluation": "models/model_evaluation.py",
}
INPUTS = {
    "data_ingestion": (c.SOURCE,),
    "data_preprocessing": (c.RAW_TRAIN, c.RAW_TEST, c.SPLIT),
    "model_building": (c.CLEAN_TRAIN, c.PREPROCESSING),
    "feature_engineering": (c.CLEAN_TRAIN, c.CLEAN_TEST, c.PREPROCESSING, c.VECTORIZER, c.FIT),
    "model_evaluation": (c.MODEL, c.VECTORIZER, c.TEST, c.TEST_LABELS, c.FEATURES, c.FIT, c.TRAINING),
}
OUTPUTS = {
    "data_ingestion": (c.RAW_TRAIN, c.RAW_TEST, c.SPLIT),
    "data_preprocessing": (c.CLEAN_TRAIN, c.CLEAN_TEST, c.PREPROCESSING),
    "model_building": (c.MODEL, c.VECTORIZER, c.FIT),
    "feature_engineering": (c.TRAIN, c.TRAIN_LABELS, c.TEST, c.TEST_LABELS, c.FEATURES, c.TRAINING),
    "model_evaluation": (c.METRICS, c.MATRIX, c.CANDIDATE),
}


def read_yaml(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


class TestLocalGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stages = read_yaml("dvc.yaml")["stages"]

    def test_exact_local_commands_and_dependencies(self):
        self.assertEqual(set(self.stages), set(SCRIPTS))
        for name, script in SCRIPTS.items():
            with self.subTest(stage=name):
                stage = self.stages[name]
                path = c.PROJECT / "src" / script
                self.assertEqual(shlex.split(stage["cmd"]), ["python", path.as_posix()])
                code = [path, Path("pipeline_contract.py")]
                if name == "data_ingestion":
                    code.append(Path("dataset_integrity.py"))
                elif name == "data_preprocessing":
                    code.extend(Path("review_text") / filename for filename in (
                        "__init__.py", "normalization.py", "version.py", "resources.py", "adapters.py"
                    ))
                else:
                    code.extend([Path("sparse_features.py"), Path("review_text/__init__.py"),
                                 Path("review_text/version.py")])
                    code.append(Path("model_manifest.py"))
                    if name == "model_building":
                        code.append(Path("training_workflow.py"))
                        code.extend(Path("review_text") / f for f in (
                            "normalization.py", "resources.py", "adapters.py"
                        ))
                for src in code:
                    self.assertTrue((ROOT / src).is_file(), src)
                self.assertCountEqual(stage["deps"], [p.as_posix() for p in (*code, *INPUTS[name])])
                self.assertCountEqual(stage["outs"], [p.as_posix() for p in OUTPUTS[name]])

    def test_dataset_identity_and_edges(self):
        pointer = read_yaml(str(c.SOURCE) + ".dvc")["outs"][0]
        self.assertEqual(pointer["path"], "imdb_dataset.csv")
        self.assertEqual(pointer["md5"], "325be553cb5850b6e67a01e716c3b3e8")
        self.assertEqual(pointer["size"], 66262310)
        producer = {c.SOURCE.as_posix(): "source"}
        for name, stage in self.stages.items():
            for path in stage["outs"]:
                self.assertNotIn(path, producer)
                self.assertIn("local", Path(path).parts)
                producer[path] = name
        graph = {name: {producer[p] for p in stage["deps"] if p in producer}
                 for name, stage in self.stages.items()}
        self.assertEqual(graph, {
            "data_ingestion": {"source"},
            "data_preprocessing": {"data_ingestion"},
            "model_building": {"data_preprocessing"},
            "feature_engineering": {"data_preprocessing", "model_building"},
            "model_evaluation": {"feature_engineering", "model_building"},
        })
        self.assertEqual(list(TopologicalSorter(graph).static_order()), ["source", *SCRIPTS])

    def test_parameters_match_actual_reads(self):
        config = read_yaml("params.yaml")
        self.assertEqual(set(config), set(SCRIPTS))
        for name, stage in self.stages.items():
            tree = ast.parse((ROOT / shlex.split(stage["cmd"])[1]).read_text(encoding="utf-8"))
            calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute) and n.func.attr == "settings"]
            sections = [name, "feature_engineering"] if name == "model_building" else [name]
            self.assertCountEqual([ast.literal_eval(call.args[0]) for call in calls], sections)
            expected = []
            for call in calls:
                section = ast.literal_eval(call.args[0])
                keys = {kw.arg for kw in call.keywords}
                self.assertEqual(keys, set(config[section]))
                expected.extend(f"{section}.{key}" for key in keys)
            self.assertCountEqual(stage["params"], expected)
        from review_text.version import PREPROCESSING_VERSION

        prep = config["data_preprocessing"]
        self.assertEqual(prep["preprocessing_version"], PREPROCESSING_VERSION)
        for manifest in ("requirements.txt", "requirements.lock.txt"):
            pins = (ROOT / manifest).read_text(encoding="utf-8").splitlines()
            self.assertIn("nltk==" + prep["nltk_version"], pins)

    def test_local_sources_have_no_tracking_or_release_imports(self):
        banned = {"mlflow", "dagshub", "boto3", "botocore", "register_model", "promote_model"}
        files = {dep for stage in self.stages.values() for dep in stage["deps"]
                 if dep.endswith(".py")}
        files.add((c.PROJECT / "src/run_pipeline.py").as_posix())
        for path in files:
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                else:
                    continue
                for module in modules:
                    self.assertFalse(set(module.split(".")) & banned, (path, module))


if __name__ == "__main__":
    unittest.main()
