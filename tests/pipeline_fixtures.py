"""Isolated, synthetic inputs for the local data and feature stage tests."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import yaml

import pipeline_contract as c


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / c.PROJECT / "src"


def module(script):
    spec = spec_from_file_location(Path(script).stem, SRC / script)
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def put(path, contents=b"fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)


class LocalPipelineCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ingest = module("data/data_ingestion.py")
        cls.prep = module("data/data_preprocessing.py")
        cls.feature = module("features/feature_engineering.py")
        cls.build = module("models/model_building.py")
        cls.evaluate = module("models/model_evaluation.py")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        put(Path("params.yaml"), (ROOT / "params.yaml").read_bytes())

    def ingest_sample(self):
        # Numbers distinguish source groups but are removed by text-v2.
        rows = [("great acting " + str(i) if i % 2 else "poor story " + str(i), i % 2)
                for i in range(60)]
        rows.extend([("the", 0), ("NA", 1), *rows[:8]])
        frame = pd.DataFrame(rows, columns=["review", "sentiment"])
        path = Path("params.yaml")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["data_ingestion"].update(expected_rows=len(frame), dataset_kind="synthetic")
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        put(c.SOURCE, frame.to_csv(index=False).encode("utf-8"))
        self.ingest.main()
        return frame

    def preprocess_sample(self):
        frame = self.ingest_sample()
        self.prep.main()
        return frame

    def fitted_sample(self):
        """Reuse one tiny synthetic fit per class, always in a fresh private directory."""
        frame = self.preprocess_sample()
        path = Path("params.yaml")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["model_building"]["n_estimators"] = 1
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        cls = type(self)
        if not hasattr(cls, "_synthetic_fit"):
            self.build.main()
            cls._synthetic_fit = {p: p.read_bytes() for p in (c.MODEL, c.VECTORIZER, c.FIT)}
        else:
            for output, data in cls._synthetic_fit.items():
                put(output, data)
        return frame

    def sparse_sample(self):
        frame = self.fitted_sample()
        self.feature.main()
        return frame
