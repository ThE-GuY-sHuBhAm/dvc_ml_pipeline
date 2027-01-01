"""Offline WP-03 checks. Only synthetic frames and local English data are used."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from review_text.adapters import (
    IncompatiblePreprocessingError,
    normalize_for_model,
    normalize_serving_review,
    normalize_training_review,
)
from review_text.resources import ResourceError, get_resources
from review_text.version import PREPROCESSING_VERSION


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "ml-pipeline-imdb-movies-review/src/data/data_preprocessing.py"


class TestAdapters(unittest.TestCase):
    def test_model_requires_explicit_metadata(self):
        with self.assertRaises(IncompatiblePreprocessingError):
            normalize_for_model("movies")
        for version in (None, "", "text-v1", "TEXT-V2", "text-v2 ", 2, True):
            with self.subTest(version=version):
                with self.assertRaises(IncompatiblePreprocessingError):
                    normalize_for_model("movies", model_metadata={"preprocessing_version": version})
        with self.assertRaises(IncompatiblePreprocessingError):
            normalize_for_model("movies", model_metadata={"n_features": 5000})

    def test_verified_model(self):
        self.assertEqual(PREPROCESSING_VERSION, "text-v2")
        metadata = {"preprocessing_version": "text-v2"}
        text = "I can’t recommend these movies."
        self.assertEqual(normalize_for_model(text, model_metadata=metadata), "cannot recommend movie")

    def test_invalid_inputs_propagate(self):
        for adapter in (normalize_training_review, normalize_serving_review):
            for value in (None, float("nan"), False, 42, ["review"]):
                with self.subTest(adapter=adapter.__name__, value=value):
                    with self.assertRaises(TypeError):
                        adapter(value)

    def test_training_preserves_missing_cells_index_and_labels(self):
        import pandas as pd

        normalize_frame = runpy.run_path(str(TRAINING))["normalize_text"]
        frame = pd.DataFrame(
            {
                "review": ["Movies", None, pd.NA, float("nan"), "A waste of time.", "!!!"],
                "sentiment": [1, 0, 1, 0, 0, 1],
                "other": list("abcdef"),
            },
            index=[7, 1, 7, 4, 3, 2],
        )
        expected = frame.copy()
        expected["review"] = ["movie", None, pd.NA, float("nan"), "waste time", ""]
        self.assertIs(normalize_frame(frame), frame)
        pd.testing.assert_frame_equal(frame, expected)

        invalid = pd.DataFrame({"review": ["Movies", 42]})
        original = invalid.copy()
        with self.assertRaises(TypeError):
            normalize_frame(invalid)
        pd.testing.assert_frame_equal(invalid, original)


class TestLocalResources(unittest.TestCase):
    def test_missing_resources_and_recovery(self):
        get_resources.cache_clear()
        with TemporaryDirectory() as empty, patch.object(
            os, "environ", {**os.environ, "NLTK_DATA": empty}
        ):
            for adapter in (normalize_training_review, normalize_serving_review):
                with self.assertRaisesRegex(ResourceError, "stopwords"):
                    adapter("movies")
            with self.assertRaises(IncompatiblePreprocessingError):
                normalize_for_model("movies", model_metadata={})
            with self.assertRaisesRegex(ResourceError, "stopwords"):
                normalize_for_model("movies", model_metadata={"preprocessing_version": "text-v2"})
            self.assertEqual(get_resources.cache_info().currsize, 0)

        resources = get_resources()
        self.assertIs(resources, get_resources())
        self.assertEqual(resources.lemmatize("mice"), "mouse")

    def test_corrupted_stopwords_do_not_fall_back(self):
        with TemporaryDirectory() as data, patch.object(
            os, "environ", {**os.environ, "NLTK_DATA": data}
        ):
            directory = Path(data) / "corpora/stopwords"
            directory.mkdir(parents=True)
            (directory / "english").write_bytes(b"unexpected vocabulary\n")
            get_resources.cache_clear()
            with self.assertRaisesRegex(ResourceError, "stopwords"):
                get_resources()

    def test_extracted_stopwords_and_zipped_wordnet_offline(self):
        # Exercise real readers in a fresh interpreter. A corpus already loaded
        # in the parent must not mask a missing or damaged copy in this root.
        get_resources()
        from nltk.corpus import stopwords, wordnet

        with TemporaryDirectory() as data:
            corpora = Path(data) / "corpora"
            (corpora / "stopwords").mkdir(parents=True)
            with stopwords.root.join("english").open() as stream:
                (corpora / "stopwords/english").write_bytes(stream.read())

            archive = corpora / "wordnet.zip"
            archive.write_bytes(b"incomplete archive")
            self._check_offline(data, expect_corruption=True)

            with ZipFile(archive, "w") as target:
                target.writestr("wordnet/", b"")
                for member in wordnet.fileids():
                    with wordnet.root.join(member).open() as stream:
                        target.writestr("wordnet/" + member, stream.read())
            self._check_offline(data, expect_corruption=False)

    def _check_offline(self, data: str, *, expect_corruption: bool) -> None:
        check = r"""
import os, sys

def guard(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "urllib.Request"}:
        raise AssertionError(event)
    if importing:
        if event in {"os.mkdir", "os.rename", "os.remove", "os.rmdir"}:
            raise AssertionError(event)
        if event == "open" and args[0] != os.devnull and args[2] & (
            os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR | os.O_APPEND
        ):
            raise AssertionError(args[0])

importing = True
sys.addaudithook(guard)
from review_text.adapters import normalize_training_review, normalize_serving_review
from review_text.resources import get_resources, ResourceError
if "nltk" in sys.modules or get_resources.cache_info().currsize:
    raise AssertionError("Unexpected import-time NLP initialization")
importing = False

try:
    resources = get_resources()
except ResourceError as exc:
    if sys.argv[1] != "corrupt" or "wordnet" not in str(exc):
        raise
else:
    if sys.argv[1] == "corrupt":
        raise AssertionError("Corrupt ZIP was accepted")
    from nltk.corpus import stopwords, wordnet
    from nltk.data import FileSystemPathPointer, ZipFilePathPointer
    if not isinstance(stopwords.root, FileSystemPathPointer):
        raise AssertionError(stopwords.root)
    if not isinstance(wordnet.root, ZipFilePathPointer):
        raise AssertionError(wordnet.root)
    for adapter in (normalize_training_review, normalize_serving_review):
        if adapter("The movies, children, mice.") != "movie child mouse":
            raise AssertionError(adapter.__name__)
"""
        result = subprocess.run(
            [sys.executable, "-B", "-s", "-c", check, "corrupt" if expect_corruption else "valid"],
            cwd=ROOT,
            env={**os.environ, "NLTK_DATA": data},
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
