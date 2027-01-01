"""Run one isolated, pinned WP-08B experiment on the retained Windows environment.

The original WP-08A, WP-08B and WP-08B.1 evidence stays read-only. No stage
retries a fit or an evaluation. Only validated files get a candidate directory.
"""

import csv
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata as im
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import audit_connected_cv as audit
from effective_training import fit_training, require, score_pair
import model_contract as bundle
import model_manifest as schema
import pipeline_contract as c
from review_text.adapters import normalize_training_review
from review_text.resources import get_resources
from sparse_features import vocabulary_digest
from training_workflow import fingerprint, source_identity

RUN = audit.DATA / "wp08b-run" / "run_3947e756"
AUDIT_PIN = "cac79ab334a9b1bf2354e8e9cc1cbc234c73f71dc5a7d54f73634de121fd06c7"
PREFLIGHT_PIN = "3fd242ea66714cd82b27058c2cd4e95952031f9acc8f88692ff22d989681481f"
START = time.perf_counter()


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write(name, value):
    path = RUN / name
    data = value if isinstance(value, bytes) else schema.canonical(value)
    with path.open("xb") as stream:
        stream.write(data)
    digest = schema.digest(data)
    require(c.sha256(path) == digest, "Written artifact does not match memory")
    return digest


def pinned(path, expected):
    require(path.resolve() == path.absolute() and c.sha256(path) == expected, "Frozen input changed")
    return c.read_json(path)


def machine():
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32)]+[(field,ctypes.c_ulonglong) for field in ('totalPhys','availPhys','totalPageFile','availPageFile','totalVirtual','availVirtual','extended')]
    st=Memory()
    st.length=ctypes.sizeof(st)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)), "Cannot read memory")
    return {'ram_total':st.totalPhys,'ram_free':st.availPhys,'commit_available':st.availPageFile,'free_disk':shutil.disk_usage('.').free,'cpus':os.cpu_count()}

def peak():
    class Stats(ctypes.Structure):
        _fields_=[('cb',ctypes.c_uint32),('PageFaultCount',ctypes.c_uint32)]+[(s,ctypes.c_size_t) for s in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    proc=ctypes.windll.kernel32.GetCurrentProcess
    proc.restype=ctypes.c_void_p
    p=Stats()
    p.cb=ctypes.sizeof(p)
    require(ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(proc()),ctypes.byref(p),p.cb),
            "Cannot read process memory")
    return dict(peak_working_set_bytes=p.PeakWorkingSetSize,current_working_set_bytes=p.WorkingSetSize,peak_commit_bytes=p.PeakPagefileUsage,seconds=round(time.perf_counter()-START,3))


def verify_inputs():
    root = Path(__file__).resolve().parent
    require(root == Path.cwd() and RUN.resolve() == RUN.absolute()
            and {p.name for p in RUN.iterdir()} == {"preflight.json"}, "Run already used or unsafe path")
    ignored = subprocess.run(["git", "--no-optional-locks", "check-ignore", "-q", "--", RUN.as_posix()])
    require(ignored.returncode == 0, "Run directory must be ignored")
    pre = pinned(RUN / "preflight.json", PREFLIGHT_PIN)
    outer = pinned(audit.FROZEN / "audit.json", audit.AUDIT_SHA)
    revised = pinned(audit.OUTPUT / "audit.json", AUDIT_PIN)
    meta = pinned(audit.PREVIOUS / "normalized_overlap_audit.json", audit.OVERLAP_SHA)["metadata"]
    require(source_identity() == pre["source"] and pre["normalized_overlap_outer"] == 0
            and pre["validated_once"] == 40000 and pre["components"]["conflicting_components"] == 0
            and revised["decision"] == "grouping_checks_passed"
            and revised["grouping"] == revised["shuffled_replay"] == pre["grouping"]
            and revised["folds"] == pre["folds"] and revised["preprocessing"] == meta,
            "Preflight evidence or source identity mismatch")
    for name, digest in {**outer["implementation_sha256"], **revised["implementation_sha256"]}.items():
        require(c.sha256(Path(name)) == digest, "Frozen implementation changed")
    for name, digest in revised["artifact_sha256"].items():
        require(c.sha256(audit.OUTPUT / name) == digest, "Effective audit artifact changed")
    for name, info in outer["proposed_artifacts"].items():
        require(c.sha256(audit.FROZEN / name) == info["sha256"], "Frozen partition changed")
    dataset = audit.FROZEN / "imdb_dataset.csv"
    require(dataset.stat().st_size == 66262310
            and c.sha256(dataset) == outer["verified_copy"]["sha256"] == meta["source_sha256"]
            and hashlib.md5(dataset.read_bytes(), usedforsecurity=False).hexdigest()
            == "325be553cb5850b6e67a01e716c3b3e8", "Raw dataset mismatch")
    require(dict(schema.runtime_versions(), pandas=pd.__version__) == revised["runtime"]
            and Path(sys.prefix).resolve() == root / "venv", "Different runtime")
    for name, version in pinned(audit.PREVIOUS / "input_validation.json",
                                "e1492bc0c6d74fd948ae71cb84975b9bc6de20d7293589658c67c21dfbcabf4c")[
                                    "lock_versions_checked"].items():
        require(im.version(name) == version, "Dependency changed")
    params = c.settings("model_building", n_estimators=int, learning_rate=float,
                        cv_folds=int, random_state=int)
    features = c.settings("feature_engineering", max_features=int, ngram_range=list)
    c.validate_tfidf(features)
    require(params == pre["params"] and features == pre["feature_engineering"]
            and c.settings("model_evaluation", positive_label=int) == {"positive_label": 1},
            "Reference configuration mismatch")
    with (audit.OUTPUT / "assignments.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("row_id", "sentiment", "validation_fold"):
            row[key] = int(row[key])
    evidence = {
        "rows": rows, "source_to_component": c.read_json(audit.OUTPUT / "source_to_component.json"),
        "effective_folds": c.read_json(audit.OUTPUT / "effective_folds.json"),
        "grouping": revised["grouping"],
        "historical_assignment_sha256": outer["fold_assignments"]["group_assignment_sha256"],
    }
    return pre, outer, meta, evidence, params, features


def partition(side, ids, metadata):
    train = side == "train"
    path = audit.FROZEN / f"proposed_{side}.csv"
    info = metadata["partitions"]["train" if train else "test"]
    target = c.CLEAN_TRAIN if train else c.CLEAN_TEST
    require(c.sha256(path) == info["raw_sha256"], "Changed partition")
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, skip_blank_lines=False)
    frame["sentiment"] = frame.sentiment.map(c.CLASS_MAP)
    frame["row_id"] = [int(row["row_id"]) for row in ids]
    frame["group_id"] = [row["group_id"] for row in ids]
    require(len(frame) == info["rows"] and c.order_digest(frame) == info["order_sha256"]
            and c.groups_digest(frame) == info["groups_sha256"], "Changed order or groups")
    frame["review"] = frame.review.map(normalize_training_review)
    require(schema.digest(frame.to_csv(index=False, lineterminator="\r\n").encode()) ==
            metadata["sha256"][target.name], "Normalized inputs changed")
    return frame


def evaluate_once(final, receipt, meta, outer):
    index = audit.FROZEN / "assignments.csv"
    require(c.sha256(index) == outer["proposed_artifacts"][index.name]["sha256"], "Outer index changed")
    with index.open(encoding="ascii", newline="") as stream:
        ids = [r for r in csv.DictReader(stream) if r["partition"] == "holdout"]
    holdout = partition("holdout", ids, meta)
    require(len(holdout) == 10000, "Unexpected holdout size")
    write("evaluation/started.json", {"started_utc": utc(), "test_order_sha256": c.order_digest(holdout)})
    scores, pred = score_pair(final, holdout)
    cm = confusion_matrix(holdout.sentiment, pred, labels=[0, 1]).tolist()
    classes = classification_report(holdout.sentiment, pred, labels=[0, 1],
                                    target_names=["negative", "positive"], output_dict=True, zero_division=0)
    require(sum(map(sum, cm)) == 10000 and classes["accuracy"] == scores["accuracy"],
            "Inconsistent evaluation")
    details = {"metrics": scores, "classes": classes, "positive_label": 1, "probability_column": 1,
               "partition": receipt["partitions"]["test"], "rows": len(holdout)}
    evidence = {
        "metrics.json": write("evaluation/metrics.json", details),
        "confusion_matrix.json": write("evaluation/confusion_matrix.json", {"labels": [0, 1], "counts": cm}),
    }
    report = {"metrics": scores, "positive_label": 1, "test_order_sha256": c.order_digest(holdout),
              "sha256": receipt["bundle_training"]["sha256"]}
    evidence["evaluation.json"] = write("evaluation/evaluation.json", report)
    print("Holdout evaluation completed", scores, cm, flush=True)
    return report, evidence


def verify_and_publish(final, train, fit, report):
    stage = RUN / "_unverified"
    target = RUN / "candidate_bundle"
    require(stage.resolve().parent == target.resolve().parent == RUN.resolve()
            and not os.path.lexists(stage) and not os.path.lexists(target), "Unsafe candidate paths")
    created = bundle.create_model_bundle(stage, classifier=final["classifier"],
                                         vectorizer=final["tfidf"], training=fit,
                                         evaluation=report, created_utc=utc())
    # Pin originates from the local trusted creator, outside the candidate's files.
    pin = created.manifest_sha256
    write("local_verification_pin.json", {"manifest_sha256": pin, "scope": "local candidate only"})
    loaded = bundle.load_verified_model_bundle(stage, trusted_manifest_sha256=pin)
    manifest = loaded.metadata.manifest
    require(loaded.metadata.status == created.status == "candidate"
            and manifest["release_id"] == schema.release_id(manifest)
            and manifest["sha256"]["evaluation.json"] == fingerprint(report)
            and vocabulary_digest(loaded.vectorizer) == fit["features"]["vocabulary_sha256"]
            and np.array_equal(loaded.vectorizer.idf_, final["tfidf"].idf_), "Verified identity mismatch")
    # Exercise the entire training partition for reload equality. Never rescore the holdout.
    for start in range(0, len(train), 2000):
        reviews = train.review.iloc[start:start + 2000]
        before = final["tfidf"].transform(reviews)
        after = loaded.vectorizer.transform(reviews)
        require(np.array_equal(final["classifier"].predict(before), loaded.classifier.predict(after))
                and np.array_equal(final["classifier"].predict_proba(before),
                                   loaded.classifier.predict_proba(after)), "Prediction round trip failed")
    stage.rename(target)
    bundle.get_model_release_metadata(target, trusted_manifest_sha256=pin)
    return {"status": "candidate", "release_id": manifest["release_id"], "manifest_sha256": pin,
            "local_verification_only": True, "identical_predictions_and_probabilities": len(train)}


def main():
    pre, outer, meta, evidence, params, features = verify_inputs()
    get_resources()
    for name in ("cv", "model", "evaluation"):
        (RUN / name).mkdir(exist_ok=False)
    print("Verified inputs. Normalizing frozen training rows", machine(), flush=True)
    train = partition("train", evidence["rows"], meta)
    timings = []

    def notify(event, data):
        if event == "validated":
            write("training_integration.json", data)
            require(data["grouping"] == pre["grouping"], "Unexpected grouping")
        elif event == "starting":
            gc.collect()
            host = machine()
            reserve = pre["resources"]
            require(host["free_disk"] >= reserve["scratch_disk_budget_bytes"]
                    and host["commit_available"] > reserve["incremental_vectorizer_budget_bytes"]
                    + reserve["incremental_classifier_budget_bytes"]
                    and host["ram_free"] >= reserve["incremental_classifier_budget_bytes"],
                    "Insufficient resources for serial training")
            timings.append({"fold": data["fold"], "start": utc(), "host": host, "process": peak()})
            print("Starting", data["fold"], host, peak(), flush=True)
        elif event == "completed":
            write(f"cv/fold_{data['fold']}.json", data)
            print("Completed", data["fold"], data["duration_seconds"], data["metrics"], peak(), flush=True)
        elif event == "cv":
            write("cv/cv_results.json", data)

    final, pair, fit = fit_training(train, meta, params, features, evidence=evidence, notify=notify)
    require(fit["bundle_training"]["source"] == pre["source"]
            and fit["final_fit"]["shape"] == [40000, 10000]
            and fit["effective_grouping"] == pre["grouping"]
            and len(fit["cv"]["folds"]) == 5, "Fit provenance mismatch")
    for name, blob in pair.items():
        require(write("model/" + name, blob) == fit["bundle_training"]["sha256"][name],
                "Stored training checksum mismatch")
    fit["experiment"] = {
        "wp08b1_audit_sha256": AUDIT_PIN, "preflight_sha256": PREFLIGHT_PIN,
        "membership_sha256": c.sha256(RUN / "training_integration.json"),
        "implementation_sha256": c.hashes(Path("training_workflow.py"), Path("effective_training.py"),
                                           Path("connected_cv.py"), Path(__file__), Path("params.yaml")),
        "stage_starts": timings, "through_fit": peak(), "fit_completed_utc": utc(),
    }
    fit_digest = write("model/fit.json", fit)
    print("Final fit recorded", fit_digest, peak(), flush=True)
    report, evaluation = evaluate_once(final, fit, meta, outer)
    # Bind the subsequent evaluation without rewriting the immutable fit-time receipt.
    combined = {"fit": fit, "fit_sha256": fit_digest, "evaluation_sha256": evaluation,
                "evaluation_report_sha256": fingerprint(report), "evaluation": report}
    receipt_digest = write("training_receipt.json", combined)
    release = verify_and_publish(final, train, fit["bundle_training"], report)
    result = {"status": "verified_candidate", "release": release, "fit_sha256": fit_digest,
              "receipt_sha256": receipt_digest, "evaluation": evaluation, "holdout": report["metrics"],
              "cv": fit["cv"]["aggregate"], "resources": peak(), "completed_utc": utc()}
    write("run_report.json", result)
    print("Verified candidate", result, flush=True)


if __name__ == "__main__":
    c.cli(main)
