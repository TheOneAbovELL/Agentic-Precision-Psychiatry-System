"""Drop-in data-set onboarding (docs/DATA_INTEGRATION_GUIDE.md): templates, montage detection and generation, the
readiness verdicts, the generated profile, and (slow) one-command training to a served bundle."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pandas as pd
import pytest

from qeeg_pipeline import onboarding as ob
from qeeg_pipeline.config import load_config
from qeeg_pipeline.cortical import fsaverage_dir
from qeeg_pipeline.data.synthetic import generate_subject, subject_seed, to_raw
from qeeg_pipeline.montage import load_montage
from qeeg_pipeline.paths import CONFIG_DIR, MONTAGE_DIR, REPO_ROOT

TDBRAIN_EEG = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC3", "FCz", "FC4", "T7", "C3", "Cz", "C4", "T8", "CP3",
               "CPz", "CP4", "P7", "P3", "Pz", "P4", "P8", "O1", "Oz", "O2"]
CLASSES = ["dc_sc_ac_plus", "ca_plus", "no_dysfunction"]


@pytest.fixture
def ds_name():
    """A unique data-set name; everything onboarding writes for it is removed afterwards."""
    name = f"pytest_{uuid.uuid4().hex[:6]}"
    active_before = ob.ACTIVE_FILE.read_text(encoding="utf-8") if ob.ACTIVE_FILE.exists() else None
    yield name
    cohort = f"ds_{name}"
    (CONFIG_DIR / "profiles" / f"{cohort}.yaml").unlink(missing_ok=True)
    for p in MONTAGE_DIR.glob(f"{cohort}_*.yaml"):
        p.unlink()
    for p in (REPO_ROOT / "configs" / "cortical").glob(f"{cohort}_*"):
        p.unlink()
    for d in (REPO_ROOT / "data" / "metadata" / cohort, REPO_ROOT / "data" / "processed" / cohort):
        shutil.rmtree(d, ignore_errors=True)
    for d in (REPO_ROOT / "experiments").glob(f"bundle-{cohort}*"):
        shutil.rmtree(d, ignore_errors=True)
    if active_before is None:
        ob.ACTIVE_FILE.unlink(missing_ok=True)
    else:
        ob.ACTIVE_FILE.write_text(active_before, encoding="utf-8")


def make_dataset(root: Path, name: str, montage: str = "std19_1020", per_class: int = 4, duration: float = 95.0) -> Path:
    pytest.importorskip("edfio")
    folder = ob.new_dataset(name, root)
    cfg = load_config(profile="synthetic_protocol32")
    m = load_montage(montage)
    arche = {a.name: a for a in cfg.synthetic.archetypes}
    rows = []
    for ci, cls in enumerate(CLASSES):
        for k in range(per_class):
            pid = f"P{ci}{k:02d}"
            data, _ = generate_subject(cfg.synthetic, m, arche[cls], subject_seed(11, ci, k), duration_s=duration)
            raw = to_raw(data, m, cfg.synthetic.fs_hz, cfg.synthetic.meas_date)          # keeps the SYNTHETIC mark
            raw.export(folder / "recordings" / f"{pid}.edf", fmt="edf", overwrite=True, verbose="ERROR")
            rows.append({"participant_id": pid, "recording_file": f"recordings/{pid}.edf", "biotype_label": cls,
                         "label_source": "clinical_consensus", "consent_obtained": "yes", "ham_a_total": 10 + ci * 5 + k,
                         "madrs_total": 12 + k, "sex": "female" if k % 2 else "male", "age_years": 30 + k})
    pd.DataFrame(rows).to_csv(folder / "participants.csv", index=False)
    return folder


def test_new_dataset_templates(tmp_path: Path) -> None:
    folder = ob.new_dataset("site_a", tmp_path)
    assert (folder / "recordings").is_dir() and (folder / "README.txt").exists()
    spec = ob.load_spec(folder)
    assert spec.name == "site_a" and spec.montage == "auto" and spec.mains_hz == 50 and spec.cohort == "ds_site_a"
    assert "ham_a_total" in pd.read_csv(folder / "participants.csv", encoding="utf-8-sig").columns
    with pytest.raises(ob.OnboardingError, match="not empty"):
        ob.new_dataset("site_a", tmp_path)
    (folder / "dataset.yaml").write_text("name: site_a\nmains_hz: 60\nbogus: 1\n", encoding="utf-8")
    with pytest.raises(ob.OnboardingError, match="bogus"):
        ob.load_spec(folder)


def test_generated_montage_for_a_tdbrain_like_cap() -> None:
    m, text = ob.generate_montage("ds_x_26ch", [f"EEG {c}-REF" for c in TDBRAIN_EEG])
    assert list(m.channels) == TDBRAIN_EEG and m.status == "ASSUMED"
    pairs = set(m.homologous_pairs)
    assert {("Fp1", "Fp2"), ("F3", "F4"), ("FC3", "FC4"), ("T7", "T8"), ("CP3", "CP4"), ("P7", "P8"), ("O1", "O2")} <= pairs
    assert set(m.regions["frontocentral"]) == {"FC3", "FCz", "FC4"} and "Oz" in m.regions["occipital"]
    assert m.aliases["T3"] == "T7" and m.aliases["T5"] == "P7"                 # old names still map
    from qeeg_pipeline.montage import dig_montage
    dig_montage(m)                                                              # every channel has a position
    assert "status: ASSUMED" in text
    with pytest.raises(ob.OnboardingError, match="Erbs"):
        ob.generate_montage("bad", TDBRAIN_EEG + ["Erbs"])                     # non-EEG must be listed, not guessed


def test_check_reports_ready_to_train_and_writes_the_profile(tmp_path: Path, ds_name: str) -> None:
    folder = make_dataset(tmp_path, ds_name, per_class=3)
    (folder / "recordings" / "notes.edf").write_bytes(b"not an edf")             # unreadable file is reported
    rd = ob.check(folder)
    assert rd.verdict == "READY_TO_TRAIN", (rd.blocking, rd.warnings)
    assert rd.montage["decision"] == "existing" and rd.montage["montage"] == "std19_1020"
    assert rd.n_recordings == 10 and rd.n_valid == 9 and any("notes.edf" in r["path"] for r in rd.rejected)
    assert rd.label_provenance == "consensus" and rd.class_counts == {c: 3 for c in CLASSES}
    assert rd.cortical and rd.cortical["n_labels"] == 68
    cfg = load_config(profile=rd.profile)
    assert cfg.data.montage == "std19_1020" and cfg.train.label_provenance == "consensus"
    assert cfg.preprocess.notch_hz == 50 and cfg.preprocess.bandpass_hz == [0.5, 50.0]          # protocol inherited
    assert cfg.features.node_definition == "cortical" and cfg.train.split.small_class_policy == "drop"
    report = json.loads((folder / "_onboarding" / "readiness.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "READY_TO_TRAIN" and (folder / "_onboarding" / "readiness.md").exists()
    clinical = pd.read_csv(REPO_ROOT / "data" / "metadata" / f"ds_{ds_name}" / "clinical.csv")
    assert clinical["ham_a_total"].notna().sum() == 9
    listed = {d["name"]: d for d in ob.list_datasets(tmp_path)}
    assert listed[ds_name]["verdict"] == "READY_TO_TRAIN"


def test_unlabelled_and_broken_datasets_get_the_right_verdict(tmp_path: Path, ds_name: str) -> None:
    folder = make_dataset(tmp_path, ds_name, per_class=3)
    sheet = pd.read_csv(folder / "participants.csv")
    sheet.drop(columns=["biotype_label", "label_source"]).to_csv(folder / "participants.csv", index=False)
    assert ob.check(folder).verdict == "READY_FOR_INFERENCE"
    sheet.assign(patient_name="x").to_csv(folder / "participants.csv", index=False)
    rd = ob.check(folder)
    assert rd.verdict == "BLOCKED" and any("identifying columns" in b for b in rd.blocking)
    sheet.assign(label_source=["circuit_score"] + ["clinical_consensus"] * (len(sheet) - 1)).to_csv(folder / "participants.csv",
                                                                                                    index=False)
    rd = ob.check(folder)
    assert rd.verdict == "BLOCKED" and any("same label_source" in b for b in rd.blocking)
    with pytest.raises(ob.OnboardingError, match="BLOCKED"):
        ob.train(folder)


@pytest.mark.slow
def test_generated_montage_gets_its_cortical_operator(tmp_path: Path, ds_name: str) -> None:
    if fsaverage_dir() is None:
        pytest.skip("fsaverage template not on disk")
    pytest.importorskip("nibabel")
    from qeeg_pipeline.montage import Montage
    m = Montage(name="tmp25", channels=tuple(c for c in TDBRAIN_EEG if c != "Oz"), position_template="colin27_1005")   # the full 26-channel cap is a stored montage since D-046
    folder = ob.new_dataset(ds_name, tmp_path)
    cfg = load_config(profile="synthetic_protocol32")
    data, _ = generate_subject(cfg.synthetic, m, cfg.synthetic.archetypes[0], 1, duration_s=95.0)
    to_raw(data, m, 250.0, cfg.synthetic.meas_date).export(folder / "recordings" / "a.edf", fmt="edf", verbose="ERROR")
    rd = ob.check(folder)
    assert rd.montage["decision"] == "generated" and rd.cortical and rd.cortical["n_labels"] == 68
    assert rd.verdict == "READY_FOR_INFERENCE" and rd.n_valid == 1


@pytest.mark.slow
def test_one_command_training_serves_the_new_bundle(tmp_path: Path, ds_name: str) -> None:
    folder = make_dataset(tmp_path, ds_name, per_class=4)
    bundle = ob.train(folder, quick=True)
    b = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    assert b["cohort"] == f"ds_{ds_name}" and b["node_definition"] == "cortical" and b["scope"] == "core"
    assert b["label_provenance"] == "consensus" and not any("+" in r["model"] and r["kind"] == "pair" for r in b["comparison"])
    assert b["clinical_scales"]["available"] and "ham_a_total" in b["clinical_scales"]["scales"]
    assert ob.active_bundle() == bundle and (folder / "_onboarding" / "last_training.json").exists()
    import importlib.util
    spec = importlib.util.spec_from_file_location("start_for_test", REPO_ROOT / "start.py")
    start = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(start)
    assert start.run_dirs()[0] == bundle and start.run_profile(bundle) == f"ds_{ds_name}"


def test_a_bare_name_never_resolves_to_a_same_named_folder_in_the_working_directory(tmp_path, monkeypatch) -> None:
    (tmp_path / "Source").mkdir()
    monkeypatch.chdir(tmp_path)
    assert ob.dataset_dir("source") == (ob.DATASETS_DIR / "source").resolve()      # case-insensitive match on Windows
    assert ob.dataset_dir(str(tmp_path / "Source")) == (tmp_path / "Source").resolve()
