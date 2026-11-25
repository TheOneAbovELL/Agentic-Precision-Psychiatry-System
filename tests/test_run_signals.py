"""Signal excerpt of a run (api/signals.py) and the real preprocessing step callbacks."""
from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from qeeg_pipeline.api.signals import excerpt_path, load_excerpt, prune_excerpts, register_run_signals  # noqa: E402

RUN = "abc123abc123"


def _write(work, run_id=RUN, seconds=20, fs=100.0):
    f = excerpt_path(work, run_id)
    f.parent.mkdir(parents=True, exist_ok=True)
    x = np.tile(np.arange(int(seconds * fs)) % 100, (3, 1)).astype(np.int16)
    np.savez_compressed(f, raw=x, processed=x, scale=np.float64(0.5), channels=np.array(["Fp1", "Fz", "Pz"]),
                        raw_fs=np.float64(fs), processed_fs=np.float64(fs), epoch_length_s=np.float64(2.0),
                        epoch_starts=np.array([0.0, 4.0, 6.0]))


@pytest.fixture()
def client(tmp_path):
    state = types.SimpleNamespace(work_dir=tmp_path)

    def load_run(_state, run_id):
        if run_id != RUN:
            raise HTTPException(404, "run not found")
        return {"run_id": run_id}

    app = FastAPI()
    register_run_signals(app, state, load_run)
    _write(tmp_path)
    return TestClient(app)


def test_window_channels_and_units(client) -> None:
    j = client.get(f"/api/runs/{RUN}/signal", params={"kind": "raw", "channels": "Fz", "t0": 2, "dur": 5}).json()
    assert j["channels"] == ["Fz"] and j["all_channels"] == ["Fp1", "Fz", "Pz"] and j["unit"] == "uV"
    assert j["dur_s"] == pytest.approx(5.0) and j["total_s"] == 20.0
    assert abs(np.median(j["data"][0])) < 1e-9 and j["data"][0][1] - j["data"][0][0] == pytest.approx(0.5)   # raw window centred
    p = client.get(f"/api/runs/{RUN}/signal", params={"kind": "processed", "channels": "Fp1", "dur": 4}).json()
    assert "not time-aligned" in p["note"] and p["epoch_starts_s"][0] == 0.0


def test_bad_requests_and_missing_excerpt(client, tmp_path) -> None:
    assert client.get(f"/api/runs/{RUN}/signal", params={"channels": "Cz"}).status_code == 400
    assert client.get(f"/api/runs/{RUN}/signal", params={"kind": "x"}).status_code == 400
    assert client.get("/api/runs/ffffffffffff/signal").status_code == 404
    excerpt_path(tmp_path, RUN).unlink()
    assert client.get(f"/api/runs/{RUN}/signal").status_code == 404
    assert load_excerpt(tmp_path, "../etc") is None


def test_excerpts_are_removed_with_their_run(tmp_path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _write(tmp_path, "aaaa")
    _write(tmp_path, "bbbb")
    (runs / "aaaa.json").write_text("{}", encoding="utf-8")
    assert prune_excerpts(tmp_path, runs) == 1
    assert excerpt_path(tmp_path, "aaaa").is_file() and not excerpt_path(tmp_path, "bbbb").is_file()


def test_a_cancel_raised_between_preprocessing_steps_is_not_swallowed(tmp_path) -> None:
    """The step callback's exception (a cancelled run) must leave preprocess_recording, not become a rejected recording."""
    from qeeg_pipeline.preprocessing.pipeline import PREPROCESS_STEPS, preprocess_recording

    class Stop(RuntimeError):
        pass

    seen: list[str] = []

    def on_step(name: str) -> None:
        seen.append(name)
        raise Stop(name)

    cfg = types.SimpleNamespace(preprocess=types.SimpleNamespace(random_seed=1), hash="h",
                                preprocess_hash_for=lambda m: "p")
    montage = types.SimpleNamespace(name="m", channel_hash="c")
    with pytest.raises(Stop):
        preprocess_recording(tmp_path / "x.edf", cfg, montage, out_dir=tmp_path, subject_id="s1", on_step=on_step)
    assert seen == [PREPROCESS_STEPS[0]]
