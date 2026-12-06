"""Tests for the prototype: preprocessing, features, models, prediction app, and the experiment runner."""

import numpy as np
import pytest

from scripts import make_demo_data, run_experiments
from scripts import predict as predict_cli
from src.app.predict import predict_image, predict_sequence
from src.evaluation.data_checks import check_image_array
from src.models import MODELS_BY_NAME, PROPOSAL_MODELS, load_model
from src.models.features import extract_features, n_features, reference_indices, with_reference
from src.preprocessing.pipeline import augment, load_image, make_splits

# ---------- preprocessing ----------

def test_load_image_cache(fake_figlib, tmp_path):
    img_path = next(fake_figlib.rglob("*.jpg"))
    cache = tmp_path / "cache"
    first = load_image(img_path, cache_dir=cache)
    assert len(list(cache.rglob("*.npy"))) == 1
    second = load_image(img_path, cache_dir=cache)
    np.testing.assert_allclose(first, second, atol=1 / 255)
    assert check_image_array(second, (224, 224, 3)) == []


def test_augment_is_seeded_and_changes_image():
    img = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)
    a = augment(img, np.random.default_rng(1))
    b = augment(img, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    outs = [augment(img, np.random.default_rng(s)) for s in range(10)]
    assert any(not np.allclose(o, img) for o in outs)


def test_make_splits_small_and_balanced():
    s = make_splits([f"f{i}" for i in range(50)])
    assert sum(len(v) for v in s.values()) == 50
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (34, 8, 8)
    assert make_splits(["a", "b", "c"]) == make_splits(["c", "b", "a"])
    assert all(len(v) == 1 for v in make_splits(["a", "b", "c"]).values())


# ---------- features ----------

@pytest.mark.parametrize("size", [32, 224])
def test_feature_shape(size):
    X = np.random.default_rng(0).random((5, size, size, 3)).astype(np.float32)
    F = extract_features(X)
    assert F.shape == (5, n_features())
    assert np.isfinite(F).all()


def test_reference_indices():
    e = ["a"] * 5 + ["b"] * 3
    o = [-1200, -600, 0, 600, 1200, 0, 60, 700]
    np.testing.assert_array_equal(reference_indices(e, o), [0, 0, 1, 2, 3, 5, 5, 6])
    F = np.arange(16, dtype=np.float32).reshape(8, 2)
    W = with_reference(F, reference_indices(e, o))
    assert W.shape == (8, 4)
    assert (W[0, 2:] == 0).all()


# ---------- models ----------

@pytest.fixture
def separable_features():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(120, n_features())).astype(np.float32)
    y = np.array([0, 1] * 60)
    F[y == 1, :20] += 1.5
    return F, y


@pytest.mark.parametrize("cls", PROPOSAL_MODELS[1:], ids=lambda c: c.name)
def test_models_learn_and_round_trip(cls, separable_features, tmp_path):
    F, y = separable_features
    model = cls().fit_features(F[:80], y[:80])
    p = model.predict_proba_features(F[80:])
    assert p.shape == (40,) and ((p >= 0) & (p <= 1)).all()
    assert np.mean((p >= 0.5) == y[80:]) > 0.75
    model.threshold_ = 0.4
    path = model.save(tmp_path / f"{cls.name}.joblib")
    again = load_model(path)
    np.testing.assert_allclose(again.predict_proba_features(F[80:]), p)
    assert again.threshold_ == 0.4


def test_single_class_training_does_not_crash(separable_features):
    F, _ = separable_features
    model = MODELS_BY_NAME["svm"]().fit_features(F[:10], np.zeros(10))
    assert (model.predict_proba_features(F[:3]) == 0).all()


def test_load_model_rejects_other_objects(tmp_path):
    import joblib

    joblib.dump({"not": "a model"}, tmp_path / "x.joblib")
    with pytest.raises(TypeError):
        load_model(tmp_path / "x.joblib")


# ---------- app ----------

def test_predict_sequence_and_alert(fake_figlib):
    from src.models.base import MajorityBaseline

    fire = sorted(p for p in fake_figlib.iterdir())[0]
    always = MajorityBaseline().fit(np.zeros((2, 1)), np.array([1, 1]))
    res = predict_sequence(fire, always, threshold=0.5, consecutive=2)
    assert len(res.frames) == 8
    assert [f["offset_s"] for f in res.frames] == sorted(f["offset_s"] for f in res.frames)
    assert res.alert_offset_s == -240 and not res.detected
    assert "FALSE ALARM" in res.summary()

    never = MajorityBaseline().fit(np.zeros((2, 1)), np.array([0, 0]))
    assert "no alert" in predict_sequence(fire, never).summary()


def test_reference_model_needs_a_sequence(fake_figlib, separable_features):
    F, y = separable_features
    model = MODELS_BY_NAME["logistic-regression"]()
    model.fit_features(np.hstack([F, F]), y)
    model.reference_gap_s_ = 600
    img = next(fake_figlib.rglob("*.jpg"))
    with pytest.raises(ValueError, match="sequence"):
        predict_image(img, model)
    fire = img.parent
    assert len(predict_sequence(fire, model).frames) == 8


# ---------- end to end ----------

def test_run_experiments_end_to_end(fake_figlib, tmp_path):
    out, mdir = tmp_path / "results", tmp_path / "models"
    hard = tmp_path / "hard"
    hard.mkdir()
    for p in list(fake_figlib.rglob("*_-0024*.jpg"))[:3]:
        (hard / p.name).write_bytes(p.read_bytes())

    args = ["--data", str(fake_figlib), "--index", "", "--cache", str(tmp_path / "cache"),
            "--out", str(out), "--models-dir", str(mdir), "--hard-negatives", str(hard),
            "--warmup-frames", "2"]
    assert run_experiments.main(args) == 0

    report = (out / "experiments_report.md").read_text(encoding="utf-8")
    for section in ("## 1. Model comparison", "Augmentation on vs off", "10 minutes earlier",
                    "TC-01", "TC-02", "TC-03", "TC-04", "Time to detection"):
        assert section in report, section
    for cls in PROPOSAL_MODELS:
        assert (mdir / f"{cls.name}.joblib").exists()
        assert (out / f"{cls.name}_val" / "predictions.csv").exists()
    assert (mdir / "random-forest-ref10.joblib").exists()
    assert (out / "comparison_val" / "model_comparison.png").exists()

    # the one-time final run on the test split uses the saved models
    assert run_experiments.main(args + ["--final"]) == 0
    final = (out / "final_test_report.md").read_text(encoding="utf-8")
    assert "test split" in final


def test_predict_cli(fake_figlib, tmp_path, capsys):
    out, mdir = tmp_path / "results", tmp_path / "models"
    run_experiments.main(["--data", str(fake_figlib), "--index", "", "--cache", "", "--out", str(out),
                          "--models-dir", str(mdir), "--only", "logistic-regression",
                          "--skip-augment-experiment", "--warmup-frames", "2"])
    img = next(fake_figlib.rglob("*.jpg"))
    capsys.readouterr()
    lr = str(mdir / "logistic-regression.joblib")
    assert predict_cli.main(["--model", lr, str(img), "--cache", ""]) == 0
    assert "confidence" in capsys.readouterr().out
    assert predict_cli.main(["--model", str(mdir / "logistic-regression-ref10.joblib"),
                             "--sequence", str(img.parent), "--plot", str(tmp_path / "t.png"),
                             "--cache", ""]) == 0
    assert (tmp_path / "t.png").exists()
    assert predict_cli.main(["--model", str(mdir / "logistic-regression-ref10.joblib"), str(img)]) == 2


def test_make_demo_data(tmp_path):
    from src.preprocessing.index import build_index

    assert make_demo_data.main(["--out", str(tmp_path / "demo"), "--fires", "2", "--step-min", "20"]) == 0
    records, skipped = build_index(tmp_path / "demo")
    assert len(records) == 2 * 5 and not skipped
    assert {r.label for r in records} == {0, 1}


# ---------- high-resolution tile features ----------

def test_tile_features_see_new_smoke(fake_figlib):
    from src.models.tiles import FEATURE_NAMES, sequence_features
    from src.preprocessing.index import build_index

    records, _ = build_index(fake_figlib)
    fire = sorted({r.event_id for r in records})[0]
    rs = [r for r in records if r.event_id == fire]
    F = sequence_features([(fake_figlib / r.path, r.offset_s) for r in rs])
    assert F.shape == (len(rs), len(FEATURE_NAMES)) and np.isfinite(F).all()
    k = FEATURE_NAMES.index("d5m_tile_max")
    smoke = np.array([r.label for r in rs]) == 1
    assert F[smoke, k].max() > F[~smoke, k].max()      # the fake plume shows up as new change


def test_tile_models_run_and_predict(fake_figlib, tmp_path):
    out, mdir = tmp_path / "r", tmp_path / "m"
    assert run_experiments.main(["--data", str(fake_figlib), "--index", "", "--cache", str(tmp_path / "c"),
                                 "--out", str(out), "--models-dir", str(mdir), "--feature-sets", "tiles",
                                 "--only", "majority-baseline", "random-forest", "--workers", "2",
                                 "--warmup-frames", "2"]) == 0
    assert (mdir / "random-forest-tiles.joblib").exists()
    assert (mdir / "majority-baseline.joblib").exists()
    model = load_model(mdir / "random-forest-tiles.joblib")
    fire = sorted(p for p in fake_figlib.iterdir())[0]
    assert len(predict_sequence(fire, model).frames) == 8
    with pytest.raises(ValueError, match="sequence"):
        predict_image(next(fire.glob("*.jpg")), model)
    # cached: a second run doesn't recompute
    assert list((tmp_path / "c" / "tiles").glob("*.npy"))


def test_history_normalize_uses_only_the_past():
    from src.models.tiles import MODEL_FEATURE_NAMES, history_normalize

    rng = np.random.default_rng(0)
    raw = rng.random((40, len(MODEL_FEATURE_NAMES) // 2)).astype(np.float32)
    offsets = np.arange(40) * 60
    Z = history_normalize(raw, offsets)
    assert Z.shape == (40, len(MODEL_FEATURE_NAMES))
    assert (Z[:10] == 0).all()                                 # not enough history yet
    changed = raw.copy()
    changed[30:] += 5                                          # something happens at frame 30
    Z2 = history_normalize(changed, offsets)
    np.testing.assert_array_equal(Z[:30], Z2[:30])             # earlier frames unaffected
    assert Z2[30, 0] > 5                                       # the jump stands out
    shuffled = rng.permutation(40)
    np.testing.assert_allclose(history_normalize(raw[shuffled], offsets[shuffled]), Z[shuffled])


# ---------- pretrained CNN (skipped when PyTorch isn't installed, e.g. in CI) ----------

@pytest.fixture
def untrained_cnn(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.setenv("FIREMENOT_RANDOM_WEIGHTS", "1")   # no weight download in tests


def test_cnn_tile_features(fake_figlib, tmp_path, untrained_cnn):
    from src.models import cnn_tiles

    fire = sorted(p for p in fake_figlib.iterdir())[0]
    files = sorted((p.name, int(p.stem.split("_")[1])) for p in fire.glob("*.jpg"))
    F = cnn_tiles.cached_sequence_features(fire, files, tmp_path / "c")
    assert F.shape == (8, len(cnn_tiles.feature_names())) and np.isfinite(F).all()
    assert list((tmp_path / "c" / "cnn").glob("*.npy"))
    shuffled = files[::-1]
    G = cnn_tiles.cached_sequence_features(fire, shuffled, tmp_path / "c")
    np.testing.assert_allclose(G, F[::-1], rtol=1e-5, atol=1e-5)


def test_cnn_models_end_to_end(fake_figlib, tmp_path, untrained_cnn):
    out, mdir = tmp_path / "r", tmp_path / "m"
    assert run_experiments.main(["--data", str(fake_figlib), "--index", "", "--cache", str(tmp_path / "c"),
                                 "--out", str(out), "--models-dir", str(mdir), "--feature-sets", "cnn",
                                 "--only", "majority-baseline", "logistic-regression",
                                 "--warmup-frames", "2", "--backbone", "mobilenet_v3_small"]) == 0
    model = load_model(mdir / "logistic-regression-cnn.joblib")
    assert model.cnn_backbone_ == "mobilenet_v3_small"
    fire = sorted(p for p in fake_figlib.iterdir())[0]
    assert len(predict_sequence(fire, model).frames) == 8
    assert "cnn" in (out / "experiments_report.md").read_text(encoding="utf-8")


def test_single_image_cnn_model(untrained_cnn):
    from src.models.cnn import CNNModel

    X = np.random.default_rng(0).random((6, 64, 64, 3)).astype(np.float32)
    m = CNNModel().fit(X, np.array([0, 1] * 3))
    assert m.predict_proba(X).shape == (6,)
