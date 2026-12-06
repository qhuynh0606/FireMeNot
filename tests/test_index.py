import pytest

from src.preprocessing.index import (
    build_index,
    camera_from_event,
    load_index,
    save_index,
    time_period,
)


def test_build_index(fake_figlib):
    records, skipped = build_index(fake_figlib)
    assert len(records) == 80
    assert skipped == []
    assert len({r.event_id for r in records}) == 10
    assert sum(r.label for r in records) == 40
    r = next(r for r in records if r.offset_s == -60)
    assert r.label == 0 and r.camera in {"hp-n-mobo-c", "lp-s-iqeye", "sm-e-mobo-c"}
    assert "/" in r.path and not r.path.startswith("/")


def test_unexpected_names_are_reported(fake_figlib):
    (fake_figlib / "notes.jpg").write_bytes(b"x")
    (fake_figlib / "readme.txt").write_text("ignored")
    records, skipped = build_index(fake_figlib)
    assert skipped == ["notes.jpg"]
    assert len(records) == 80


def test_missing_folder():
    with pytest.raises(FileNotFoundError):
        build_index("definitely/not/here")


def test_index_round_trip(fake_figlib, tmp_path):
    records, _ = build_index(fake_figlib)
    path = save_index(records, tmp_path / "idx.csv")
    assert load_index(path) == records


def test_camera_and_period():
    assert camera_from_event("20160604_FIRE_rm-n-mobo-c") == "rm-n-mobo-c"
    assert camera_from_event("20170708_Whittier_syp-n-mobo-m") == "syp-n-mobo-m"
    assert camera_from_event("20230817.120602-CoyoteFire-pi-s-mobo-c") == "pi-s-mobo-c"
    assert camera_from_event("20220905-FairviewFire-smer-tcs3-mobo-c") == "smer-tcs3-mobo-c"
    assert camera_from_event("20190814_FIRE-pi-s-mobo-c") == "pi-s-mobo-c"
    assert camera_from_event("20170625_BBM_bm-n-mobo") == "bm-n-mobo"
    assert camera_from_event("20160619_FIRE_lp-e-iqeye") == "lp-e-iqeye"
    assert camera_from_event("nounderscore") == "nounderscore"
    assert [time_period(h) for h in (6, 12, 17, 23)] == ["morning", "midday", "evening", "night"]
