from ccit_uarm import positions
from ccit_uarm.positions import Position


def test_positions_round_trip_in_order(tmp_path):
    f = tmp_path / "positions.yaml"
    assert positions.load(f) == {}
    saved = {"rack slot 1": Position(12.345, 80.0, 30.0, -15.0), "CCIT chamber": Position(-40.0, 95.5, 20.25)}
    positions.save(saved, f)
    back = positions.load(f)
    assert list(back) == ["rack slot 1", "CCIT chamber"]  # file order kept
    assert back["rack slot 1"] == Position(12.35, 80.0, 30.0, -15.0)  # stored to 0.01 deg
    assert back["CCIT chamber"].joints == (-40.0, 95.5, 20.25) and back["CCIT chamber"].wrist == 0.0
    assert f.read_text().startswith("# Named uArm positions")
    assert not (tmp_path / "positions.yaml.tmp").exists()


def test_paths_round_trip_in_order(tmp_path):
    from ccit_uarm.positions import Step

    f = tmp_path / "paths.yaml"
    assert positions.load_paths(f) == {}
    saved = {"morning swap": [Step("rack slot 1", 6), Step("CCIT chamber", 5.25)], "empty": []}
    positions.save_paths(saved, f)
    back = positions.load_paths(f)
    assert list(back) == ["morning swap", "empty"]
    assert back["morning swap"] == [Step("rack slot 1", 6.0), Step("CCIT chamber", 5.25)]
    assert back["empty"] == []
