import pytest
from src import preprocessing as data


@pytest.mark.parametrize("content", ["1\t2\n", "1\n2\n", "1\t2\n\n3\t4\n"])
def test_bad_shape(tmp_path, monkeypatch, content):
    monkeypatch.setattr(data, "CYCLES", 2)
    path = tmp_path / "bad.txt"
    path.write_text(content)
    with pytest.raises(ValueError):
        data._read(path, 2)


def test_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CYCLES", 2)
    monkeypatch.setattr(data, "RATES", {"A": 1})
    (tmp_path / "profile.txt").write_text("3\t100\t0\t130\t0\n" * 2)
    (tmp_path / "A.txt").write_text(("\t".join(["1"] * 60) + "\n") * 2)
    _, frame = next(data.iter_sensors(tmp_path))
    assert frame.index.equals(data.load_profile(tmp_path).index)
    assert frame.index.tolist() == [1, 2]
