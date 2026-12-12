import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from photosearch.cli import main
from photosearch.embedders import ColorEmbedder
from photosearch.index import PhotoIndex
from photosearch.server import create_app


def solid(path, rgb, size=(64, 48), noise=0):
    arr = np.full((size[1], size[0], 3), rgb, dtype=np.int16)
    if noise:
        arr += np.random.default_rng(0).integers(-noise, noise + 1, arr.shape, dtype=np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(path)


@pytest.fixture()
def photos(tmp_path):
    solid(tmp_path / "red.png", (230, 20, 20))
    solid(tmp_path / "trip" / "red_copy.jpg", (228, 22, 18), size=(32, 24), noise=3)
    solid(tmp_path / "blue.png", (20, 30, 220))
    solid(tmp_path / "green.webp", (20, 210, 40))
    solid(tmp_path / "trip" / "yellow.png", (240, 230, 30))
    (tmp_path / "broken.jpg").write_bytes(b"not really a jpeg")
    (tmp_path / "notes.txt").write_text("ignore me")
    return tmp_path


def test_index_and_text_search(photos):
    idx = PhotoIndex(photos, ColorEmbedder())
    stats = idx.update()
    assert stats["indexed"] == 5 and stats["failed"] == ["broken.jpg"]
    top = [r["path"] for r in idx.search_text("a red car", 2)]
    assert set(top) == {"red.png", "trip/red_copy.jpg"}
    assert idx.search_text("blue sky", 1)[0]["path"] == "blue.png"


def test_image_search_and_duplicates(photos):
    idx = PhotoIndex(photos, ColorEmbedder())
    idx.update()
    assert idx.search_image(photos / "red.png", 1)[0]["path"] == "trip/red_copy.jpg"  # itself excluded
    solid(photos.parent / "query_green.png", (25, 200, 50))  # an outside image works too
    assert idx.search_image(photos.parent / "query_green.png", 1)[0]["path"] == "green.webp"
    assert idx.duplicates(0.995) == [sorted(["red.png", "trip/red_copy.jpg"], key=["red.png",
                                                                                   "trip/red_copy.jpg"].index)] or \
        sorted(idx.duplicates(0.995)[0]) == ["red.png", "trip/red_copy.jpg"]


def test_incremental_update_and_persistence(photos):
    emb = ColorEmbedder()
    PhotoIndex(photos, emb).update()
    idx = PhotoIndex(photos, emb)  # reloads from .photosearch/
    assert len(idx.paths) == 5
    assert idx.update()["added_or_changed"] == 0
    time.sleep(1.1)
    solid(photos / "blue.png", (250, 120, 0))  # blue photo replaced by an orange one
    os.utime(photos / "blue.png")
    (photos / "green.webp").unlink()
    stats = idx.update()
    assert stats["added_or_changed"] == 1 and stats["removed"] == 1 and stats["indexed"] == 4
    assert idx.search_text("orange", 1)[0]["path"] == "blue.png"


def test_index_from_other_model_is_ignored(photos):
    PhotoIndex(photos, ColorEmbedder()).update()

    class Other(ColorEmbedder):
        name = "other-model"

    assert PhotoIndex(photos, Other()).paths == []


def test_zero_shot_tags(photos):
    idx = PhotoIndex(photos, ColorEmbedder())
    idx.update()
    tags = idx.tag(["red", "blue", "green", "yellow"], top=1)
    assert tags["blue.png"][0][0] == "blue" and tags["trip/yellow.png"][0][0] == "yellow"


def test_server_and_path_safety(photos):
    idx = PhotoIndex(photos, ColorEmbedder())
    idx.update()
    client = TestClient(create_app(idx))
    assert "Search your photos" in client.get("/").text
    assert client.get("/search", params={"q": "green"}).json()[0]["path"] == "green.webp"
    assert client.get("/image", params={"path": "red.png"}).status_code == 200
    assert client.get("/image", params={"path": "notes.txt"}).status_code == 404
    assert client.get("/image", params={"path": "../../etc/passwd"}).status_code == 404
    assert client.get("/similar", params={"path": "red.png"}).json()[0]["path"] == "trip/red_copy.jpg"
    assert len(client.get("/duplicates", params={"threshold": 0.995}).json()) == 1


def test_cli(photos, capsys):
    main(["--model", "toy", "search", str(photos), "yellow", "-k", "1"])
    out = capsys.readouterr().out
    assert "trip/yellow.png" in out and "index: 5 photos" in out


def test_duplicates_need_matching_pixels_not_just_content(tmp_path):
    """Two images with the same content embedding but different pixels (like a dark and a light
    variant of one wallpaper) are not copies; a re-saved smaller copy is."""
    def halves(path, left, right, size=(64, 48)):
        arr = np.zeros((size[1], size[0], 3), np.uint8)
        arr[:, : size[0] // 2], arr[:, size[0] // 2:] = left, right
        Image.fromarray(arr).save(path)

    halves(tmp_path / "a.png", (230, 20, 20), (20, 20, 230))
    halves(tmp_path / "a_variant.png", (20, 20, 230), (230, 20, 20))  # same mean colour, swapped
    Image.open(tmp_path / "a.png").resize((32, 24)).save(tmp_path / "a_small.jpg", quality=80)
    idx = PhotoIndex(tmp_path, ColorEmbedder())
    idx.update()
    assert idx.vectors[idx.paths.index("a.png")] @ idx.vectors[idx.paths.index("a_variant.png")] > 0.999
    assert [sorted(g) for g in idx.duplicates(0.99)] == [["a.png", "a_small.jpg"]]
    assert sorted(idx.duplicates(0.99, max_pixel_diff=None)[0]) == ["a.png", "a_small.jpg", "a_variant.png"]
