"""llama-swap: one model file per GGUF, written once and never overwritten, plus status, load and unload."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import llamacpp_scan
import llamaswap
from tests.test_llamacpp import RouterResponse


def folders(tmp_path):
    models, config = tmp_path / "models", tmp_path / "swap"
    models.mkdir()
    return models, config


def test_each_model_gets_a_file_with_its_projector(tmp_path):
    models, config = folders(tmp_path)
    for name in ("qwen3-8b-Q4_K_M.gguf", "vision-Q6_K.gguf", "mmproj-vision-Q6_K.gguf", "mmproj-F16.gguf",
                 "big-00001-of-00002.gguf", "big-00002-of-00002.gguf", "new.gguf.partial", "notes.txt"):
        (models / name).write_bytes(b"x")
    added, removed = llamaswap.sync(models, config)
    assert sorted(added) == ["big", "qwen3-8b-Q4_K_M", "vision-Q6_K"] and removed == []
    text = (config / "vision-Q6_K.yaml").read_text()
    assert f"--mmproj {models}/mmproj-vision-Q6_K.gguf" in text and "${PORT}" in text
    assert f"-m {models}/big-00001-of-00002.gguf" in (config / "big.yaml").read_text()
    assert "--mmproj" not in (config / "qwen3-8b-Q4_K_M.yaml").read_text()


def test_files_are_valid_yaml_even_for_odd_paths(tmp_path):
    yaml = __import__("pytest").importorskip("yaml")
    models, config = tmp_path / "my models", tmp_path / "swap"
    models.mkdir()
    (models / "m.gguf").write_bytes(b"x")
    llamaswap.sync(models, config, args=["-c", "8192"], ttl=60)
    model = yaml.safe_load((config / "m.yaml").read_text())["models"]["m"]
    assert model["ttl"] == 60 and f"-m '{models}/m.gguf' -c 8192" in model["cmd"]


def test_edited_files_are_kept_and_never_overwritten(tmp_path):
    models, config = folders(tmp_path)
    (models / "a.gguf").write_bytes(b"x")
    (models / "b.gguf").write_bytes(b"x")
    llamaswap.sync(models, config)
    edited = (config / "a.yaml").read_text().replace("32768", "65536")
    (config / "a.yaml").write_text(edited)
    (models / "a.gguf").unlink()
    (models / "b.gguf").unlink()
    (config / "mine.yaml").write_text(f'models:\n  "mine":\n    cmd: llama-server -m {models}/gone.gguf\n')
    added, removed = llamaswap.sync(models, config)
    assert (added, removed) == ([], ["b"])  # only the untouched file of a deleted model goes
    assert (config / "a.yaml").read_text() == edited and (config / "mine.yaml").exists()
    (models / "a.gguf").write_bytes(b"x")
    assert llamaswap.sync(models, config) == ([], []) and (config / "a.yaml").read_text() == edited


class SwapSession:
    """llama-swap: GET /running, /v1/models, /upstream/<id>/health and POST /api/models/unload/<id>."""
    def __init__(self):
        self.calls = []
    def get(self, url, **kwargs):
        self.calls.append(("GET", url))
        if url.endswith("/running"):
            return RouterResponse({"running": [{"model": "a", "state": "ready"}, {"model": "b", "state": "starting"}]})
        if url.endswith("/v1/models"):
            return RouterResponse({"data": [{"id": "a"}, {"id": "b"}, {"id": "c"}]})
        return RouterResponse({}, 200)
    def post(self, url, **kwargs):
        self.calls.append(("POST", url))
        return RouterResponse({"msg": "ok"})


def test_statuses_load_and_unload_through_llama_swap():
    session = SwapSession()
    assert llamacpp_scan.statuses(session, "http://127.0.0.1:9292") == {"a": "loaded", "b": "loading", "c": "unloaded"}
    llamacpp_scan.action(session, "http://127.0.0.1:9292/", "load", "c d")
    llamacpp_scan.action(session, "http://127.0.0.1:9292", "unload", "a")
    assert ("GET", "http://127.0.0.1:9292/upstream/c%20d/health") in session.calls
    assert session.calls[-1] == ("POST", "http://127.0.0.1:9292/api/models/unload/a")


def test_projector_arriving_after_the_model_updates_an_untouched_file(tmp_path):
    models, config = folders(tmp_path)
    (models / "a.gguf").write_bytes(b"x")
    (models / "b.gguf").write_bytes(b"x")
    llamaswap.sync(models, config)
    edited = (config / "b.yaml").read_text().replace("32768", "8192")
    (config / "b.yaml").write_text(edited)
    (models / "mmproj-a.gguf").write_bytes(b"p")
    (models / "mmproj-b.gguf").write_bytes(b"p")
    llamaswap.sync(models, config)
    assert "--mmproj" in (config / "a.yaml").read_text()
    assert (config / "b.yaml").read_text() == edited  # yours: left alone
    assert llamaswap._untouched((config / "a.yaml").read_text())
