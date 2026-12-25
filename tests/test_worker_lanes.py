"""The agent's dashboard worker runs each kind of job on its own thread."""
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import modelharbor_agent as agent
import download_worker


def test_lanes_split_long_jobs_from_quick_ones(monkeypatch):
    monkeypatch.setattr(agent, "discover_roots", lambda: [])
    lanes = agent.worker_lanes({"server": "http://nas", "device": "pc"}, "t")
    labels = {name: [label for label, _ in steps] for name, steps in lanes.items()}
    assert labels == {"scan": ["Scan request"], "control": ["Delete", "Cleanup", "Model config"], "hashes": ["Hash job"],
                      "downloads": ["Download"], "converts": ["Conversion"], "extensions": ["Extension"],
                      "benchmarks": ["Benchmark"]}
    off = agent.worker_lanes({"server": "http://nas", "device": "pc", "downloads_enabled": False,
                              "converts_enabled": False, "deletes_enabled": False, "benchmarks_enabled": False,
                              "config_edits_enabled": False, "extensions_enabled": False}, "t")
    assert {name: [label for label, _ in steps] for name, steps in off.items()} == {
        "scan": ["Scan request"], "hashes": ["Hash job"]}


def test_disabled_unsloth_delete_job_is_failed_without_contacting_server():
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'job': {'id': '1', 'device': 'pc:unsloth', 'paths': ['unsloth://repo'], 'runtime_meta': {}}}
    class Session:
        def __init__(self): self.result = None
        def get(self, *args, **kwargs): return Response()
        def post(self, url, **kwargs): self.result = kwargs['json']; return Response()
        def delete(self, *args, **kwargs): raise AssertionError('Unsloth must not be contacted')
    session = Session()
    assert download_worker.process_delete(session, 'http://nas', 'token', 'pc', [])
    assert 'disabled' in session.result['error']


def test_lane_drains_its_queue_and_survives_errors():
    stop, calls = threading.Event(), []
    jobs = [True, True, False]

    def step(session):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("NAS hiccup")
        if len(calls) >= 4:
            stop.set()
        return jobs.pop(0) if jobs else False

    started = time.monotonic()
    agent._lane("test", 0.05, [("Step", step)], stop)
    assert len(calls) == 4 and time.monotonic() - started < 2


def test_a_long_download_does_not_block_hash_jobs(monkeypatch):
    stop, hashed, release = threading.Event(), threading.Event(), threading.Event()

    def download(session):
        release.wait(5)  # a multi-hour download
        return False

    def hash_job(session):
        hashed.set()
        return False

    monkeypatch.setattr(agent, "worker_lanes", lambda cfg, token: {
        "downloads": [("Download", download)], "hashes": [("Hash job", hash_job)]})
    worker = threading.Thread(target=agent.run_hash_worker, args=({"hash_poll_seconds": 10}, "t", stop))
    worker.start()
    try:
        assert hashed.wait(2), "hash job waited on the download"
    finally:
        stop.set()
        release.set()
        worker.join(5)
    assert not worker.is_alive()


def test_job_result_is_retried_while_the_nas_is_unreachable():
    import requests
    from status import post_result

    class Answer:
        def __init__(self, code):
            self.status_code = code
        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    class Flaky:
        def __init__(self, answers):
            self.answers, self.calls = list(answers), 0
        def post(self, *a, **k):
            self.calls += 1
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return Answer(answer)

    waits = []
    session = Flaky([requests.ReadTimeout("read timed out"), 503, 200])
    post_result(session, "http://nas/api/downloads/1/result", {}, {}, delays=(1, 2, 3), sleep=waits.append)
    assert session.calls == 3 and waits == [1, 2]

    # A 409 (the job is no longer running for this agent) is final: no retry.
    session = Flaky([409])
    with pytest.raises(requests.HTTPError):
        post_result(session, "u", {}, {}, delays=(1, 2), sleep=waits.append)
    assert session.calls == 1

    # Still unreachable after every retry: the error reaches the lane, which logs it.
    session = Flaky([requests.ConnectionError("refused")] * 3)
    with pytest.raises(requests.ConnectionError):
        post_result(session, "u", {}, {}, delays=(1, 2), sleep=lambda s: None)
    assert session.calls == 3
