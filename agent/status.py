"""Best-effort progress reporting to the dashboard, plus a lock so only one sync runs at a time."""
import logging
import os
import time
from pathlib import Path
import requests

LOG = logging.getLogger("modelharbor")
STALE_LOCK_SECONDS = 4 * 3600

class Reporter:
    def __init__(self, session, server, token, device, interval=3.0):
        self.session, self.url, self.device = session, server.rstrip("/") + "/api/agents/status", device
        self.headers = {"X-ModelHarbor-Token": token}
        self.interval, self.last, self.phase = interval, 0.0, None

    def update(self, phase, **fields):
        # Phase changes are always sent; progress within a phase is throttled.
        if phase == self.phase and time.monotonic() - self.last < self.interval:
            return
        self.phase, self.last = phase, time.monotonic()
        try:
            self.session.post(self.url, headers=self.headers, timeout=10,
                              json={"device": self.device, "phase": phase, **fields})
        except requests.RequestException as exc:  # status must never break a sync
            LOG.debug("Status update failed: %s", exc)

class NullReporter:
    def update(self, phase, **fields):
        pass

def acquire_lock(path):
    """Exclusive lock file so a scheduled sync and a dashboard "Scan now" never overlap.
    A lock older than a few hours is treated as left behind by a crashed run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        pass
    try:
        if time.time() - path.stat().st_mtime <= STALE_LOCK_SECONDS:
            return False
    except FileNotFoundError:
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            return False
    reclaim = path.with_name(path.name + ".reclaim")
    try:
        if time.time() - reclaim.stat().st_mtime > 60:
            reclaim.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    try:
        os.close(os.open(reclaim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    try:
        try:
            if time.time() - path.stat().st_mtime > STALE_LOCK_SECONDS:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            return False
    finally:
        reclaim.unlink(missing_ok=True)

def release_lock(path):
    Path(path).unlink(missing_ok=True)

# Waits between attempts to report a job's result: about ten minutes in all, well inside the NAS's
# 30-minute stale window, so a finished job is never handed out and run a second time.
RESULT_RETRY_DELAYS = (5, 15, 30, 60, 120, 180, 240)

def post_result(session, url, headers, body, delays=RESULT_RETRY_DELAYS, sleep=time.sleep):
    """POST a finished job's result, retrying while the NAS is unreachable or busy.

    A 4xx answer (such as 409: the job is no longer running for this agent) is final and raised at once."""
    for attempt in range(len(delays) + 1):
        try:
            response = session.post(url, headers=headers, json=body, timeout=30)
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code < 500:
                raise
            error = exc
        except (requests.ConnectionError, requests.Timeout) as exc:
            error = exc
        if attempt == len(delays):
            raise error
        LOG.warning("Reporting a job result failed (%s); retrying in %ss", error, delays[attempt])
        sleep(delays[attempt])
