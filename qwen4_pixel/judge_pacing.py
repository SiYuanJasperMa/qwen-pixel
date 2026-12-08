"""Space judge requests and defer new calls after a confirmed provider rate rejection."""
from functools import wraps
import json
import math
import re
import threading
import time


class JudgeRequestPacer:
    def __init__(self, minimum_interval=0.0, rate_limit_backoff=0.0,
                 clock=time.monotonic, sleep=time.sleep):
        if any(not math.isfinite(v) or v < 0 for v in (minimum_interval, rate_limit_backoff)):
            raise ValueError('Judge pacing values must be finite and nonnegative')
        self.minimum_interval = minimum_interval
        self.rate_limit_backoff = rate_limit_backoff
        self.clock, self.sleep = clock, sleep
        self.lock = threading.Lock()
        self.next_allowed = 0.0

    def wait(self):
        while True:
            with self.lock:
                now = self.clock()
                delay = self.next_allowed - now
                if delay <= 0:
                    self.next_allowed = now + self.minimum_interval
                    return
            # Keep the lock available so a concurrent rejection can extend the wait.
            self.sleep(delay)

    def wrap(self, call):
        @wraps(call)
        def paced(*args, **kwargs):
            self.wait()
            try:
                return call(*args, **kwargs)
            except RuntimeError as error:
                text = str(error)
                if text.startswith('Raw-chat error ') and re.search(r'"code"\s*:\s*4055\b', text):
                    with self.lock:
                        self.next_allowed = max(self.next_allowed, self.clock() + self.rate_limit_backoff)
                    print(json.dumps({'stage': 'judge_rate_limit', 'error_code': 4055,
                                      'backoff_seconds': self.rate_limit_backoff}), flush=True)
                # Existing scoring logic persists the failure; this wrapper never retries a call.
                raise
        return paced
