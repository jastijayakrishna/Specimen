"""Keeps the laptop's GPU cool. Call wait() between small pieces of work (a training step, an episode).

Measured on this laptop, 2026-11-10: the GPU rests near 70-77 C when idle, follows its power draw within a
second or two (about 80 C at 30 W, 85 C at 55 W on battery), and throttles at 87 C. Stopping only once it
was hot let it touch 87 C, so the guard works in two stages:
- every piece of work is followed by a rest. The rest grows a little at each check while the GPU is above
  `target` and shrinks while it is well below, so the load settles at what the cooling can carry;
- at `pause_at` work stops until the GPU is back at `resume_at`.
"""
import subprocess
import time


def gpu_temperature():
    """The GPU's temperature in C, or None when it can't be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


class ThermalGuard:
    def __init__(self, target=79.0, band=3.0, pause_at=84.0, resume_at=None, step_up=0.05, step_down=0.02,
                 max_step_rest=2.0, check_every=2.0, rest=5.0, max_pause=300.0,
                 read=gpu_temperature, sleep=time.sleep, clock=time.monotonic):
        self.target, self.band, self.pause_at = target, band, pause_at
        self.resume_at = target - 1.0 if resume_at is None else resume_at
        self.step_up, self.step_down, self.max_step_rest = step_up, step_down, max_step_rest
        self.check_every, self.rest = check_every, rest
        self.max_pause = max_pause                  # a warm room must not stop the work for good
        self.read, self.sleep, self.clock = read, sleep, clock
        self.last_check, self.step_rest = None, 0.0
        self.paused_seconds, self.eased_seconds, self.pauses, self.hottest = 0.0, 0.0, 0, None

    def wait(self):
        """Rest as long as the GPU's temperature asks for, then return."""
        now = self.clock()
        if self.last_check is None or now - self.last_check >= self.check_every:
            self.last_check = now
            self._check()
        if self.step_rest > 0:
            self.sleep(self.step_rest)
            self.eased_seconds += self.step_rest

    def _check(self):
        temp = self.read()
        if temp is None:
            return
        self.hottest = temp if self.hottest is None else max(self.hottest, temp)
        if temp >= self.pause_at:
            self.pauses += 1
            rested = 0.0
            while temp is not None and temp > self.resume_at and rested < self.max_pause:
                self.sleep(self.rest)
                rested += self.rest
                self.paused_seconds += self.rest
                temp = self.read()
            self.last_check = self.clock()
            self.step_rest = min(self.max_step_rest, self.step_rest + self.step_up)   # it got hot: slow down
        elif temp >= self.target:
            self.step_rest = min(self.max_step_rest, self.step_rest + self.step_up)
        elif temp < self.target - self.band:
            self.step_rest = max(0.0, self.step_rest - self.step_down)
