from catch.thermal import ThermalGuard


class Fake:
    """A GPU whose temperature follows a script, with a clock that only moves when the guard sleeps."""

    def __init__(self, temps):
        self.temps, self.reads, self.now, self.slept = list(temps), 0, 0.0, []

    def read(self):
        self.reads += 1
        return self.temps.pop(0) if len(self.temps) > 1 else self.temps[0]

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def clock(self):
        return self.now


def guard(fake, **kw):
    return ThermalGuard(read=fake.read, sleep=fake.sleep, clock=fake.clock, **kw)


def test_work_goes_on_while_the_gpu_is_cool():
    fake = Fake([65])
    g = guard(fake, pause_at=80, resume_at=72)
    g.wait()
    assert fake.slept == [] and g.paused_seconds == 0


def test_work_pauses_when_hot_resumes_only_once_cool_enough_and_then_goes_slower():
    fake = Fake([81, 79, 75, 72])            # hot, then cooling; 75 is below the pause line but not cool enough
    g = guard(fake, pause_at=80, resume_at=72, rest=10, step_up=0.05)
    g.wait()
    assert fake.slept == [10, 10, 10, 0.05]  # three rests of the pause, then the first slowed-down step
    assert g.paused_seconds == 30 and g.pauses == 1 and g.hottest == 81


def test_temperature_is_read_at_most_once_per_interval():
    fake = Fake([65])
    g = guard(fake, check_every=5)
    g.wait()
    g.wait()
    fake.now += 5
    g.wait()
    assert fake.reads == 2


def test_a_failed_reading_never_stops_the_work():
    fake = Fake([None])
    g = guard(fake)
    g.wait()
    assert fake.slept == []


def test_a_pause_ends_after_the_longest_allowed_rest_even_if_still_warm():
    fake = Fake([85, 81])                    # never cools to the resume line: the room is warm
    g = guard(fake, pause_at=83, resume_at=79, rest=10, max_pause=30, step_up=0)
    g.wait()
    assert fake.slept == [10, 10, 10] and g.pauses == 1


def test_rest_after_each_piece_of_work_grows_while_the_gpu_is_above_target():
    fake = Fake([80])
    g = guard(fake, target=79, pause_at=84, check_every=0, step_up=0.05)
    g.wait(); g.wait(); g.wait()
    assert [round(x, 2) for x in fake.slept] == [0.05, 0.10, 0.15] and g.pauses == 0


def test_rest_holds_inside_the_band_and_shrinks_well_below_target():
    fake = Fake([80, 80, 78, 70, 70])        # above target twice, inside the band once, then cool
    g = guard(fake, target=79, band=3, pause_at=84, check_every=0, step_up=0.05, step_down=0.02)
    for _ in range(5):
        g.wait()
    assert [round(x, 2) for x in fake.slept] == [0.05, 0.10, 0.10, 0.08, 0.06]


def test_rest_never_grows_past_its_cap():
    fake = Fake([80])
    g = guard(fake, target=79, pause_at=84, check_every=0, step_up=0.5, max_step_rest=1.0)
    for _ in range(4):
        g.wait()
    assert fake.slept == [0.5, 1.0, 1.0, 1.0]


def test_work_runs_at_full_speed_while_cool():
    fake = Fake([70])
    g = guard(fake, target=79)
    g.wait(); g.wait()
    assert fake.slept == []


def test_the_resume_line_follows_the_target_unless_given():
    assert ThermalGuard(target=82, pause_at=85).resume_at == 81
    assert ThermalGuard(target=82, pause_at=85, resume_at=79).resume_at == 79
