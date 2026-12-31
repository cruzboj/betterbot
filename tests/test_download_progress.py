from src.tools.download_progress import ProgressMeter


def test_percent_and_time_left_follow_the_recent_speed():
    now = [0.0]
    meter = ProgressMeter(window_seconds=10, clock=lambda: now[0])
    first = meter.update(500, 1000)                 # half was there from an earlier try: that is not speed
    assert (first.percent, first.seconds_left) == (50, None)
    now[0] = 2
    assert meter.update(600, 1000).seconds_left == 8
    for now[0], done in ((13, 601), (20, 602), (23, 603)):
        last = meter.update(done, 1000)
    assert last.percent == 60 and last.seconds_left > 1000
    assert meter.update(1000, 1000).seconds_left == 0
