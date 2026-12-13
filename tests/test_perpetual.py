import pytest

from wordscaper.device import runner
from wordscaper.device.native_ios import PauseRequested


def test_recovery_backoff_is_bounded():
    assert [runner.recovery_delay(i) for i in range(1, 8)] == [.5, 1, 2, 4, 8, 15, 15]
    assert runner.recovery_delay(10000) == 15


def test_attempt_limit_filters_only_failed_or_finished_words():
    assert runner.eligible_words(
        {"DAILY", "LADY", "LID", "DAY"}, {"DAY"}, {"DAILY": 3, "LADY": 2}
    ) == ["LADY", "LID"]


def test_recovery_wait_honors_pause():
    def pause():
        raise PauseRequested
    with pytest.raises(PauseRequested):
        runner.wait_for_recovery(10, pause)
