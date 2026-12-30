import exchange_calendars as xc
import pandas as pd


class Clock:
    def __init__(self, c):
        self.config = c
        a, b = c.splits.train[0], c.splits.holdout[1]
        schedule = xc.get_calendar("XNYS", start=str(a.year - 1), end=str(b.year + 1)).schedule
        self.opens = pd.DatetimeIndex(schedule.open)
        self.closes = pd.DatetimeIndex(schedule.close)
        self.days = self.opens.normalize()
        self.checks = self.closes + pd.Timedelta(minutes=c.event.decision_delay_minutes)
        self.latency = pd.Timedelta(seconds=c.event.execution_latency_seconds)

    def entry(self, time):
        return int(self.opens.searchsorted(time + self.latency, side="right"))

    def align(self, release, available):
        if available < release:
            raise ValueError("early availability")
        return int(self.closes.searchsorted(release, side="right")), int(
            self.checks.searchsorted(available)
        )

    def responsive(self, available, precise):
        if not precise:
            return None
        return self.entry(available + pd.Timedelta(minutes=self.config.event.decision_delay_minutes))

    def bounds(self, pair):
        return tuple(
            int(self.days.searchsorted(pd.Timestamp(d, tz="UTC"), side=side))
            for d, side in zip(pair, ["left", "right"])
        )


def end_of_date(value, zone):
    if not zone:
        raise ValueError("Source timezone required")
    return (pd.Timestamp(str(value)[:10]) + pd.Timedelta(days=1)).tz_localize(zone).tz_convert(
        "UTC"
    ) - pd.Timedelta(nanoseconds=1)
