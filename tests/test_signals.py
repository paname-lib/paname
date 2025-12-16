import pytest

from paname.estimator.base import LossEstimator
from paname.signals import LossSignal


class MockEstimator(LossEstimator):
    def get_loss(self, batch):
        return [1.0, 2.0]


def test_loss_signal_extraction():
    signal = LossSignal()
    estimator = MockEstimator()
    result = signal.extract(estimator, "batch")
    assert result == [1.0, 2.0]
