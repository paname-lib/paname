from typing import List, Type

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.attacks.mia.loss_attack import LossMIA
from paname.attacks.mia.mock_mia import MockMIA
from paname.estimator.base_estimator import WrappedTargetModel
from paname.io.dataset import Dataset


def get_possible_mia(
    wrapped_target_model: WrappedTargetModel, dataset: Dataset, membership_indicator: List[bool] | None = None
) -> list[Type[AbstractMIA]]:
    #TODO rather do a registry ?

    possible_attacks = [MockMIA]

    # LossMIA
    if hasattr(wrapped_target_model, "get_loss"):
        possible_attacks.append(LossMIA)

    return possible_attacks
