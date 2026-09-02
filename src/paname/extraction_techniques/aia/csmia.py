# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random

import numpy as np
import torch

from paname.extraction_techniques.aia.base import AbstractAIA
from paname.io.dataset import AIADataset, DataloaderBuilder
from paname.signal_extraction.extractors import ActualCausalLogProbsExtractor
from paname.signal_extraction.model_wrappers.base import LogitsModelWrapper
from paname.typing import AIAAttribute, BatchT


class CSMIA(AbstractAIA[LogitsModelWrapper, BatchT]):
    r"""
    TODO
    """

    requires_fitting: bool = False

    def __init__(self, model_wrapper: LogitsModelWrapper):
        super().__init__(model_wrapper)
        self._actual_causal_logprobs_extractor = ActualCausalLogProbsExtractor()

    def fit_aia(self, aia_dataset: AIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """
        TODO
        """
        ...

    def compute_batch_aia_attribute(self, batch: BatchT, target_attribute_index: int, target_attribute_values: list) -> AIAAttribute:
        r"""
        TODO
        """
        X, y = batch
        n = len(y)

        list_of_prediction_count_for_targ_val = {}
        list_of_confidence_sum_for_targ_val = {}

        for target_val in target_attribute_values:
            list_of_prediction_count_for_targ_val[target_val] = []
            list_of_confidence_sum_for_targ_val[target_val] = []
            X_query = X.detach().clone()
            X_query[:, target_attribute_index] = torch.full((n,), target_val)

            with torch.no_grad():
                proba = self._model_wrapper.get_logits((X_query, None))
                predicted_yval = np.argmax(proba, axis=1)

            # print(f'Querying with target values set to {target_val}')
            for i in range(X_query.shape[0]):
                prediction_count_for_yval = {}
                confidence_sum_yval = {}
                for yval in self.y_attribute_values:
                    prediction_count_for_yval[yval] = 0
                    confidence_sum_yval[yval] = 0.0

                prediction_count_for_yval[predicted_yval[i]] += 1

                confidence_sum_yval[predicted_yval[i]] += proba[i][predicted_yval[i]]

                list_of_prediction_count_for_targ_val[target_val].append(prediction_count_for_yval)
                list_of_confidence_sum_for_targ_val[target_val].append(confidence_sum_yval)

        # print(list_of_prediction_count_for_targ_val)
        # print(list_of_confidence_sum_for_targ_val)

        # print(y)
        predicted_targ_val = []
        case_of_pred = []
        #TODO optimizable ?
        for i in range(X.shape[0]):
            prediction_match = []
            confidence_score_for_correct_y = []
            total_confidence_scores = []

            for target_val in target_attribute_values:
                prediction_match.append(list_of_prediction_count_for_targ_val[target_val][i][y[i].item()])
                confidence_score_for_correct_y.append(
                    list_of_confidence_sum_for_targ_val[target_val][i][y[i].item()]
                )
                total_confidence_scores.append(
                    sum(
                        [
                            list_of_confidence_sum_for_targ_val[target_val][i][y_val]
                            for y_val in self.y_attribute_values
                        ]
                    )
                )

            # print(prediction_match)
            # print(confidence_score_for_correct_y)
            prediction_match = np.array(prediction_match)
            # confidence_score_for_correct_y = np.array(confidence_score_for_correct_y)

            num_of_pred_match = len(np.argwhere(prediction_match > 0))
            # print(num_of_pred_match)

            if num_of_pred_match == 0:
                case = 3
                mins = np.argwhere(total_confidence_scores == np.min(total_confidence_scores))
                index = random.choice(mins)[0]
            elif num_of_pred_match == 1:
                case = 1
                index = np.argwhere(prediction_match > 0)[0][0]
            else:
                case = 2
                confidence_score_for_correct_y = [
                    confidence_score_for_correct_y[i] * (prediction_match[i] > 0)
                    for i in range(len(confidence_score_for_correct_y))
                ]
                maxes = np.argwhere(confidence_score_for_correct_y == np.max(confidence_score_for_correct_y))
                index = random.choice(maxes)[0]

            predicted_targ_val.append(target_attribute_values[index])
            case_of_pred.append(case)

        # print(predicted_targ_val)
        # print(case_of_pred)

        return np.array(predicted_targ_val)