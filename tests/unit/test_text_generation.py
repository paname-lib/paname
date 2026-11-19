# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for shared text-generation helpers in ``utils.text_generation``.

Pure and offline: only hand-computed scalars, no model fixtures.
"""

import numpy as np
import pytest

from paname.signal_extraction.utils.text_generation import (
    MIN_DECAY_TEMPERATURE,
    DecayingTemperatureWarper,
    resolved_temperature_for_step,
)


class TestResolvedTemperatureForStep:
    @pytest.mark.parametrize(
        ("step", "expected"),
        [
            (0, 2.0),  # first step holds initial_temp
            (1, 1.25),  # linear mid-point
            (2, 0.5),  # last step lands on final_temp
        ],
    )
    def test_linear_decay(self, step, expected):
        # initial=2.0, final=0.5 over 2 steps -> [2.0, 1.25, 0.5]
        assert resolved_temperature_for_step(step, 2.0, 0.5, 2) == pytest.approx(expected)

    def test_zero_final_temp_clamped_to_min(self):
        # final_temp=0 reads as "decay to near-greedy", floored at MIN_DECAY_TEMPERATURE.
        assert resolved_temperature_for_step(1, 1.0, 0.0, 1) == MIN_DECAY_TEMPERATURE

    def test_constant_schedule_holds_initial(self):
        # Not a decaying schedule: every step holds the shared temperature.
        assert resolved_temperature_for_step(0, 0.7, 0.7, 5) == 0.7
        assert resolved_temperature_for_step(5, 0.7, 0.7, 5) == 0.7

    def test_max_steps_must_be_positive(self):
        with pytest.raises(ValueError, match="max_steps"):
            resolved_temperature_for_step(0, 1.0, 0.5, 0)


class TestDecayingTemperatureWarper:
    def test_decays_linear_across_calls(self):
        # initial=2.0, final=0.5 over 2 steps -> temps [2.0, 1.25, 0.5]
        warper = DecayingTemperatureWarper(initial_temp=2.0, final_temp=0.5, max_steps=2)
        scores = np.array([2.0, 4.0])

        np.testing.assert_allclose(warper(None, scores), [1.0, 2.0])  # / 2.0
        np.testing.assert_allclose(warper(None, scores), [1.6, 3.2])  # / 1.25
        np.testing.assert_allclose(warper(None, scores), [4.0, 8.0])  # / 0.5

    def test_zero_final_temp_clamped_to_min(self):
        # final_temp=0 reads as "decay to near-greedy", floored at MIN_DECAY_TEMPERATURE.
        warper = DecayingTemperatureWarper(initial_temp=1.0, final_temp=0.0, max_steps=2)
        warper(None, np.array([1.0]))
        warper(None, np.array([1.0]))

        out = warper(None, np.array([1.0]))  # step 2/2 -> raw 0.0, clamped
        np.testing.assert_allclose(out, [1.0 / MIN_DECAY_TEMPERATURE])
