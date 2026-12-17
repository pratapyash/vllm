# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM silently ignores audio encoder LoRA when a model lacks these hooks."""

from types import SimpleNamespace

import pytest

from vllm.model_executor.models.voxtral import VoxtralForConditionalGeneration
from vllm.model_executor.models.voxtral_realtime import VoxtralRealtimeGeneration


@pytest.mark.parametrize(
    "num_mm_embeds,expected",
    [(1, (1500, 375)), (375, (1500, 375)), (376, (3000, 750)), (750, (3000, 750))],
)
def test_lora_token_counts_cover_whole_chunks(num_mm_embeds, expected):
    model = SimpleNamespace(
        config=SimpleNamespace(audio_config=SimpleNamespace(max_source_positions=1500)),
        downsample_factor=4,
    )
    counts = VoxtralForConditionalGeneration.get_mm_lora_token_counts(
        model, modality="audio", mm_kwargs=None, num_mm_embeds=num_mm_embeds
    )
    assert counts == expected


def test_tower_connector_lora_support():
    assert VoxtralForConditionalGeneration.supports_tower_connector_lora
    assert not VoxtralRealtimeGeneration.supports_tower_connector_lora
