"""Agent implementations and competitive optimization variants for Cyber-Arena."""

from __future__ import annotations

from agents.baseline_agent import BaselineCyberAgent
from agents.variant_1 import AggressivePredatorAgent
from agents.variant_2 import EconomicSpeculatorAgent
from agents.variant_3 import InfoSabotageTacticianAgent
from agents.variant_4 import AdaptiveHybridAgent
from core.contracts import BehaviorProfile

VARIANT_CLASSES: dict[str, tuple[type[BaselineCyberAgent], BehaviorProfile]] = {
    "variant_1": (AggressivePredatorAgent, BehaviorProfile.PREDATOR),
    "variant_2": (EconomicSpeculatorAgent, BehaviorProfile.SPECULATOR),
    "variant_3": (InfoSabotageTacticianAgent, BehaviorProfile.SURVIVOR),
    "variant_4": (AdaptiveHybridAgent, BehaviorProfile.BALANCED),
}

__all__ = [
    "AdaptiveHybridAgent",
    "AggressivePredatorAgent",
    "BaselineCyberAgent",
    "EconomicSpeculatorAgent",
    "InfoSabotageTacticianAgent",
    "VARIANT_CLASSES",
]
