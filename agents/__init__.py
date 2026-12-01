"""Agent implementations and competitive optimization variants for Cyber-Arena."""

from __future__ import annotations

from agents.auction_modeler import OpponentAuctionModeler
from agents.baseline_agent import BaselineCyberAgent
from agents.belief import BayesianBeliefTracker
from agents.human_agent import HumanControlledAgent
from agents.variant_1 import AggressivePredatorAgent
from agents.variant_2 import EconomicSpeculatorAgent
from agents.variant_3 import InfoSabotageTacticianAgent
from agents.variant_4 import AdaptiveHybridAgent
from agents.variant_5_bayesian_mcts import BayesianMCTSAgent
from core.contracts import BehaviorProfile

VARIANT_CLASSES: dict[str, tuple[type[BaselineCyberAgent], BehaviorProfile]] = {
    "variant_1": (AggressivePredatorAgent, BehaviorProfile.PREDATOR),
    "variant_2": (EconomicSpeculatorAgent, BehaviorProfile.SPECULATOR),
    "variant_3": (InfoSabotageTacticianAgent, BehaviorProfile.SURVIVOR),
    "variant_4": (AdaptiveHybridAgent, BehaviorProfile.BALANCED),
    "variant_5": (BayesianMCTSAgent, BehaviorProfile.BALANCED),
}

__all__ = [
    "AdaptiveHybridAgent",
    "AggressivePredatorAgent",
    "BaselineCyberAgent",
    "BayesianBeliefTracker",
    "BayesianMCTSAgent",
    "EconomicSpeculatorAgent",
    "HumanControlledAgent",
    "InfoSabotageTacticianAgent",
    "OpponentAuctionModeler",
    "VARIANT_CLASSES",
]
