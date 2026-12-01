"""Timed status effect lifecycle tracker for auctioned items and grace shields."""

from __future__ import annotations

from dataclasses import replace

from core.contracts import ActiveEffect, EffectType, ItemType

_ITEM_TO_EFFECT: dict[ItemType, EffectType] = {
    ItemType.POWER_PELLET: EffectType.POWER_PELLET,
    ItemType.SONAR_RADAR: EffectType.SONAR_RADAR,
    ItemType.GHOST_BRIBE: EffectType.GHOST_BRIBE,
    ItemType.EMP_SABOTAGE: EffectType.EMP_SABOTAGE,
}


def _coerce_effect_type(effect_type: EffectType | ItemType) -> EffectType | None:
    """Convert EffectType or timed ItemType into EffectType; return None for instant items."""
    if isinstance(effect_type, EffectType):
        return effect_type
    if isinstance(effect_type, ItemType):
        return _ITEM_TO_EFFECT.get(effect_type)
    raise TypeError(
        f"effect_type must be EffectType or ItemType, got {type(effect_type).__name__}"
    )


class ItemEffectTracker:
    """Manages active timed ``ActiveEffect`` instances across agents."""

    def __init__(self) -> None:
        self._effects: dict[tuple[str, EffectType], ActiveEffect] = {}

    def clear(self) -> None:
        """Remove all tracked effects."""
        self._effects.clear()

    def clear_agent(self, agent_id: str) -> None:
        """Remove all active effects currently affecting ``agent_id``."""
        keys_to_delete = [key for key in self._effects if key[0] == agent_id]
        for key in keys_to_delete:
            del self._effects[key]

    def activate(
        self,
        effect_type: EffectType | ItemType,
        source_agent_id: str,
        duration_turns: int,
        target_agent_id: str | None = None,
    ) -> ActiveEffect | None:
        """Activate or refresh a timed effect on the target (or source) agent.

        Instant items such as ``ItemType.EXTRA_LIFE`` or non-positive durations
        do not register a timed ``ActiveEffect`` and return ``None``.
        """
        if isinstance(duration_turns, bool) or not isinstance(duration_turns, int):
            raise TypeError(
                f"duration_turns must be an int, got {type(duration_turns).__name__}"
            )

        coerced = _coerce_effect_type(effect_type)
        if coerced is None:
            return None

        affected_agent_id = (
            target_agent_id if target_agent_id is not None else source_agent_id
        )
        key = (affected_agent_id, coerced)

        if duration_turns <= 0:
            self._effects.pop(key, None)
            return None

        effect = ActiveEffect(
            effect_type=coerced,
            remaining_turns=duration_turns,
            source_agent_id=source_agent_id,
            target_agent_id=target_agent_id,
        )
        self._effects[key] = effect
        return effect

    def tick_decay(self) -> tuple[ActiveEffect, ...]:
        """Decrement remaining turns on all active effects and expire finished ones."""
        expired: list[tuple[tuple[str, EffectType], ActiveEffect]] = []
        updated: dict[tuple[str, EffectType], ActiveEffect] = {}

        for key, effect in self._effects.items():
            next_turns = effect.remaining_turns - 1
            decayed = replace(effect, remaining_turns=next_turns)
            if next_turns <= 0:
                expired.append((key, decayed))
            else:
                updated[key] = decayed

        self._effects = updated
        expired.sort(key=lambda item: (item[0][0], item[0][1].value))
        return tuple(effect for _, effect in expired)

    def get_active_effects(self, agent_id: str) -> tuple[ActiveEffect, ...]:
        """Return all active effects affecting ``agent_id`` sorted by effect type."""
        effects = [
            effect
            for (affected_id, _), effect in self._effects.items()
            if affected_id == agent_id
        ]
        effects.sort(key=lambda eff: eff.effect_type.value)
        return tuple(effects)

    def has_effect(self, agent_id: str, effect_type: EffectType | ItemType) -> bool:
        """Return True when ``agent_id`` currently has ``effect_type`` active."""
        coerced = _coerce_effect_type(effect_type)
        if coerced is None:
            return False
        effect = self._effects.get((agent_id, coerced))
        return effect is not None and effect.remaining_turns > 0

    def remaining_turns(self, agent_id: str, effect_type: EffectType | ItemType) -> int:
        """Return remaining turns for ``effect_type`` on ``agent_id`` (0 if absent)."""
        coerced = _coerce_effect_type(effect_type)
        if coerced is None:
            return 0
        effect = self._effects.get((agent_id, coerced))
        return effect.remaining_turns if effect is not None else 0
