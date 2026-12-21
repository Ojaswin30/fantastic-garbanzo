"""Post-generation guardrail validation, clamping, and safe fallbacks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..schemas import (
    CharacterProfile,
    GameState,
    GuardrailPolicy,
    InputAnalysis,
    NPCReaction,
    RawAITurnOutput,
    RelationshipDelta,
    SceneSpec,
    StoryDefinition,
)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _find_forbidden_keyword(text: str, forbidden_keywords: list[str]) -> str | None:
    """Return the first forbidden keyword matched as a whole word, or None."""
    text_lower = text.lower()
    for kw in forbidden_keywords:
        pattern = rf"\b{re.escape(kw.lower())}\b"
        if re.search(pattern, text_lower):
            return kw
    return None


@dataclass
class ValidationResult:
    """Outcome of guardrail validation on a RawAITurnOutput."""

    valid: bool
    sanitized: RawAITurnOutput
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_and_sanitize(
    raw: RawAITurnOutput,
    story: StoryDefinition,
    scene: SceneSpec,
    policy: GuardrailPolicy,
    custom_errors: list[str] | None = None,
) -> ValidationResult:
    """Validate AI output against GuardrailPolicy and clamp numeric deltas."""
    errors: list[str] = list(custom_errors or [])
    warnings: list[str] = []
    sanitized = raw.model_copy(deep=True)

    participant_set = set(scene.participants)
    allowed_decision_ids = {d.id for d in scene.allowed_decisions}

    # 1. Participant & expression validation
    for reaction in sanitized.reactions:
        if not policy.allow_unscripted_events and reaction.speaker_id not in participant_set:
            errors.append(
                f"Speaker '{reaction.speaker_id}' is not an active participant in scene '{scene.id}'."
            )
            continue

        char: CharacterProfile | None = story.characters.get(reaction.speaker_id)
        if char is not None and policy.enforce_expression_enum:
            expr_lookup = {e.lower(): e for e in char.allowed_expressions}
            normalized = expr_lookup.get(reaction.expression.strip().lower())
            if normalized is None:
                errors.append(
                    f"Invalid expression '{reaction.expression}' for '{char.id}'. "
                    f"Allowed: {char.allowed_expressions}"
                )
            else:
                reaction.expression = normalized

    # 2. Forbidden revelation keyword blocking across dialogue and published metadata
    if policy.block_forbidden_revelations and scene.forbidden_keywords:
        for reaction in sanitized.reactions:
            matched_kw = _find_forbidden_keyword(reaction.dialogue, scene.forbidden_keywords)
            if matched_kw is not None:
                errors.append(
                    f"Dialogue from '{reaction.speaker_id}' referenced forbidden keyword '{matched_kw}'."
                )
            matched_expr_kw = _find_forbidden_keyword(
                reaction.expression, scene.forbidden_keywords
            )
            if matched_expr_kw is not None:
                errors.append(
                    f"Expression from '{reaction.speaker_id}' referenced forbidden keyword '{matched_expr_kw}'."
                )
            if reaction.mood_shift is not None:
                matched_mood_kw = _find_forbidden_keyword(
                    reaction.mood_shift, scene.forbidden_keywords
                )
                if matched_mood_kw is not None:
                    errors.append(
                        f"Mood shift from '{reaction.speaker_id}' referenced forbidden keyword '{matched_mood_kw}'."
                    )

        analysis_fields = (
            ("intent", sanitized.analysis.intent),
            ("tone", sanitized.analysis.tone),
            ("emotion", sanitized.analysis.emotion),
            ("decision_category", sanitized.analysis.decision_category),
        )
        for field_name, field_value in analysis_fields:
            matched_kw = _find_forbidden_keyword(field_value, scene.forbidden_keywords)
            if matched_kw is not None:
                errors.append(
                    f"Analysis field '{field_name}' referenced forbidden keyword '{matched_kw}'."
                )

    # 3. Decision category check on commit
    if (
        policy.restrict_decision_categories
        and sanitized.should_commit_decision
        and scene.allowed_decisions
        and sanitized.analysis.decision_category not in allowed_decision_ids
    ):
        errors.append(
            f"Decision category '{sanitized.analysis.decision_category}' is not in "
            f"allowed decisions: {sorted(allowed_decision_ids)}"
        )

    # 4. Deterministic numeric delta clamping
    if policy.clamp_state_deltas:
        bounds = scene.delta_bounds
        for trait, delta in list(sanitized.proposed_trait_deltas.items()):
            low, high = bounds.per_trait_bounds.get(trait, (bounds.trait_min, bounds.trait_max))
            clamped = _clamp(delta, low, high)
            if clamped != delta:
                warnings.append(f"Clamped trait '{trait}' delta from {delta} to {clamped}.")
                sanitized.proposed_trait_deltas[trait] = clamped

        for char_id, rel_delta in list(sanitized.proposed_relationship_deltas.items()):
            clamped_like = _clamp(rel_delta.likeability, bounds.likeability_min, bounds.likeability_max)
            clamped_trust = _clamp(rel_delta.trust, bounds.trust_min, bounds.trust_max)
            if clamped_like != rel_delta.likeability or clamped_trust != rel_delta.trust:
                warnings.append(f"Clamped relationship delta for '{char_id}'.")
                sanitized.proposed_relationship_deltas[char_id] = RelationshipDelta(
                    likeability=clamped_like,
                    trust=clamped_trust,
                )

    return ValidationResult(
        valid=len(errors) == 0,
        sanitized=sanitized,
        errors=errors,
        warnings=warnings,
    )


def build_fallback_output(
    story: StoryDefinition,
    scene: SceneSpec,
    state: GameState,
    status_hint: str = "deflect",
    policy: GuardrailPolicy | None = None,
) -> RawAITurnOutput:
    """Construct a safe, disclosure-checked in-character fallback output."""
    enforce_keywords = (
        policy.block_forbidden_revelations if policy is not None else True
    ) and bool(scene.forbidden_keywords)
    reactions: list[NPCReaction] = []
    for char_id in scene.participants:
        char = story.characters.get(char_id)
        if char is None:
            continue
        rel = state.relationships.get(char_id)
        mood = rel.current_mood if rel else char.initial_mood
        candidates = [
            char.fallback_lines.get(status_hint),
            char.fallback_lines.get(mood.lower()),
            char.fallback_lines.get("default"),
            f"{char.name} eyes you silently, waiting for a straight answer.",
            "...",
        ]
        line = "..."
        for candidate in candidates:
            if not candidate:
                continue
            if enforce_keywords and _find_forbidden_keyword(candidate, scene.forbidden_keywords):
                continue
            line = candidate
            break
        expr = mood if mood in char.allowed_expressions else char.allowed_expressions[0]
        reactions.append(NPCReaction(speaker_id=char.id, dialogue=line, expression=expr))

    return RawAITurnOutput(
        analysis=InputAnalysis(
            intent="fallback",
            tone="neutral",
            emotion="neutral",
            aggression="low",
            cooperation="low",
            questions_detected=0,
            decision_category="probe",
            is_off_topic=False,
        ),
        reactions=reactions,
        should_commit_decision=False,
    )
