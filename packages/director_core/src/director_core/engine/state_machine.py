"""Deterministic state machine for scene pacing, deflections, commits, and endings."""

from __future__ import annotations

from ..schemas import (
    DecisionOption,
    EndingSpec,
    GameState,
    GuardrailPolicy,
    HistoryEntry,
    RawAITurnOutput,
    RelationshipState,
    SceneSpec,
    StoryDefinition,
    TurnResult,
    TurnStatus,
    UsageMetadata,
)


def init_game_state(story: StoryDefinition) -> GameState:
    """Create a fresh GameState initialized from StoryDefinition."""
    relationships = {
        char_id: RelationshipState(current_mood=char.initial_mood)
        for char_id, char in story.characters.items()
    }
    return GameState(
        story_id=story.story_id,
        current_scene_id=story.opening_scene_id,
        player_profile=dict(story.initial_traits),
        relationships=relationships,
        story_flags=dict(story.initial_flags),
        unlocked_information=list(story.initial_information),
    )


def resolve_ending(story: StoryDefinition, state: GameState) -> EndingSpec | None:
    """Return the highest-priority EndingSpec whose predicates match GameState."""
    ordered = sorted(story.endings.values(), key=lambda e: e.priority, reverse=True)
    for ending in ordered:
        if any(state.story_flags.get(k) != v for k, v in ending.required_flags.items()):
            continue
        if any(
            (state.relationships.get(cid) or RelationshipState()).likeability < req
            for cid, req in ending.min_likeability.items()
        ):
            continue
        if any(
            (state.relationships.get(cid) or RelationshipState()).trust < req
            for cid, req in ending.min_trust.items()
        ):
            continue
        if any(state.player_profile.get(k, 0) < req for k, req in ending.min_traits.items()):
            continue
        return ending
    return None


def _apply_decision(
    decision: DecisionOption,
    story: StoryDefinition,
    next_state: GameState,
) -> tuple[str | None, str | None]:
    next_state.completed_decisions.append(decision.id)
    next_state.story_flags.update(decision.flag_effects)
    for info in decision.unlock_information:
        if info not in next_state.unlocked_information:
            next_state.unlocked_information.append(info)

    if decision.ends_story or decision.next_scene_id is None:
        ending = resolve_ending(story, next_state)
        next_state.ended = True
        next_state.ending_id = ending.id if ending else None
        return None, next_state.ending_id

    next_state.current_scene_id = decision.next_scene_id
    return decision.next_scene_id, None


def apply_turn_to_state(
    story: StoryDefinition,
    scene: SceneSpec,
    state: GameState,
    policy: GuardrailPolicy,
    raw: RawAITurnOutput,
    player_input: str,
    usage: UsageMetadata,
    *,
    used_fallback: bool = False,
    warnings: list[str] | None = None,
    history_window: int = 8,
) -> tuple[TurnResult, GameState, DecisionOption | None]:
    """Apply validated AI deltas and resolve probe/deflect/commit/ending transition."""
    next_state = state.model_copy(deep=True)
    turn_warnings = list(warnings or [])

    # Apply trait deltas
    for trait, delta in raw.proposed_trait_deltas.items():
        next_state.player_profile[trait] = next_state.player_profile.get(trait, 0) + delta

    # Apply relationship deltas & mood shifts
    for char_id, rel_delta in raw.proposed_relationship_deltas.items():
        rel = next_state.relationships.setdefault(char_id, RelationshipState())
        rel.likeability += rel_delta.likeability
        rel.trust += rel_delta.trust

    for reaction in raw.reactions:
        if reaction.mood_shift and reaction.speaker_id in next_state.relationships:
            next_state.relationships[reaction.speaker_id].current_mood = reaction.mood_shift

    # Apply unscripted flags only if allowed
    if policy.allow_unscripted_events and raw.proposed_unscripted_flags:
        next_state.story_flags.update(raw.proposed_unscripted_flags)

    decision_map = {d.id: d for d in scene.allowed_decisions}
    committed_decision: DecisionOption | None = None
    next_scene_id: str | None = scene.id
    ending_id: str | None = None
    turn_status: TurnStatus = "probe"

    # Determine status & transitions (system/provider fallbacks never advance or penalize)
    if used_fallback:
        turn_status = "deflect"

    elif raw.analysis.is_off_topic and not raw.should_commit_decision:
        count = next_state.scene_deflection_counts.get(scene.id, 0) + 1
        next_state.scene_deflection_counts[scene.id] = count
        turn_status = "deflect"

        if policy.max_deflections is not None and count >= policy.max_deflections:
            if policy.on_max_deflections == "force_choice":
                turn_status = "force_choice"
            elif policy.on_max_deflections == "auto_fallback" and scene.default_decision_id:
                committed_decision = decision_map.get(scene.default_decision_id)
                if committed_decision is not None:
                    turn_status = "commit"
                    next_scene_id, ending_id = _apply_decision(committed_decision, story, next_state)
            else:
                turn_warnings.append("Max deflections reached; NPC is nudging player to decide.")

    elif raw.should_commit_decision:
        committed_decision = decision_map.get(raw.analysis.decision_category)
        if committed_decision is not None:
            turn_status = "commit"
            next_scene_id, ending_id = _apply_decision(committed_decision, story, next_state)
        elif not policy.restrict_decision_categories:
            # Unrestricted / open-ended commit without predefined decision option
            turn_status = "commit"
            next_state.completed_decisions.append(raw.analysis.decision_category)
        else:
            turn_warnings.append("Commit requested without matching allowed decision; treating as probe.")
            probes = next_state.scene_probe_counts.get(scene.id, 0) + 1
            next_state.scene_probe_counts[scene.id] = probes

    else:
        probes = next_state.scene_probe_counts.get(scene.id, 0) + 1
        next_state.scene_probe_counts[scene.id] = probes
        if policy.max_probes_per_scene is not None and probes >= policy.max_probes_per_scene:
            turn_status = "force_choice"
            turn_warnings.append("Max probes reached for scene; prompt player to decide.")

    if next_state.ended:
        turn_status = "ended"

    # Append compact turn history
    next_state.recent_history.append(
        HistoryEntry(
            scene_id=scene.id,
            player_input=player_input[: policy.max_input_chars],
            reactions=[
                {"speaker_id": r.speaker_id, "dialogue": r.dialogue, "expression": r.expression}
                for r in raw.reactions
            ],
            turn_status=turn_status,
            decision_id=committed_decision.id if committed_decision else None,
        )
    )
    max_keep = max(history_window * 2, 16)
    if len(next_state.recent_history) > max_keep:
        next_state.recent_history = next_state.recent_history[-max_keep:]

    result = TurnResult(
        turn_status=turn_status,
        reactions=raw.reactions,
        analysis=raw.analysis,
        applied_trait_deltas=raw.proposed_trait_deltas,
        applied_relationship_deltas=raw.proposed_relationship_deltas,
        next_scene_id=next_scene_id,
        ending_id=ending_id,
        used_fallback=used_fallback,
        warnings=turn_warnings,
        usage=usage,
    )
    return result, next_state, committed_decision
