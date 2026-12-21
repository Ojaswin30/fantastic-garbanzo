"""JSON and YAML story loader with referential integrity validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .schemas import CharacterProfile, EndingSpec, SceneSpec, StoryDefinition


def _read_structured_file(path: Path) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(raw_text)
    else:
        raise ValueError(f"Unsupported story file extension '{path.suffix}' in {path}")
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping at root of {path}")
    return data


def _find_first_file(base_dir: Path, stem: str) -> Path | None:
    for ext in (".yaml", ".yml", ".json"):
        candidate = base_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def validate_story_integrity(story: StoryDefinition) -> StoryDefinition:
    """Validate internal cross-references and key/ID consistency across story objects."""
    for key, char in story.characters.items():
        if key != char.id:
            raise ValueError(f"Character key '{key}' does not match embedded id '{char.id}'.")

    for key, scene in story.scenes.items():
        if key != scene.id:
            raise ValueError(f"Scene key '{key}' does not match embedded id '{scene.id}'.")

    for key, ending in story.endings.items():
        if key != ending.id:
            raise ValueError(f"Ending key '{key}' does not match embedded id '{ending.id}'.")

    if story.opening_scene_id not in story.scenes:
        raise ValueError(f"opening_scene_id '{story.opening_scene_id}' does not exist in scenes.")

    for scene in story.scenes.values():
        for char_id in scene.participants:
            if char_id not in story.characters:
                raise ValueError(
                    f"Scene '{scene.id}' references unknown character '{char_id}'."
                )
        for option in scene.allowed_decisions:
            if option.next_scene_id is not None and option.next_scene_id not in story.scenes:
                raise ValueError(
                    f"Scene '{scene.id}' decision '{option.id}' points to unknown scene '{option.next_scene_id}'."
                )
    return story


def load_story(source: str | Path) -> StoryDefinition:
    """Load and validate a StoryDefinition from a single JSON/YAML file or directory."""
    path = Path(source)
    if path.is_file():
        data = _read_structured_file(path)
        return validate_story_integrity(StoryDefinition.model_validate(data))

    if not path.is_dir():
        raise FileNotFoundError(f"Story source not found: {path}")

    manifest_file = _find_first_file(path, "story")
    if manifest_file is None:
        raise FileNotFoundError(f"Missing story.yaml/story.yml/story.json in {path}")

    manifest = _read_structured_file(manifest_file)

    # Load optional external characters file
    if "characters" not in manifest:
        chars_file = _find_first_file(path, "characters")
        if chars_file is None:
            raise FileNotFoundError(f"Missing characters definition in {path}")
        raw_chars = _read_structured_file(chars_file)
        manifest["characters"] = raw_chars.get("characters", raw_chars)

    # Load optional external scenes/ directory or scenes file
    if "scenes" not in manifest:
        scenes_dir = path / "scenes"
        scenes_dict: dict[str, Any] = {}
        if scenes_dir.is_dir():
            for scene_file in sorted(scenes_dir.iterdir()):
                if scene_file.suffix.lower() in {".yaml", ".yml", ".json"}:
                    scene_obj = _read_structured_file(scene_file)
                    scene_id = scene_obj.get("id") or scene_file.stem
                    scenes_dict[scene_id] = scene_obj
        else:
            scenes_file = _find_first_file(path, "scenes")
            if scenes_file is None:
                raise FileNotFoundError(f"Missing scenes/ directory or scenes file in {path}")
            raw_scenes = _read_structured_file(scenes_file)
            scenes_dict = raw_scenes.get("scenes", raw_scenes)
        manifest["scenes"] = scenes_dict

    # Load optional external endings file
    if "endings" not in manifest:
        endings_file = _find_first_file(path, "endings")
        if endings_file is not None:
            raw_endings = _read_structured_file(endings_file)
            manifest["endings"] = raw_endings.get("endings", raw_endings)
        else:
            manifest["endings"] = {}

    # Normalize nested structures cleanly via Pydantic
    manifest["characters"] = {
        k: CharacterProfile.model_validate(v if "id" in v else {**v, "id": k})
        for k, v in manifest["characters"].items()
    }
    manifest["scenes"] = {
        k: SceneSpec.model_validate(v if "id" in v else {**v, "id": k})
        for k, v in manifest["scenes"].items()
    }
    manifest["endings"] = {
        k: EndingSpec.model_validate(v if "id" in v else {**v, "id": k})
        for k, v in manifest["endings"].items()
    }

    return validate_story_integrity(StoryDefinition.model_validate(manifest))
