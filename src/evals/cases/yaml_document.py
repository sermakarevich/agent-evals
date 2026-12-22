from __future__ import annotations

from pathlib import Path

import yaml
from yaml.composer import ComposerError


def _reject_repeated_keys(mapping: yaml.MappingNode) -> None:
    seen = set()
    for key, _ in mapping.value:
        name = (key.tag, str(key.value))
        if name in seen:
            raise ComposerError(None, None, f"key {key.value!r} is repeated", key.start_mark)
        seen.add(name)


class _UniqueKeyLoader(yaml.SafeLoader):  # plain YAML keeps only the last of two equal keys
    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        mapping = super().compose_mapping_node(anchor)
        _reject_repeated_keys(mapping)
        return mapping


def read_yaml(path: Path) -> object:
    try:
        return yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
