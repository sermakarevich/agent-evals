from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class KBArticle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    topic: str = Field(min_length=1)
    content: str = Field(min_length=1)


@dataclass(frozen=True)
class KBData:
    articles: dict[str, str]


def load_kb_data(data_dir: Path = DEFAULT_DATA_DIR) -> KBData:
    raw = json.loads((data_dir / "kb.json").read_text(encoding="utf-8"))
    return KBData(articles={k.lower(): v for k, v in raw.items()})


def with_articles(kb: KBData, articles: list[KBArticle]) -> KBData:
    extra = {article.topic.strip().lower(): article.content for article in articles}
    return replace(kb, articles={**kb.articles, **extra})
