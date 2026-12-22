from __future__ import annotations

_PLAIN_PUNCTUATION = str.maketrans(
    {
        "\u2018": "'",  # curly single quotes
        "\u2019": "'",
        "\u201c": '"',  # curly double quotes
        "\u201d": '"',
        "\u2010": "-",  # typographic hyphens and dashes
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
    }
)


def with_plain_punctuation(text: str) -> str:
    return " ".join(text.translate(_PLAIN_PUNCTUATION).split())
