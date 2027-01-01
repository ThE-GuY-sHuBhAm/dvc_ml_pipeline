"""Deterministic text-v2 normalization of one raw review at a time."""

import re
import string
import unicodedata
from html.parser import HTMLParser

from .resources import get_resources
from .version import PREPROCESSING_VERSION

__all__ = ["PREPROCESSING_VERSION", "normalize_text"]

# These words survive stopword filtering regardless of the review's polarity.
_PROTECTED = frozenset({
    "no", "not", "nor", "never", "none", "neither", "without",
    "cannot", "will", "would", "could", "should",
    "only", "just", "merely", "but",
})

_APOSTROPHES = str.maketrans({char: "'" for char in "\u2018\u2019\u02bc\uff07"})
_URL = re.compile(r"""\b(?:https?://|www\.)[^\s<>()\[\]{}"'“”]+""")
# In "can not only ... but ...", not introduces a contrast.
_CAN_NOT = re.compile(r"\bcan\s+not\b(?!\s+(?:only|just|merely)\b)")
_NEGATIVES = {
    "can't": "cannot",
    "won't": "will not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "mightn't": "might not",
    "mustn't": "must not",
    "needn't": "need not",
    "shan't": "shall not",
}
_NEGATIVE_FORM = re.compile(r"\b(?:" + "|".join(map(re.escape, _NEGATIVES)) + r")\b")


class _ReviewHTML(HTMLParser):
    """Collect visible text, decoding entities without joining across tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.hidden = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden = False

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def _tokens(text: str) -> list[str]:
    """Decode markup before processing apostrophes, URLs or numeric entities."""
    if "<" in text or "&" in text:
        parser = _ReviewHTML()
        parser.feed(text)
        parser.close()
        text = " ".join(parser.parts)

    text = unicodedata.normalize("NFC", text.lower()).translate(_APOSTROPHES)
    text = _URL.sub(" ", text)

    # Digits and underscores count as word characters in regex boundaries.
    # Separate them first so even "can't2wait" retains its negation.
    text = "".join(" " if c.isdigit() or c == "_" else c for c in text)
    text = _CAN_NOT.sub("cannot", text)
    text = _NEGATIVE_FORM.sub(lambda match: _NEGATIVES[match[0]], text)

    # Split after expansion. Unresolved apostrophes (including 's and 'd)
    # delimit words without guessing their grammatical role. Keep accents.
    return "".join(
        " " if c in string.punctuation or unicodedata.category(c).startswith("P") else c
        for c in text
    ).split()


def normalize_text(text: str) -> str:
    """Normalize a raw review without inferring sentiment.

    Extract text, lowercase and canonicalize, remove links, separate digits,
    expand negatives, split on punctuation, filter stopwords, then apply
    WordNet noun lemmatization in the original token order. Empty text is
    valid. Missing values and all other non-strings raise TypeError.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected a review string, got {type(text).__name__}")

    tokens = _tokens(text)
    if not tokens:
        return ""

    resources = get_resources()
    return " ".join(
        resources.lemmatize(token)
        for token in tokens
        if token in _PROTECTED or token not in resources.stopwords
    )
