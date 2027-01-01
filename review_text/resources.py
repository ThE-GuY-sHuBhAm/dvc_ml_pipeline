"""Local English resources for text-v2.

Provision once, outside training and request handling. From a trusted copy of
https://github.com/nltk/nltk_data/tree/gh-pages/packages/corpora verify the
following SHA-256 digests before placing the two archives under a private
NLTK_DATA/corpora directory. The original extracted subdirectories also work.

stopwords.zip  48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b
wordnet.zip    cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59

Set NLTK_DATA to the absolute parent of corpora before starting Python. Run
python -B -c "from review_text.resources import get_resources; get_resources()"
as an offline readiness check. The first call also works lazily. Use a fresh
process to change corpora. English noun lemmatization does not use OMW.
"""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
from threading import Lock
from typing import Callable, NamedTuple
from zipfile import BadZipFile
import zlib


class ResourceError(RuntimeError):
    """The local environment cannot provide the approved NLP resources."""


class EnglishResources(NamedTuple):
    stopwords: frozenset[str]
    lemmatize: Callable[[str], str]


# Check the member bytes, independent of archive compression and layout.
_ENGLISH_SHA256 = "f6d005956f407dbc6ea32e5ff0c7e8e6f71488d3239b9023efdc7fc139d6375b"
_WORDNET_FILES = (
    "adj.exc", "adv.exc", "cntlist.rev", "data.adj", "data.adv", "data.noun",
    "data.verb", "index.adj", "index.adv", "index.noun", "index.sense",
    "index.verb", "lexnames", "noun.exc", "verb.exc",
)
# SHA-256 of the concatenated binary SHA-256 digests in the order above.
_WORDNET_SHA256 = "b492308c3199a57fd8fb97c29e3481c26c9fe14a3a1f9ce65aebb7bac9b97b90"
_LOAD_LOCK = Lock()


def _configured_paths(defaults: list[str]) -> list[str]:
    """An explicit NLTK_DATA must never fall back to another installation."""
    setting = os.environ.get("NLTK_DATA")
    if setting is None:
        return defaults.copy()
    paths = [os.path.expanduser(p) for p in setting.split(os.pathsep)]
    for path in paths:
        if not Path(path).is_absolute() or path.startswith(("//", "\\\\")):
            raise ResourceError("NLTK_DATA must contain absolute local directories.")
    return paths


def _member_digest(root, member: str) -> bytes:
    with root.join(member).open() as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.digest()


def _verify_corpus(name: str):
    from nltk.data import find

    # The trailing slash also resolves directories inside corpus ZIP files.
    root = find(f"corpora/{name}/")
    if name == "stopwords":
        valid = _member_digest(root, "english").hex() == _ENGLISH_SHA256
    else:
        digest = hashlib.sha256()
        for member in _WORDNET_FILES:
            digest.update(_member_digest(root, member))
        valid = digest.hexdigest() == _WORDNET_SHA256
    if not valid:
        raise ValueError(f"Unexpected {name} content for text-v2")
    return root


@lru_cache(maxsize=1)
def get_resources() -> EnglishResources:
    """Initialize explicitly or on demand. Only successful results are cached."""
    try:
        from nltk import data
        from nltk.corpus import stopwords, wordnet
        from nltk.stem import WordNetLemmatizer
    except ImportError as exc:
        raise ResourceError("Use the project environment with NLTK installed.") from exc

    # NLTK resolves its process-wide lazy readers via data.path. Keep that
    # lookup confined to the configured roots and do not change other clients'
    # search paths after initialization.
    with _LOAD_LOCK:
        original = data.path[:]
        data.path[:] = _configured_paths(original)
        name = "stopwords"
        try:
            for name, reader in (("stopwords", stopwords), ("wordnet", wordnet)):
                root = _verify_corpus(name)
                reader.ensure_loaded()
                if str(reader.root) != str(root):
                    raise ResourceError(
                        f"NLTK already loaded {name} from another root. "
                        "Restart with the intended NLTK_DATA."
                    )
                if name == "stopwords":
                    english = frozenset(stopwords.words("english"))
        except (LookupError, OSError, ValueError, EOFError, BadZipFile, zlib.error) as exc:
            raise ResourceError(
                f"Missing, unreadable or unverified NLTK corpus '{name}'. "
                f"Check the approved corpora/{name}/ or corpora/{name}.zip "
                "under NLTK_DATA and retry."
            ) from exc
        finally:
            data.path[:] = original

    return EnglishResources(english, WordNetLemmatizer().lemmatize)
