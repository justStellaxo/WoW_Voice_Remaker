"""English dialect spellings that occur in quest texts, such as "ye", "mon" or "'tis".

Scripts keep the author's spelling. These tables only help to compare what a recognizer
wrote down, and to notice when a text model adds dialect that the source does not contain.
"""

from __future__ import annotations

import re
from collections import Counter

# Spelling in a script, and how a recognizer may write the same sound.
_SPELLINGS: dict[str, frozenset[str]] = {
    spelling: frozenset(heard.split()) for spelling, heard in {
        "ye": "you yee ya yeah", "ya": "you yeah yah ye", "yer": "your you're",
        "yerself": "yourself", "yez": "yous", "mon": "man", "aye": "i eye ay",
        "da": "the", "dat": "that", "dis": "this", "dem": "them", "dey": "they",
        "dere": "there", "den": "then", "de": "the", "wit": "with", "em": "them",
        "ol": "old", "th": "the", "o": "of", "an": "and", "nae": "no nay", "wee": "we",
        "ken": "can", "dinnae": "don't", "cannae": "can't cannot", "didnae": "didn't",
        "arr": "are ar argh",
    }.items()
}
_CONTRACTIONS = {
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "gimme": "give me",
    "lemme": "let me", "outta": "out of", "kinda": "kind of", "dunno": "don't know",
    "tis": "it is", "twas": "it was",
}
# Also ordinary English or name parts, so they prove nothing about added dialect.
_AMBIGUOUS = frozenset({"den", "de", "o", "an", "wee", "ken", "th", "em"})
_WORD_RE = re.compile(r"\w+(?:'\w+)*")


def expand_contractions(words: list[str]) -> list[str]:
    """Spell out contractions that a recognizer may write either way."""
    return [part for word in words for part in _CONTRACTIONS.get(word, word).split()]


def same_spoken_word(script: str, heard: str) -> bool:
    """Compare a scripted lowercase word with a heard one, allowing for dialect spelling."""
    if script == heard or heard in _SPELLINGS.get(script, ()):
        return True
    # A strong accent can also make the recognizer write the dialect form of a plain word.
    if len(script) > 1 and script in _SPELLINGS.get(heard, ()):
        return True
    shorter, longer = sorted((script, heard), key=len)
    return len(shorter) > 3 and shorter.endswith("in") and longer == shorter + "g"


def added_dialect(before: str, after: str) -> tuple[str, ...]:
    """Return dialect spellings that occur more often in `after` than in `before`."""
    def spellings(text: str) -> Counter[str]:
        words = _WORD_RE.findall(text.casefold().replace("’", "'"))
        return Counter(
            word for word in words
            if word not in _AMBIGUOUS and (word in _SPELLINGS or word in _CONTRACTIONS)
        )

    return tuple(sorted(spellings(after) - spellings(before)))


__all__ = ["added_dialect", "expand_contractions", "same_spoken_word"]
