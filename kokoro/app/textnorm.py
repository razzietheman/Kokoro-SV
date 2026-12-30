"""Swedish text preparation that runs before kokoro-sv spells out the digits."""
from __future__ import annotations

import re

_ORDINALS = (
    "första andra tredje fjärde femte sjätte sjunde åttonde nionde tionde elfte "
    "tolfte trettonde fjortonde femtonde sextonde sjuttonde artonde nittonde "
    "tjugonde tjugoförsta tjugoandra tjugotredje tjugofjärde tjugofemte "
    "tjugosjätte tjugosjunde tjugoåttonde tjugonionde trettionde trettioförsta"
).split()

_ABBREVIATIONS = {
    "t.ex.": "till exempel",
    "bl.a.": "bland annat",
    "d.v.s.": "det vill säga",
    "dvs.": "det vill säga",
    "o.s.v.": "och så vidare",
    "osv.": "och så vidare",
    "m.m.": "med mera",
    "ca.": "cirka",
    "kl.": "klockan",
}
_ABBREVIATION = re.compile(
    r"(?<!\w)(" + "|".join(map(re.escape, _ABBREVIATIONS)) + r")", re.I
)
# Sentence boundary that does not split after an abbreviation.
SENTENCE_END = re.compile(
    r"(?<=[.!?;:])"
    + "".join(rf"(?<!\b{re.escape(a)})" for a in _ABBREVIATIONS)
    + r"\s+",
    re.I,
)

_DATE = re.compile(
    r"\b(3[01]|[12]\d|0?[1-9])(?::?[ae])?(?=\s+(?:januari|februari|mars|april|maj|"
    r"juni|juli|augusti|september|oktober|november|december)\b)",
    re.I,
)
_TIME = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")


def _time(match: re.Match[str]) -> str:
    hour, minute = int(match[1]), int(match[2])
    if not minute:
        return str(hour)
    return f"{hour} noll {minute}" if minute < 10 else f"{hour} {minute}"


def parse_pronunciations(entries: object) -> list[tuple[str, str]]:
    """Turn ["word=spoken", ...] into pairs, longest word first."""
    pairs = []
    for entry in entries if isinstance(entries, list) else []:
        word, sep, spoken = str(entry).partition("=")
        if sep and word.strip() and spoken.strip():
            pairs.append((word.strip(), spoken.strip()))
    return sorted(pairs, key=lambda pair: -len(pair[0]))


def normalize(text: str, pronunciations: list[tuple[str, str]] | None = None) -> str:
    for word, spoken in pronunciations or []:
        text = re.sub(
            rf"(?<!\w){re.escape(word)}(?!\w)", lambda _m: spoken, text, flags=re.I
        )
    text = _ABBREVIATION.sub(lambda m: _ABBREVIATIONS[m[1].lower()], text)
    text = _DATE.sub(lambda m: _ORDINALS[int(m[1]) - 1], text)
    text = _TIME.sub(_time, text)
    text = re.sub(r"(?<![\w,.])[-−](?=\d)", "minus ", text)
    text = re.sub(r"(?<=\d)\s*%", " procent", text)
    text = re.sub(r"(?<=\d)\s*°C?(?!\w)", " grader", text)
    text = re.sub(r"(?<=\d)\s*m/s\b", " meter per sekund", text)
    text = re.sub(r"(?<=\d)\s*mm\b", " millimeter", text)
    text = re.sub(r"(?<=\d)\s*km\b", " kilometer", text)
    return text
