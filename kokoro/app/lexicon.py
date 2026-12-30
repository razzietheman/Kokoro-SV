"""Disk-backed G2P lexicon in SQLite, so 812k words never live in the heap."""
from __future__ import annotations

import os
import sqlite3
from functools import lru_cache
from pathlib import Path


def build(sources: list[tuple[Path, bool]], out: Path) -> None:
    """Merge (path, lowercase_keys) TSV files into `out`; later files win."""
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("create table lex(word text primary key, ipa text) without rowid")

    def rows(path: Path, lower: bool):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.rstrip("\r\n")
                if line and not line.startswith("#"):
                    word, _, ipa = line.partition("\t")
                    yield (word.lower() if lower else word), ipa

    for path, lower in sources:
        db.executemany("insert or replace into lex values (?,?)", rows(path, lower))
    db.commit()
    db.close()
    os.replace(tmp, out)


class Lexicon:
    def __init__(self, path: Path) -> None:
        self._db = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False
        )
        self.get = lru_cache(maxsize=4096)(self._get)

    def _get(self, word: str) -> str | None:
        row = self._db.execute("select ipa from lex where word=?", (word,)).fetchone()
        return row[0] if row else None
