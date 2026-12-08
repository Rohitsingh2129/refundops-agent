"""Agent skills with progressive disclosure (course 3.3).

A skill is a folder under skills/ with a SKILL.md: a name and a one line description up top, then the
procedure. Only names and descriptions go in the agent's prompt. The procedure is read when the agent
asks for it with load_skill, so a ticket that doesn't need it never carries it.
"""
import os
from functools import cache
from pathlib import Path

from app import config

# pointing this at an empty folder runs the agent with no skills, that's how the eval compares the two
SKILLS_DIR = Path(os.getenv("SKILLS_DIR", config.ROOT / "skills"))


def _split(text: str) -> tuple[dict[str, str], str]:
    # the bit between the two --- lines is plain "key: value", no need for a yaml library
    _, head, body = text.split("---", 2)
    meta = dict(line.split(":", 1) for line in head.strip().splitlines())
    return {k.strip(): v.strip() for k, v in meta.items()}, body.strip()


@cache
def _skills() -> dict[str, tuple[str, str]]:
    found = {}
    for path in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        meta, body = _split(path.read_text(encoding="utf-8"))
        found[meta["name"]] = (meta["description"], body)
    return found


def catalog() -> str:
    return "\n".join(f"- {name}: {desc}" for name, (desc, _) in _skills().items())


def load(name: str) -> str | None:
    # looked up by exact name in what we found at startup, so a name can't point at some other file
    skill = _skills().get(name)
    return skill[1] if skill else None


def names() -> list[str]:
    return list(_skills())
