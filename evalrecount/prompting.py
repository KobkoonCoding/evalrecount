"""What the two engines share: answers, prompt templates and the room for a prompt."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

PROMPT_ROOM = 1024


@dataclass(frozen=True)
class Completion:
    text: str
    tokens: int
    ended: bool


def _refuse(message: str):
    raise TemplateError(message)


def render_template(source: str):
    """Templates come from strangers' repositories, so they run in Jinja's sandbox.

    Hugging Face templates also mark assistant turns with a training-only tag that Jinja does not know.
    """
    source = re.sub(r"(\{%-?\s*)generation(\s*-?%\})", r"\1if true\2", source)
    source = re.sub(r"(\{%-?\s*)endgeneration(\s*-?%\})", r"\1endif\2", source)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals.update(raise_exception=_refuse, strftime_now=lambda form: datetime.now().strftime(form))
    return env.from_string(source)
