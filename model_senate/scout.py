"""The scout: ranks the models that could sit, by what others have found out about them.

Four public rankings are read when the first senate is seated, and again at every midterm:

* Arena (arena.ai): people compare two anonymous answers. Its organisation publishes the table on Hugging Face.
* Epoch AI (epoch.ai/eci): its Capabilities Index puts the results of more than fifty benchmarks on one scale.
* OpenRouter (openrouter.ai/rankings): how many tokens a model handled in the last week. That is use, not quality, so
  it counts half as much.
* METR (metr.org/time-horizons): how long a task can be that the model still completes half of the time.

From every ranking that knows a model it gets a share between 0 and 1: how much of that ranking stands behind it. Its
score is the weighted mean of these shares and of one neutral vote of 0.5. So a good place in one ranking proves less
than good places in two, and a new model that no ranking knows yet stands in the middle, not at the end.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import re
import urllib.parse
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Callable, Mapping, Sequence

from .threads import side_by_side

Get = Callable[[str], bytes]

TITLES = {"arena": "Arena", "epoch": "Epoch AI", "openrouter": "OpenRouter", "metr": "METR"}
CREDITS = {"Arena": "arena.ai, data set lmarena-ai/leaderboard-dataset, CC BY 4.0",
           "Epoch AI": "Epoch Capabilities Index, epoch.ai/eci, CC BY 4.0",
           "OpenRouter": "openrouter.ai/rankings, tokens of the last week",
           "METR": "metr.org/time-horizons, CC BY 4.0"}
NEUTRAL, NEUTRAL_WEIGHT = 0.5, 1.0

ARENA = "https://datasets-server.huggingface.co/rows"
EPOCH = "https://epoch.ai/data/eci_scores.csv"
OPENROUTER = "https://openrouter.ai/api/v1/models?sort=top-weekly"
METR = "https://metr.org/assets/benchmark_results_1_1.yaml"
PAGE, PAGES_AT_ONCE = 100, 5  # Hugging Face returns at most 100 rows

SIZE = re.compile(r"a?\d+(\.\d+)?[bt]")
DATE = re.compile(r"\d{4}|\d{6}|\d{8}")
# Words that name a variant or a setting, and not another model.
VARIANTS = frozenset("instruct it chat preview exp free latest thinking reasoning contributor inspect nvfp4".split())


# -------------------------------------------------------------------- names


def words(name: str) -> list[str]:
    """The words of a model's name. ``z-ai/glm-5.3:free`` and "GLM-5.3 (Max)" are both glm and 5.3."""
    slug = name.lower().split(": ")[-1].split("/")[-1].split("@")[0].split(":")[0]
    slug = re.sub(r"\(.*?\)", " ", slug).removesuffix("-v1")  # nova-lite-v1 is Nova Lite
    slug = re.sub(r"(?<=\w)\+(?!\w)", " plus", slug)  # command-a-plus is Command A+, and not Command A
    slug = re.sub(r"(?<=\d)[-_](?=\d(?![\da-z]))", ".", slug)  # solar-mini-4-5 is Solar Mini 4.5
    slug = re.sub(r"(?<=[a-z])(?=\d)", " ", re.sub(r"\bv(?=\d)", " ", slug))  # so that K3, k3 and v3 are alike
    found = [word.strip(".") for word in re.split(r"[^a-z0-9.]+", slug)]
    return [word for word in found if word and word not in VARIANTS and not DATE.fullmatch(word) and word != "1.0"]


def key(name: str) -> str:
    return " ".join(words(name))


def without_sizes(name: str) -> str:
    return " ".join(word for word in key(name).replace(" a ", " a").split() if not SIZE.fullmatch(word))


# -------------------------------------------------------------------- the rankings, best model first


def arena(get: Get) -> list[str]:
    """The table that Arena itself shows first: all kinds of text, with style control. Its rows open the data set."""
    def page(start: int) -> list[dict]:
        query = urllib.parse.urlencode({"dataset": "lmarena-ai/leaderboard-dataset", "config": "text_style_control",
                                        "split": "latest", "offset": start, "length": PAGE})
        return [row["row"] for row in json.loads(get(f"{ARENA}?{query}"))["rows"]]

    rows: list[dict] = []
    while len(rows) % (PAGES_AT_ONCE * PAGE) == 0:  # Hugging Face can take seconds for each page
        starts = range(len(rows), len(rows) + PAGES_AT_ONCE * PAGE, PAGE)
        found = [row for rows_of_a_page in side_by_side([partial(page, start) for start in starts])
                 for row in rows_of_a_page]
        table = [*itertools.takewhile(lambda row: row["category"] == "overall", found)]
        rows += table
        if not table:
            break
    if [row["rank"] for row in rows] != sorted(row["rank"] for row in rows) or rows[0]["rank"] != 1:
        raise ValueError("the rows are not in the order of the ranks")
    return [row["model_name"] for row in rows]


def epoch(get: Get) -> list[str]:
    rows = csv.DictReader(io.StringIO(get(EPOCH).decode("utf-8-sig")))
    return [name for _, name in sorted(((float(row["eci"]), row["Display name"]) for row in rows), reverse=True)]


def openrouter(get: Get) -> list[str]:
    return [model["id"] for model in json.loads(get(OPENROUTER))["data"] if not model["id"].startswith("~")]


def metr(get: Get) -> list[str]:
    """METR publishes YAML, for which Python has no reader. Only two fields matter here: the names of the models, which
    are the keys below ``results``, and their 50% time horizons."""
    _, _, results = get(METR).decode().partition("\nresults:\n")
    horizon = re.compile(r"^ +p50_horizon_length:\n(?: +ci_\w+: .*\n)* +estimate: ([\d.]+)$", re.MULTILINE)
    entries = re.split(r"^  (?=[\w.-]+:$)", results, flags=re.MULTILINE)
    found = {entry.partition(":")[0]: float(match[1]) for entry in entries if (match := horizon.search(entry))}
    return sorted(found, key=found.__getitem__, reverse=True)


SOURCES: Mapping[str, Callable[[Get], list[str]]] = {
    "arena": arena, "epoch": epoch, "openrouter": openrouter, "metr": metr}


def read(source: str, get: Get) -> list[str]:
    """One ranking. Raises ValueError if it no longer looks as expected."""
    try:
        names = SOURCES[source](get)
    except (AttributeError, LookupError, TypeError, ValueError) as exc:
        raise ValueError(f"it has another format than expected ({type(exc).__name__})") from exc
    if not all(isinstance(name, str) for name in names) or len(names) < 10:
        raise ValueError(f"it lists only {len(names)} models")
    return names


# -------------------------------------------------------------------- what they say about a model


@dataclass(frozen=True)
class Ranking:
    """One ranking, prepared for looking up models by any form of their name."""

    names: Sequence[str]

    @cached_property
    def places(self) -> dict[str, int]:
        """Name -> place. Variants of one model share the best place."""
        found: dict[str, int] = {}
        for name in self.names:
            found.setdefault(key(name), len(found) + 1)
        return found

    @cached_property
    def sizeless(self) -> dict[str, set[str]]:
        found: dict[str, set[str]] = {}
        for name in self.names:
            found.setdefault(without_sizes(name), set()).add(key(name))
        return found

    def place(self, name: str) -> int | None:
        """The model's place, by its own name or with its lab's in front, as in "Tencent Hy4" for ``tencent/hy4``."""
        return self._place(name) or self._place(name.replace("/", " ", 1))

    def _place(self, name: str) -> int | None:
        """If only one side gives the model's size, as in ``nemotron-3.5-super-vl`` and "Nemotron 3.5 Super VL 120B
        A12B", the name without it decides, unless it fits models of several sizes."""
        mine, bare = key(name), without_sizes(name)
        if mine in self.places:
            return self.places[mine]
        fitting = self.sizeless.get(bare, set())
        if len(fitting) == 1 and bare and (mine == bare or fitting == {bare}):
            return self.places[next(iter(fitting))]
        return None


@dataclass(frozen=True)
class Standing:
    """What the rankings say about one model."""

    score: float = NEUTRAL
    places: tuple[tuple[str, int, int], ...] = ()  # ranking, place, number of models
    asked: int = 0  # how many rankings were asked

    def __str__(self) -> str:
        return ", ".join(f"{TITLES[source]} {place} of {total}" for source, place, total in self.places) or (
            "in no ranking yet" if self.asked else "")


class Scout:
    def __init__(self, rankings: Mapping[str, Sequence[str]], weights: Mapping[str, float]):
        self._rankings = {source: Ranking(names) for source, names in rankings.items() if names}
        self._weights = weights

    def standing(self, name: str) -> Standing:
        places = tuple((source, place, len(ranking.places)) for source, ranking in self._rankings.items()
                       if (place := ranking.place(name)))
        votes = [(NEUTRAL, NEUTRAL_WEIGHT), *((1 - (place - 1) / total, self._weights[source])
                                              for source, place, total in places)]
        return Standing(sum(share * weight for share, weight in votes) / sum(weight for _, weight in votes), places,
                        len(self._rankings))

    def knows(self, name: str) -> bool:
        """Whether people rank this model as a chat model."""
        return "arena" in self._rankings and self._rankings["arena"].place(name) is not None
