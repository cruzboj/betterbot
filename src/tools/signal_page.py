"""An interactive page (one HTML file, data inside) to turn signals on and off and compare them with the annotators' votes."""

import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("signal_page.html")


def signal_page(runs, votes, expressions, groups, descriptions, story, top=4):
    """The page as HTML text.
    runs: {run name: table of plain scores, one row per expression and one column per signal, NaN = no score}.
    votes: one per expression, NaN = never rated. groups: {group name: signal keys}, the order of the list on the page.
    descriptions: {signal key: {"name", "how"}}. top: the highest possible score."""
    keys = [key for group in groups.values() for key in group]

    def plain(values):
        return [None if value != value else float(value) for value in values]

    data = {"story": story, "top": top, "expressions": list(expressions), "votes": plain(votes), "groups": groups,
            "signals": {key: descriptions[key] for key in keys},
            "runs": {name: {key: plain(table[key]) for key in keys} for name, table in runs.items()}}
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", text)
