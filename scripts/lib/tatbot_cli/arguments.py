"""One declaration for argparse, machine schema, and completion (stdlib only)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


def decimal_token(value: float) -> str:
    """Format a float so argparse accepts small negative values as operands rather than unknown flags."""
    text = str(value)
    if value < 0 and "e" in text:
        return format(Decimal(text), "f")
    return text


def nonblank(value: str) -> str:
    """An explicitly supplied limit or placement cannot fall back to the default."""
    if not value.strip():
        raise argparse.ArgumentTypeError("a nonblank value is required")
    return value


nonblank.value_type = str


def positive_count(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("count must be at least 1")
    return count


positive_count.value_type = int
positive_count.bounds = (1, None)


@dataclass
class Argument:
    names: tuple[str, ...]
    options: dict[str, Any]
    group: int | None = None

    def schema(self) -> dict:
        # Let argparse supply its documented action defaults and destination
        # rules, using exactly this definition; never serialize callable reprs.
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        action = parser.add_argument(*self.names, **self.options)
        convert = self.options.get("type", str)
        value_type = getattr(convert, "value_type", convert)
        positional = not bool(action.option_strings)
        return {
            "name": action.dest, "option_strings": action.option_strings,
            "positional": positional, "nargs": action.nargs,
            "type": "bool" if self.options.get("action") in ("store_true", "store_false") else getattr(value_type, "__name__", "string"),
            "default": action.default, "const": action.const,
            "choices": list(action.choices) if action.choices is not None else None,
            "range": list(convert.bounds) if hasattr(convert, "bounds") else None,
            "exclusive_bounds": list(getattr(convert, "exclusive_bounds", (False, False))) if hasattr(convert, "bounds") else None,
            # CPython <=3.12.12 marked positional nargs='*' without default as required=True;
            # 3.12.13+ and 3.14+ mark it False. Normalize across Python versions.
            "required": bool(action.required) and not (positional and action.nargs in ("?", "*")),
            "conflict_group": self.group,
            "action": self.options.get("action", "store"), "help": action.help,
        }


class _Group:
    def __init__(self, owner, index):
        self.owner, self.index = owner, index

    def add_argument(self, *names, **options):
        arg = Argument(names, options, self.index)
        self.owner.arguments.append(arg)
        return arg


@dataclass
class Arguments:
    """Recorder for existing declarative argument builders; no parsing here."""

    arguments: list[Argument] = field(default_factory=list)
    groups: list[dict] = field(default_factory=list)
    description: str | None = None

    @classmethod
    def capture(cls, builder):
        out = cls()
        if builder:
            builder(out)
        return out

    def add_argument(self, *names, **options):
        arg = Argument(names, options)
        self.arguments.append(arg)
        return arg

    def add_mutually_exclusive_group(self, **options):
        index = len(self.groups)
        self.groups.append(options)
        return _Group(self, index)

    def install(self, parser):
        groups = [parser.add_mutually_exclusive_group(**opts) for opts in self.groups]
        for arg in self.arguments:
            owner = parser if arg.group is None else groups[arg.group]
            owner.add_argument(*arg.names, **arg.options)
        if self.description:
            parser.description = (parser.description or "") + self.description

    def schema(self):
        return [arg.schema() for arg in self.arguments]
