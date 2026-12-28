"""Two aids for a small model, as prompt builders: a provider reference (lookup) and a second try after an error.

Nothing here sees a task's policy or reference answer, and only init, validate and plan errors reach a prompt.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from iac_writer.check import INFRASTRUCTURE, STAGES, extract_hcl

BUDGET, MIN_BUDGET, MAX_BUDGET = 4000, 300, 100_000
TOP, MAX_TOP = 5, 20
ANSWER_CHARS, ERROR_CHARS = 6000, 1200
RETRY_STAGES = ("init", "validate", "plan")  # never "policy": that is the exam's marking
NEIGHBOURS, NAME_WEIGHT = 10, 0.3  # tuned on the dev split of the training data
_WORD = re.compile(r"[a-z0-9]+")
_USED = re.compile(r'^\s*(resource|data)\s+"(aws_\w+)"', re.MULTILINE)
_TARGET = re.compile(r'^\s*resource\s+"(aws_\w+)"', re.MULTILINE)
_NAMED = re.compile(r"\baws_[a-z0-9_]+")


# ---- schema


def _type(t) -> str:
    if isinstance(t, str):
        return t
    kind, inner = t[0], t[1]
    if kind == "object":
        text = "object({" + ", ".join(f"{k}={_type(v)}" for k, v in inner.items()) + "})"
        return text if len(text) <= 120 else "object({" + ", ".join(inner) + "})"
    if kind == "tuple":
        return "tuple"
    return f"{kind}({_type(inner)})"


def _node(block: dict) -> dict:
    """Only what a configuration may set: computed-only and deprecated optional entries are dropped."""
    node = {"r": [], "o": [], "b": {}}
    for name, a in sorted(block.get("attributes", {}).items()):
        if not (a.get("required") or a.get("optional")) or name in ("id", "tags_all"):
            continue
        if a.get("deprecated") and not a.get("required"):
            continue
        if "nested_type" in a:
            mode = a["nested_type"].get("nesting_mode", "single")
            kind = "object" if mode == "single" else f"{mode}(object)"
            inner = _node(a["nested_type"])
            keys = [n for n, _ in inner["r"]] + [f"{n}?" for n, _ in inner["o"]]
            if len(text := ", ".join(keys)) <= 100:
                kind = kind.replace("object", "object({" + text + "})")
        else:
            kind = _type(a["type"])
        node["r" if a.get("required") else "o"].append([name, kind])
    for name, b in sorted(block.get("block_types", {}).items()):
        low, high = b.get("min_items", 0), b.get("max_items", 0)
        if name == "timeouts" or (b["block"].get("deprecated") and not low):
            continue
        inner = _node(b["block"])
        if not (inner["r"] or inner["o"] or inner["b"] or low):
            continue  # nothing in it can be set
        if b.get("nesting_mode") == "single":
            high = 1
        node["b"][name] = {"min": low, "max": high, **inner}
    return node


def compact_schema(raw: dict, version: str) -> dict:
    provider = raw["provider_schemas"]["registry.terraform.io/hashicorp/aws"]
    out = {"version": version}
    for key, source in (("resources", "resource_schemas"), ("data", "data_source_schemas")):
        out[key] = {
            name: {**_node(s["block"]), "desc": s["block"].get("description", "")}
            for name, s in sorted(provider[source].items())
        }
    return out


# ---- reference text


def words(text: str) -> list[str]:
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in _WORD.findall(text.lower())]


def _span(b: dict) -> str:
    return f"[{b['min']}..{b['max'] or 'many'}]"


def _required_lines(node: dict, depth: int) -> list[str]:
    pad = "  " * depth
    lines = [f"{pad}required: " + ", ".join(f"{n}({t})" for n, t in node["r"])] if node["r"] else []
    for name, b in node["b"].items():
        if b["min"]:
            lines += [f"{pad}block {name} {_span(b)}", *_required_lines(b, depth + 1)]
    return lines


class _Shown:
    """One block being written: its required part, then whatever optional entries fit."""

    def __init__(self, node: dict, depth: int, head: str):
        self.node, self.depth, self.head = node, depth, head
        self.optional: list[str] = []
        self.required: list[_Shown] = []
        self.extra: list[_Shown] = []
        for name, b in node["b"].items():
            if b["min"]:
                self.required.append(_Shown(b, depth + 1, f"{'  ' * depth}block {name} {_span(b)}"))

    def lines(self) -> list[str]:
        pad = "  " * self.depth
        out = [self.head]
        if self.node["r"]:
            out.append(f"{pad}required: " + ", ".join(f"{n}({t})" for n, t in self.node["r"]))
        for child in self.required:
            out += child.lines()
        if self.optional:
            out.append(f"{pad}optional: " + ", ".join(self.optional))
        for child in self.extra:
            out += child.lines()
        return out


_MORE = "  (other optional arguments not shown)"


def reference(types: Iterable[tuple[str, str]], schema: dict, query: str = "", budget: int = BUDGET) -> str:
    """The reference for (kind, type) pairs, most important first, never longer than `budget` characters.

    Every type shown has all its required arguments and blocks; a type that does not fit is reported as missing.
    Optional entries whose names appear in `query` are added first, one per type in turn.
    """
    if not MIN_BUDGET <= budget <= MAX_BUDGET:
        raise ValueError(f"budget must be {MIN_BUDGET} to {MAX_BUDGET} characters, got {budget}")
    types = list(dict.fromkeys(types))
    if not types:
        return ""
    wanted = set(words(query))
    header = f"AWS provider {schema['version']} reference. name(type); block [min..max] = how often it may appear."
    reserve = len("\nINCOMPLETE: 000000 types not shown, including their required arguments.")
    used = len(header) + reserve
    shown: list[_Shown] = []
    missing: list[str] = []
    queues: list[list] = []
    order = 0

    def push(queue: list, owner: _Shown) -> None:
        nonlocal order
        entries = [(n, t, None) for n, t in owner.node["o"]]
        entries += [(n, None, b) for n, b in owner.node["b"].items() if not b["min"]]
        for name, kind, block in entries:
            order += 1
            score = -len(wanted & set(words(name)))
            heapq.heappush(queue, (score, owner.depth, order, owner, name, kind, block))
        for child in owner.required:
            push(queue, child)

    for kind, name in types:
        node = schema["resources" if kind == "resource" else "data"].get(name)
        if node is None:
            item = _Shown({"r": [], "o": [], "b": {}}, 1, f'{kind} "{name}": does not exist in this provider')
        else:
            item = _Shown(node, 1, f'{kind} "{name}"')
        queue: list = []
        push(queue, item)
        cost = len("\n".join(item.lines())) + 1 + (len(_MORE) + 1 if queue else 0)
        if used + cost > budget:
            missing.append(name)
            continue
        used += cost
        shown.append(item)
        queues.append(queue)

    active = list(queues)
    while active:
        for queue in list(active):
            while queue:
                *_, owner, name, kind, block = heapq.heappop(queue)
                if block is None:
                    text = f"{name}({kind})"
                    cost = len(text) + (2 if owner.optional else 2 * owner.depth + len("optional: ") + 1)
                    if used + cost > budget:
                        continue
                    owner.optional.append(text)
                else:
                    child = _Shown(block, owner.depth + 1, f"{'  ' * owner.depth}block {name} {_span(block)}")
                    cost = len("\n".join(child.lines())) + 1
                    if used + cost > budget:
                        continue
                    owner.extra.append(child)
                    push(queue, child)
                used += cost
                break
            if not queue:
                active.remove(queue)

    def complete(item: _Shown) -> bool:
        node = item.node
        return (len(item.optional) == len(node["o"])
                and len(item.extra) == sum(not b["min"] for b in node["b"].values())
                and all(complete(c) for c in item.required + item.extra))

    out = [header]
    for item in shown:
        out += item.lines()
        if not complete(item):
            out.append(_MORE)
    if missing:
        text = "INCOMPLETE: required arguments not shown for: " + ", ".join(missing)
        if len("\n".join([*out, text])) > budget:
            text = f"INCOMPLETE: {len(missing)} types not shown, including their required arguments."
        out.append(text)
    return "\n".join(out)


# ---- choosing resource types


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.2, b: float = 0.75):
        mean = sum(map(len, documents)) / max(1, len(documents)) or 1
        counts = [Counter(d) for d in documents]
        df = Counter(w for c in counts for w in c)
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, c in enumerate(counts):
            norm = k1 * (1 - b + b * len(documents[i]) / mean)
            for w, f in c.items():
                idf = math.log(1 + (len(documents) - df[w] + 0.5) / (df[w] + 0.5))
                self.postings[w].append((i, idf * f * (k1 + 1) / (f + norm)))

    def scores(self, query: list[str]) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for w in sorted(set(query)):
            for i, weight in self.postings.get(w, ()):
                out[i] += weight
        return out


class Ranker:
    """BM25 over resource names and descriptions, plus votes from the most similar training requests.

    A type the request names outright (aws_...) comes first.
    """

    def __init__(self, schema: dict, examples: list[dict], neighbours: int = NEIGHBOURS, weight: float = NAME_WEIGHT):
        self.types = sorted(schema["resources"])
        known = set(self.types)
        self.names = BM25([words(t[4:]) * 3 + words(schema["resources"][t]["desc"]) for t in self.types])
        kept = [(e["request"], sorted(set(_TARGET.findall(e["hcl"])) & known)) for e in examples]
        kept = [(r, t) for r, t in kept if t]
        self.answers = [t for _, t in kept]
        self.requests = BM25([words(r) for r, _ in kept])
        self.neighbours, self.weight = neighbours, weight

    def rank(self, request: str, top: int = TOP) -> list[str]:
        query = words(request)
        by_name = {self.types[i]: s for i, s in self.names.scores(query).items()}
        near = heapq.nsmallest(self.neighbours, self.requests.scores(query).items(), key=lambda x: (-x[1], x[0]))
        votes: dict[str, float] = defaultdict(float)
        for i, s in near:
            for t in self.answers[i]:
                votes[t] += s * s
        high_name, high_vote = max(by_name.values(), default=1), max(votes.values(), default=1)
        total = {t: self.weight * by_name.get(t, 0) / high_name + (1 - self.weight) * votes.get(t, 0) / high_vote
                 for t in by_name.keys() | votes.keys()}
        named = [t for t in dict.fromkeys(_NAMED.findall(request)) if t in set(self.types)]
        rest = sorted((t for t in total if t not in named), key=lambda t: (-total[t], t))
        return (named + rest)[:top]


def split(examples: Iterable[dict]) -> dict[str, list[dict]]:
    """Index, dev and test parts by repository, so near-copies from one repository stay together."""
    parts: dict[str, list[dict]] = {"index": [], "dev": [], "test": []}
    for e in examples:
        n = int(hashlib.sha256(e["repo"].encode()).hexdigest(), 16) % 10
        parts["test" if n < 2 else "dev" if n == 2 else "index"].append(e)
    return parts


def recall(ranker: Ranker, examples: list[dict], at: tuple[int, ...] = (3, 5, 8)) -> tuple[dict[int, float], int]:
    """Mean share of each answer's resource types found in the first k, and how many answers were counted."""
    sums, n = dict.fromkeys(at, 0.0), 0
    known = set(ranker.types)
    for e in examples:
        target = set(_TARGET.findall(e["hcl"])) & known
        if not target:
            continue
        found = ranker.rank(e["request"], max(at))
        n += 1
        for k in at:
            sums[k] += len(target & set(found[:k])) / len(target)
    return {k: s / max(1, n) for k, s in sums.items()}, n


# ---- prompts


def lookup_rows(tasks: list[dict], ranker: Ranker, schema: dict, top: int = TOP, budget: int = BUDGET) -> list[dict]:
    if not 1 <= top <= MAX_TOP:
        raise ValueError(f"top must be 1 to {MAX_TOP}, got {top}")
    rows = []
    for task in tasks:
        types = [("resource", t) for t in ranker.rank(task["prompt"], top)]
        text = reference(types, schema, task["prompt"], budget)
        note = f"\n\nThese resource types were picked automatically; not all may be needed.\n{text}" if text else ""
        rows.append({"task_id": task["task_id"], "prompt": task["prompt"].strip() + note})
    return rows


def _cut(text: str, limit: int, note: str) -> str:
    """At most `limit` characters, cut at a line end where there is one, and saying so."""
    if len(text) <= limit:
        return text
    keep = text[: limit - len(note) - 1]
    if "\n" in keep:
        keep = keep[: keep.rindex("\n")]
    return f"{keep}\n{note}"


def shorten_error(error: str, limit: int = ERROR_CHARS) -> str:
    """Each different complaint once, without warnings or Terraform's preamble."""
    parts = re.split(r"(?m)^(?=(?:Error|Warning): )", error.replace("\r\n", "\n").strip())
    seen: dict[str, str] = {}
    repeats = 0
    for part in parts:
        if not part.startswith("Error: ") or part.startswith("Error: Terraform encountered problems during init"):
            continue
        key = "\n".join(x for x in part.split("\n") if x and not re.match(r"\s|with ", x))
        if key in seen:
            repeats += 1
        else:
            seen[key] = part.strip()
    text = "\n\n".join(seen.values()) or error.strip()
    if repeats:
        text = _cut(text, limit - 40, "[error shortened]") + f"\n[{repeats} similar errors left out]"
    return _cut(text, limit, "[error shortened]")


def retry_prompt(task: str, reply: str, stage: str, error: str, schema: dict, budget: int = BUDGET) -> str:
    code = extract_hcl(reply).strip()
    used = [(kind, name) for kind, name in _USED.findall(code)]
    text = reference(used, schema, f"{task}\n{error}", budget)
    parts = [
        task.strip(),
        "Your previous configuration:\n" + _cut(code, ANSWER_CHARS, "[rest of the configuration left out]"),
        f"terraform {stage} failed on it:\n{shorten_error(error)}",
        text,
        "Write the whole corrected configuration. Output only HCL: no markdown and no explanation.",
    ]
    return "\n\n".join(p for p in parts if p)


def needs_retry(score: dict) -> bool:
    """Only a Terraform error from the code itself. A policy failure is treated exactly like a pass."""
    return (score["stage"] in RETRY_STAGES and bool(score["error"].strip())
            and not INFRASTRUCTURE.search(score["error"]))


def retry_rows(tasks: list[dict], replies: dict[str, dict], scores: dict[str, dict], schema: dict,
               budget: int = BUDGET) -> list[dict]:
    """Prompts for the answers with an error only; every other first answer stands as it is."""
    if not MIN_BUDGET <= budget <= MAX_BUDGET:
        raise ValueError(f"budget must be {MIN_BUDGET} to {MAX_BUDGET} characters, got {budget}")
    rows = []
    for task in tasks:
        task_id = task["task_id"]
        score = scores[task_id]
        if needs_retry(score):
            prompt = retry_prompt(task["prompt"], replies[task_id]["reply"], score["stage"], score["error"], schema,
                                  budget)
            rows.append({"task_id": task_id, "prompt": prompt})
    return rows


def read_scores(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing scores file: {path}")
    scores = {}
    with open(path, "rb") as f:
        for number, line in enumerate(f, 1):
            try:
                if not line.endswith(b"\n"):
                    raise ValueError("unfinished line")
                row = json.loads(line.decode("utf-8"))
                task_id = row["task_id"]
                if row["stage"] not in STAGES or not isinstance(row["error"], str):
                    raise TypeError("stage must be a known stage and error text")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name} line {number}: {exc}") from exc
            if task_id in scores:
                raise ValueError(f"{path.name} line {number}: duplicate task_id {task_id}")
            scores[task_id] = {"stage": row["stage"], "error": row["error"]}
    return scores
