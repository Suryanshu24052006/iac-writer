import importlib.util
import json
import re
from pathlib import Path

import pytest

pq = pytest.importorskip("pyarrow.parquet")
import pyarrow as pa

from iac_writer import assist as a

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "assist.py"
spec = importlib.util.spec_from_file_location("assist_script", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def attr(kind="string", **flags):
    return {"type": kind, **flags}


RAW = {"provider_schemas": {"registry.terraform.io/hashicorp/aws": {
    "resource_schemas": {
        "aws_s3_bucket": {"block": {
            "attributes": {
                "bucket": attr(optional=True, computed=True), "arn": attr(computed=True),
                "id": attr(optional=True, computed=True), "acl": attr(optional=True, deprecated=True),
                "tags": attr(["map", "string"], optional=True)},
            "block_types": {"timeouts": {"nesting_mode": "single", "block": {"attributes": {}}}}}},
        "aws_lambda_function": {"block": {
            "attributes": {"function_name": attr(required=True), "role": attr(required=True),
                           "handler": attr(optional=True), "memory_size": attr("number", optional=True)},
            "block_types": {
                "vpc_config": {"nesting_mode": "list", "max_items": 1, "block": {"attributes": {
                    "subnet_ids": attr(["set", "string"], required=True), "extra": attr(optional=True)}}},
                "code": {"nesting_mode": "list", "min_items": 1, "max_items": 2, "block": {
                    "attributes": {"zip": attr(required=True)}}}}}},
    },
    "data_source_schemas": {"aws_region": {"block": {"attributes": {"name": attr(optional=True)}}}},
}}}
SCHEMA = a.compact_schema(RAW, "9.9")
EXAMPLES = [
    {"request": "store files in a bucket", "hcl": 'resource "aws_s3_bucket" "b" {}', "repo": "r1"},
    {"request": "run code on events", "hcl": 'resource "aws_lambda_function" "f" {}', "repo": "r2"},
]
BOTH = [("resource", "aws_lambda_function"), ("resource", "aws_s3_bucket")]


def test_compact_schema_drops_computed_only_and_deprecated():
    bucket = SCHEMA["resources"]["aws_s3_bucket"]
    assert [n for n, _ in bucket["o"]] == ["bucket", "tags"] and not bucket["b"]
    code = SCHEMA["resources"]["aws_lambda_function"]["b"]["code"]
    assert (code["min"], code["max"], code["r"]) == (1, 2, [["zip", "string"]])


def test_long_object_types_keep_their_keys():
    kind = ["set", ["object", {f"long_key_name_{i}": "string" for i in range(8)}]]
    node = a._node({"attributes": {"ingress": attr(kind, optional=True)}})
    assert "long_key_name_7" in node["o"][0][1]


def test_reference_full():
    text = a.reference(BOTH, SCHEMA)
    for part in ("function_name(string), role(string)", "block code [1..2]", "zip(string)", "block vpc_config [0..1]",
                 "subnet_ids(set(string))", "extra(string)", "tags(map(string))"):
        assert part in text
    assert "not shown" not in text


def test_reference_budget_is_strict_and_required_is_never_cut_silently():
    big = {"version": "9", "data": {}, "resources": {
        f"aws_thing_{i}": {"r": [[f"need_{i}_{j}", "string"] for j in range(8)],
                           "o": [[f"opt_{j}", "string"] for j in range(30)], "b": {}, "desc": ""} for i in range(12)}}
    types = [("resource", t) for t in big["resources"]]
    for budget in [*range(a.MIN_BUDGET, 3000, 7), a.MAX_BUDGET]:
        text = a.reference(types, big, "", budget)
        assert len(text) <= budget
        for i in range(12):
            shown = f'resource "aws_thing_{i}"\n' in text
            if shown:
                assert all(f"need_{i}_{j}(string)" in text for j in range(8))
            else:
                assert "INCOMPLETE" in text and "required arguments" in text
        assert "opt_29" in text or "optional arguments not shown" in text or "opt_" not in text


def test_reference_limits_unknown_and_order():
    for bad in (a.MIN_BUDGET - 1, a.MAX_BUDGET + 1):
        with pytest.raises(ValueError, match="budget"):
            a.reference(BOTH, SCHEMA, "", bad)
    assert a.reference([], SCHEMA) == ""
    assert "does not exist" in a.reference([("resource", "aws_nope")], SCHEMA)
    assert 'data "aws_region"' in a.reference([("data", "aws_region")], SCHEMA)


def test_ranker_recall_and_split():
    ranker = a.Ranker(SCHEMA, EXAMPLES)
    assert ranker.rank("put files in a bucket", 1) == ["aws_s3_bucket"]
    assert ranker.rank("a bucket for an aws_lambda_function", 2)[0] == "aws_lambda_function"
    assert a.recall(ranker, EXAMPLES, (1,)) == ({1: 1.0}, 2)
    rows = [{"repo": str(i), "request": "", "hcl": ""} for i in range(200)]
    parts = a.split(rows + rows)
    assert sum(map(len, parts.values())) == 400 and all(parts.values())
    assert not {r["repo"] for r in parts["test"]} & {r["repo"] for r in parts["index"] + parts["dev"]}


def test_shorten_error():
    one = 'Error: Missing thing\n\n  on main.tf line {}, in resource "x":\n\nThe argument "y" is required.\n'
    text = a.shorten_error("Warning: old\n\nmore\n\n" + one.format(1) + "\n" + one.format(9))
    assert text.count("Missing thing") == 1 and "1 similar errors left out" in text and "Warning" not in text
    long = a.shorten_error("Error: " + "x\n" * 5000, 200)
    assert len(long) <= 200 and "[error shortened]" in long


def scored(stage, error=""):
    return {"stage": stage, "error": error}


TASK = [{"task_id": "t", "prompt": "make a bucket"}]
REPLY = {"t": {"reply": '```hcl\nresource "aws_s3_bucket" "b" {\n  nme = 1\n}\n```'}}


def test_retry_prompt_holds_task_answer_error_and_used_types():
    (row,) = a.retry_rows(TASK, REPLY, {"t": scored("validate", "Error: bad nme")}, SCHEMA)
    for part in ("make a bucket", "nme = 1", "terraform validate failed", "Error: bad nme", 'resource "aws_s3_bucket"'):
        assert part in row["prompt"]
    assert "aws_lambda" not in row["prompt"] and "```" not in row["prompt"]


@pytest.mark.parametrize("score", [
    scored("pass"), scored("policy"), scored("policy", "SECRET policy detail"), scored("plan"),
    scored("init", "timed out after 180s"),
])
def test_policy_results_and_answers_without_errors_are_left_alone(score):
    assert a.retry_rows(TASK, REPLY, {"t": score}, SCHEMA) == []


def test_long_answer_is_cut_and_says_so():
    reply = {"t": {"reply": 'resource "aws_s3_bucket" "b" {}\n' * 2000}}
    (row,) = a.retry_rows(TASK, reply, {"t": scored("plan", "Error: no")}, SCHEMA)
    assert len(row["prompt"]) < a.ANSWER_CHARS + a.BUDGET + 1000 and "left out" in row["prompt"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    ids = [f"t{i}" for i in range(186)]
    pq.write_table(pa.table({
        "task_id": ids, "prompt": ["make a bucket"] * 186,
        "reference_output": ["LEAK_REFERENCE"] * 186, "rego_policy": ["LEAK_POLICY"] * 186,
    }), tmp_path / "tasks.parquet")
    for name, folder in (("DATA", "tasks.parquet"), ("SHARDS", "shards"), ("LOCAL", "local"), ("OUT", "out")):
        monkeypatch.setattr(cli, name, tmp_path / folder)
    for folder in ("shards", "local", "out"):
        (tmp_path / folder).mkdir()
    rows = [{**e, "repo": f"r{i}"} for i, e in enumerate(EXAMPLES * 20)]
    rows = [{**r, "request": f"{r['request']} {i}"} for i, r in enumerate(rows)]
    (tmp_path / "shards" / "raw_pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "out" / "schema.json").write_text(json.dumps(SCHEMA))
    real = pq.read_table

    def guarded(path, columns=None, **kw):
        assert columns == ["task_id", "prompt"], "the policy and reference answer must not be read"
        return real(path, columns=columns, **kw)

    monkeypatch.setattr(pq, "read_table", guarded)
    return tmp_path


def save_run(root, name, stages):
    ids = [t["task_id"] for t in cli.load_tasks()]
    (root / "local" / f"replies_{name}.jsonl").write_bytes("".join(
        json.dumps({"task_id": i, "reply": 'resource "aws_s3_bucket" "b" {}\nresource "aws_lambda_function" "f" {}', "truncated": False}) + "\n" for i in ids).encode())
    (root / "local" / f"scores_{name}.jsonl").write_bytes("".join(
        json.dumps({"task_id": i, "stage": stages[n % len(stages)][0], "passed": False,
                    "error": stages[n % len(stages)][1]}) + "\n" for n, i in enumerate(ids)).encode())


def test_commands_end_to_end(world, capsys):
    assert cli.main(["lookup"]) == 0
    text = (world / "out" / "prompts_lookup.jsonl").read_text()
    assert len(text.splitlines()) == 186 and "LEAK" not in text and "aws_s3_bucket" in text
    stages = [("validate", "Error: bad"), ("policy", "SECRET"), ("pass", "")]
    for name in ("one", "two"):
        save_run(world, name, stages)
        assert cli.main(["retry", name]) == 0
    one, two = ((world / "out" / f"prompts_retry_{n}.jsonl").read_text() for n in ("one", "two"))
    assert one == two and len(one.splitlines()) == 62 and "SECRET" not in one and "LEAK" not in one
    assert "policy" not in one.lower()
    assert "62 of 186" in capsys.readouterr().out


def test_bad_input_is_reported(world, capsys):
    assert cli.main(["retry", "absent"]) == 1
    save_run(world, "cut", [("pass", "")])
    path = world / "local" / "scores_cut.jsonl"
    path.write_bytes(path.read_bytes()[:-5])
    assert cli.main(["retry", "cut"]) == 1 and "unfinished line" in capsys.readouterr().err
    (world / "out" / "schema.json").write_text("{")
    assert cli.main(["lookup"]) == 1 and "damaged" in capsys.readouterr().err
    for argv in (["retry", "../x"], ["lookup", "--top", "0"], ["lookup", "--top", str(a.MAX_TOP + 1)],
                 ["lookup", "--budget", str(a.MIN_BUDGET - 1)]):
        with pytest.raises(SystemExit):
            cli.main(argv)
    assert not re.search("Traceback", capsys.readouterr().err)
