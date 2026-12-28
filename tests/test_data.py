import json

import pytest

from iac_writer import data as d

BLOCK = 'resource "aws_s3_bucket" "b" {}\n'


def words(prefix, n):
    return " ".join(f"{prefix}{i}" for i in range(n))


def code(tag="a", size=200):
    text = BLOCK + f"# {tag} "
    return text + "x" * (size - len(text))


def row(**changes):
    return {"provider_family": "aws", "input": "make a bucket", "output": code(), "repo": "o/r", "license": "mit",
            **changes}


def task(prompt="", reference_output=""):
    return {"prompt": prompt, "reference_output": reference_output}


def picked(rows, tests=(), **kwargs):
    return list(d.select(rows, list(tests), **kwargs))


def test_messages():
    assert d.messages("  a bucket \n") == [
        {"role": "system", "content": d.SYSTEM}, {"role": "user", "content": "a bucket"}]


def test_shingles_are_lowercased_runs_of_words():
    assert d.shingles("A b_1, C!", n=2) == {("a", "b_1"), ("b_1", "c")}
    assert len(d.shingles(words("w", 8))) == 1
    assert len(d.shingles(words("w", 9))) == 2


@pytest.mark.parametrize("text", ["", "!!!", "one", words("w", 7)])
def test_short_texts_have_no_runs_and_no_overlap(text):
    assert d.shingles(text) == set()
    assert d.overlap(text, d.shingles(words("w", 20))) == 0.0


def test_overlap_is_the_share_of_the_texts_own_runs():
    seen = d.shingles(words("w", 17))
    assert d.overlap(words("w", 17), seen) == 1.0
    assert d.overlap(words("w", 10), seen | d.shingles(words("z", 50))) == 1.0
    assert d.overlap(words("w", 17) + " " + words("z", 10), seen) == 0.5


@pytest.mark.parametrize("provider", ["azure", "gcp", "AWS", ""])
def test_aws_only(provider):
    assert not d.usable(row(provider_family=provider))
    assert picked([row(provider_family=provider)]) == []


@pytest.mark.parametrize(("size", "ok"), [(149, False), (150, True), (5000, True), (5001, False)])
def test_length_limits(size, ok):
    assert d.usable(row(output=code(size=size))) is ok


def test_max_chars_can_be_changed():
    assert d.usable(row(output=code(size=200)), max_chars=200)
    assert not d.usable(row(output=code(size=201)), max_chars=200)


@pytest.mark.parametrize(("first", "ok"), [
    ('resource "aws_vpc" "v" {}', True), ('  data "aws_ami" "a" {}', True),
    ('variable "v" {}', False), ('# resource "aws_vpc" "v" {}', False), ('resource "aws_vpc" {}', False),
])
def test_needs_a_resource_or_data_block(first, ok):
    assert d.usable(row(output="# head\n" + first + "\n" + "#" * 200)) is ok


def test_selected_row_shape():
    assert picked([row(output="\n" + code() + "\n\n", extra=1)]) == [
        {"request": "make a bucket", "hcl": code(), "repo": "o/r", "license": "mit"}]


def test_duplicates_ignore_whitespace_and_keep_the_first():
    spaced = code().replace(" ", "\n\t  ")
    rows = [row(repo="1"), row(repo="2"), row(repo="3", output=spaced, input="other"), row(repo="4", output=code("b"))]
    assert [r["repo"] for r in picked(rows)] == ["1", "4"]


def test_request_overlap_with_a_test_prompt():
    prompt = words("p", 20)
    rows = [row(input=prompt.upper()), row(input=words("q", 20), output=code("b"))]
    assert [r["request"] for r in picked(rows, [task("unrelated"), task(prompt=prompt)])] == [words("q", 20)]


def test_code_overlap_with_a_test_reference():
    reference = code("a " + words("c", 20), size=400)
    rows = [row(output=reference), row(output=code("b " + words("z", 20), size=400))]
    kept = picked(rows, [task(reference_output=reference), task("unrelated")])
    assert [r["hcl"] for r in kept] == [rows[1]["output"]]


def test_request_and_code_are_compared_with_their_own_side_only():
    text = words("p", 20)
    assert len(picked([row(input=text)], [task(reference_output=text)])) == 1
    assert len(picked([row(output=code(text, size=400))], [task(prompt=text)])) == 1


@pytest.mark.parametrize(("limit", "kept"), [(0.5, 0), (0.51, 1)])
def test_overlap_must_be_under_the_limit(limit, kept):
    request = words("p", 17) + " " + words("z", 10)  # 10 of its 20 runs are in the prompt
    assert len(picked([row(input=request)], [task(prompt=words("p", 17))], limit=limit)) == kept


@pytest.mark.parametrize(("shared", "kept"), [(36, 1), (37, 0)])
def test_default_limit_is_0_3(shared, kept):
    request = words("p", shared) + " " + words("z", 107 - shared)  # shared - 7 of 100 runs: 0.29, then 0.30
    assert len(picked([row(input=request)], [task(prompt=words("p", shared))])) == kept


def test_short_test_tasks_and_no_tasks_exclude_nothing():
    assert len(picked([row()], [task("make a bucket", BLOCK)])) == 1
    assert len(picked([row()])) == 1


def test_read_jsonl(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(json.dumps({"a": "“x”"}, ensure_ascii=False).encode() + b'\r\n{"a": 2}\n')
    assert list(d.read_jsonl(str(path))) == [{"a": "“x”"}, {"a": 2}]


def test_read_jsonl_missing_or_damaged(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(d.read_jsonl(str(tmp_path / "none.jsonl")))
    path = tmp_path / "bad.jsonl"
    path.write_text('{"a": 1}\n{"a":', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        list(d.read_jsonl(str(path)))


def test_terraform_blocks_are_removed_whole():
    from iac_writer.data import without_terraform_block

    pinned = 'terraform {\n  backend "s3" {}\n  required_providers {\n    aws = {}\n  }\n}\n'
    code = 'resource "aws_vpc" "a" {\n  tags = { terraform = "true" }\n}'
    assert without_terraform_block(pinned + code + "\n" + pinned) == code
    assert without_terraform_block(code) == code


def test_training_sets_are_equal_and_complete():
    from iac_writer.data import training_sets

    rows = [{"hcl": str(i), "stage": "pass" if i % 2 else "plan"} for i in range(10)]
    pool = [{"hcl": f"r{i}"} for i in range(10)]
    sets = training_sets([rows[:6], rows[6:]], pool, 10)
    assert [r["hcl"] for r in sets["verified"]] == ["1", "3", "5", "7", "9"]
    assert sets["raw"] == pool[:5]
    assert sets["filtered"] == rows  # failing rows too
    for parts, some, n in (([rows[:6]], pool, 10), ([rows, rows[:1]], pool, 11), ([rows], pool[:4], 10), ([rows[:1]], pool, 1)):
        with pytest.raises(ValueError):
            training_sets(parts, some, n)
