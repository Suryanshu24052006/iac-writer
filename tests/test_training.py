import json
import math

import pytest

from iac_writer.training import END, encode, equalise, find_one, lr_factor, step_order, summarise, train_loop


class Tok:
    """One token per character; records how the template was asked for."""

    def apply_chat_template(self, chat, **kw):
        self.kw = kw
        return "".join(m["content"] for m in chat) + ">"

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


CHAT = [{"role": "user", "content": "ab"}]


def test_encode_scores_only_the_answer_and_end_token():
    tok = Tok()
    row = encode(tok, CHAT, "xy")
    reply = [ord(c) for c in "xy" + END]
    assert row["ids"] == [ord(c) for c in "ab>"] + reply
    assert row["labels"] == [-100] * 3 + reply
    assert tok.kw == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}


def test_encode_drops_instead_of_truncating():
    room = 1536 - 3 - len(END)
    assert len(encode(Tok(), CHAT, "x" * room)["ids"]) == 1536
    assert encode(Tok(), CHAT, "x" * (room + 1)) is None


def test_equalise_to_the_smaller_arm():
    arms = {"verified": list(range(10)), "raw": list(range(100, 120))}
    out = equalise(arms, 0)
    assert [len(v) for v in out.values()] == [10, 10]
    assert len(set(out["raw"])) == 10 and set(out["raw"]) <= set(arms["raw"])
    assert out == equalise(arms, 0)
    with pytest.raises(ValueError):
        equalise({"verified": [], "raw": [1]}, 0)


def test_step_order():
    order = step_order(10, 3, 4, 0)
    assert len(order) == 28  # whole steps only
    assert sorted(order[:10]) == sorted(order[10:20]) == list(range(10))
    assert order[:10] != order[10:20]
    assert order == step_order(10, 3, 4, 0) != step_order(10, 3, 4, 1)
    assert len(step_order(2, 2, 4, 0)) == 4
    with pytest.raises(ValueError):
        step_order(1, 3, 4, 0)


def test_lr_warms_up_then_decays():
    f = [lr_factor(s, 100, 10) for s in range(101)]
    assert f[0] == pytest.approx(0.1) and f[9] == f[10] == 1
    assert f[55] == pytest.approx(0.5) and f[100] == pytest.approx(0)
    assert lr_factor(500, 100, 10) == pytest.approx(0)


def run(losses, deadline=math.inf, clock=lambda: 0.0):
    seen = {"micro": [], "steps": 0, "saved": []}

    def micro(i):
        seen["micro"].append(i)
        return losses[i]

    def step():
        seen["steps"] += 1

    log = train_loop(list(range(len(losses))), 2, micro, step, lambda g: seen["saved"].append(g["steps"]),
                     deadline, 2, clock)
    return log, seen


def test_loop_accumulates_and_checkpoints():
    log, seen = run([1.0, 3.0] * 5)
    assert seen == {"micro": list(range(10)), "steps": 5, "saved": [2, 4]}
    assert (log["steps"], log["planned_steps"], log["stopped"]) == (5, 5, "done")
    assert log["losses"] == [2.0] * 5


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_loop_stops_on_non_finite_loss_without_stepping(bad):
    log, seen = run([1.0, 1.0, bad, 1.0])
    assert (log["stopped"], log["steps"], seen["steps"], seen["micro"]) == ("nonfinite", 1, 1, [0, 1, 2])


def test_loop_stops_at_the_deadline():
    ticks = iter([0.0, 1.0, 2.0, 3.0])
    log, seen = run([1.0] * 8, deadline=2.0, clock=lambda: next(ticks))
    assert (log["stopped"], log["steps"], seen["steps"]) == ("budget", 2, 2)


def test_find_one(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_one(tmp_path, "raw.jsonl")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "raw.jsonl").touch()
    assert find_one(tmp_path, "raw.jsonl") == tmp_path / "a" / "raw.jsonl"
    (tmp_path / "raw.jsonl").touch()
    with pytest.raises(FileNotFoundError):
        find_one(tmp_path, "raw.jsonl")


def test_summarise_records_different_step_counts(tmp_path):
    def write(arm, text):
        (tmp_path / arm).mkdir(exist_ok=True)
        (tmp_path / arm / "train_log.json").write_text(text)

    arms = ("verified", "raw")
    assert summarise(tmp_path, arms)["same_steps"] is False  # neither arm left a log
    write("verified", json.dumps({"steps": 5}))
    assert summarise(tmp_path, arms)["same_steps"] is False  # the other arm left no log
    write("raw", "{damaged")
    assert summarise(tmp_path, arms)["same_steps"] is False
    write("raw", json.dumps({"steps": 4}))
    out = summarise(tmp_path, arms)
    assert out["steps"] == {"verified": 5, "raw": 4} and out["same_steps"] is False
    write("raw", json.dumps({"steps": 5}))
    assert summarise(tmp_path, arms)["same_steps"] is True


def test_unequal_or_unfinished_training_is_refused():
    import pytest

    from iac_writer.training import require_equal_training

    def summary(a, b, same):
        return {"arms": {"raw": {"stopped": a}, "verified": {"stopped": b}}, "same_steps": same, "steps": {}}

    require_equal_training(summary("done", "done", True))
    for bad in (("done", "budget", True), ("budget", "budget", True), ("done", "done", False)):
        with pytest.raises(ValueError, match="not comparable"):
            require_equal_training(summary(*bad))
