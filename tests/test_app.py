from __future__ import annotations

import importlib.util
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from iac_writer import check as ck

spec = importlib.util.spec_from_file_location("app", Path(__file__).resolve().parents[1] / "app" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

HCL = 'resource "aws_s3_bucket" "b" {}\n'


class Page:
    """Stands in for streamlit and records what is shown."""

    def __init__(self, request="a bucket", policy="", pressed=True):
        self.inputs, self.pressed, self.shown = [request, policy], pressed, []

    def text_area(self, label, **kwargs):
        return self.inputs.pop(0)

    def button(self, label):
        return self.pressed

    def spinner(self, label):
        return nullcontext()

    def __getattr__(self, kind):
        return lambda text, **kwargs: self.shown.append((kind, text))

    def of(self, kind):
        return [text for k, text in self.shown if k == kind]


def never(*args):
    raise AssertionError("must not be called")


def show(page, generate=lambda request: HCL, checker=lambda hcl, policy: ck.Result("pass")):
    app.main(page, generate, checker)
    return page


def test_injected_model_gets_the_request_and_the_checker_gets_its_code():
    asked, checked = [], []
    page = show(Page("  a bucket  "), lambda r: asked.append(r) or f"```hcl\n{HCL}```",
                lambda h, p: checked.append((h, p)) or ck.Result("pass"))
    assert asked == ["a bucket"]
    assert checked == [(HCL, app.NO_POLICY)]
    assert page.of("code") == [HCL]
    assert "no policy" in page.of("success")[0]


def test_given_policy_is_used():
    checked = []
    page = show(Page(policy="package terraform.policy"), checker=lambda h, p: checked.append(p) or ck.Result("pass"))
    assert checked == ["package terraform.policy"]
    assert "your policy" in page.of("success")[0]


@pytest.mark.parametrize("stage", ck.STAGES[:-1])
def test_failed_stage_and_code_are_shown(stage):
    page = show(Page(), checker=lambda h, p: ck.Result(stage, "boom"))
    assert page.of("error") == [f"Failed at stage: {stage}"]
    assert page.of("code") == [HCL, "boom"]
    assert not page.of("success")


def test_nothing_runs_before_the_button():
    assert not show(Page(pressed=False), never, never).of("code")


@pytest.mark.parametrize(("length", "accepted"), [(0, False), (1, True), (app.MAX_REQUEST, True),
                                                  (app.MAX_REQUEST + 1, False)])
def test_request_length(length, accepted):
    page = show(Page("x" * length))
    assert bool(page.of("success")) is accepted
    assert bool(page.of("warning")) is not accepted


@pytest.mark.parametrize("reply", ["", "  \n", "<think>no idea</think>"])
def test_empty_reply_is_not_checked(reply):
    page = show(Page(), lambda r: reply, never)
    assert page.of("error") == ["The model returned no code."]


def test_model_and_checker_failures_are_shown():
    def broken(*args):
        raise OSError("gone")

    assert "model failed" in show(Page(), broken, never).of("error")[0]
    page = show(Page(), checker=broken)
    assert page.of("code") == [HCL]
    assert page.of("error") == ["Not checked: OSError: gone"]


def test_never_applies(monkeypatch, tmp_path):
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd[1])
        out = '{"result": [{"expressions": [{"value": true}]}]}' if cmd[1] == "eval" else "{}"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(app, "ROOT", tmp_path)
    monkeypatch.setattr(app.socket, "create_connection", lambda *a, **k: nullcontext_socket())
    monkeypatch.setattr(subprocess, "run", fake_run)
    page = Page()
    app.main(page, lambda r: HCL)
    assert page.of("success")
    assert commands == ["init", "validate", "plan", "show", "eval"]


class nullcontext_socket:
    def close(self):
        pass


def test_moto_down_is_not_reported_as_bad_code(monkeypatch):
    def refuse(*args, **kwargs):
        raise ConnectionRefusedError

    monkeypatch.setattr(app.socket, "create_connection", refuse)
    monkeypatch.setattr(app, "check", never)
    page = Page()
    app.main(page, lambda r: HCL)
    assert "moto is not running" in page.of("error")[0]
