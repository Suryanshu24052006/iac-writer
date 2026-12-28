import json
import os
import subprocess
from pathlib import Path

import pytest

from iac_writer import check as c

PLAN = '{"planned_values": {"name": "“x”"}}'
HCL = 'resource "aws_s3_bucket" "b" {\n  bucket = "“x”"\n}\n'
POLICY = "package terraform.policy\nmain := true # “x”\n"


def opa_out(value):
    return json.dumps({"result": [{"expressions": [{"value": value}]}]})


class Fake:
    """Stands in for check._run: records every call and fails the steps it is told to."""

    def __init__(self, fail=None, out="", err="", opa=None):
        self.fail, self.out, self.err = fail, out, err
        self.opa = opa_out(True) if opa is None else opa
        self.calls, self.files = [], {}

    def __call__(self, cmd, cwd, env, timeout):
        step = cmd[1]
        self.calls.append((cmd, cwd, env, timeout))
        self.files.update({p.name: p.read_text(encoding="utf-8") for p in cwd.iterdir()})
        if step == self.fail:
            return False, self.out, self.err
        return True, {"show": PLAN, "eval": self.opa}.get(step, ""), ""

    @property
    def steps(self):
        return [call[0][1] for call in self.calls]


def run(monkeypatch, fake, **kwargs):
    monkeypatch.setattr(c, "_run", fake)
    return c.check(HCL, POLICY, Path("cache"), **kwargs)


def test_pass_runs_every_step_on_the_given_files(monkeypatch):
    fake = Fake()
    result = run(monkeypatch, fake, terraform="tf-bin", opa="opa-bin", timeout=7)
    assert result == c.Result("pass") and result.passed
    assert result.to_dict() == {"stage": "pass", "error": "", "passed": True}
    assert [call[0] for call in fake.calls] == [
        ["tf-bin", "init", "-no-color"],
        ["tf-bin", "validate", "-no-color"],
        ["tf-bin", "plan", "-no-color", "-lock=false", "-out=plan.bin"],
        ["tf-bin", "show", "-json", "plan.bin"],
        ["opa-bin", "eval", "-f", "json", "-d", "policy.rego", "-i", "plan.json", "data.terraform.policy.main"],
    ]
    assert fake.files == {"allowed.tfrc": c.ALLOWED, "main.tf": HCL, "plan.json": PLAN, "policy.rego": POLICY}
    assert {call[3] for call in fake.calls} == {7}
    assert len({call[1] for call in fake.calls}) == 1
    assert not fake.calls[0][1].exists()


@pytest.mark.parametrize(("fail", "stage", "count"), [
    ("init", "init", 1), ("validate", "validate", 2), ("plan", "plan", 3), ("show", "plan", 4), ("eval", "policy", 5),
])
def test_first_failure_stops_the_run(monkeypatch, fail, stage, count):
    fake = Fake(fail=fail, err="  boom \n")
    result = run(monkeypatch, fake)
    assert result == c.Result(stage, "boom") and not result.passed
    assert result.to_dict() == {"stage": stage, "error": "boom", "passed": False}
    assert len(fake.calls) == count
    assert stage in c.STAGES


@pytest.mark.parametrize("fail", ["init", "validate", "plan", "eval"])
def test_stdout_is_the_error_when_stderr_is_empty(monkeypatch, fail):
    assert run(monkeypatch, Fake(fail=fail, out=" from stdout\n")).error == "from stdout"


@pytest.mark.parametrize("fail", ["init", "validate", "plan", "show", "eval"])
def test_error_is_cut_at_1500(monkeypatch, fail):
    assert run(monkeypatch, Fake(fail=fail, err="e" * 1501)).error == "e" * 1500


@pytest.mark.parametrize("out", [
    "{}", '{"result": []}', '{"result": null}',
    opa_out(False), opa_out("true"), opa_out(1), opa_out({"allow": True}), opa_out([True]), opa_out(None),
])
def test_only_boolean_true_passes_the_policy(monkeypatch, out):
    assert run(monkeypatch, Fake(opa=out)) == c.Result("policy")


@pytest.mark.parametrize(("slow", "stage"), [("init", "init"), ("show", "plan"), ("eval", "policy")])
def test_timeout(monkeypatch, slow, stage):
    def fake_run(cmd, **kwargs):
        assert kwargs["timeout"] == 3
        if cmd[1] == slow:
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, "{}", "")

    monkeypatch.setattr(c.subprocess, "run", fake_run)
    assert c.check(HCL, POLICY, Path("cache"), timeout=3) == c.Result(stage, "timed out after 3s")


@pytest.mark.parametrize(("code", "ok"), [(0, True), (1, False), (-9, False)])
def test_run_reports_the_exit_code(monkeypatch, code, ok):
    monkeypatch.setattr(c.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, code, "o", "e"))
    assert c._run(["x"], Path("."), {}, 1) == (ok, "o", "e")


def test_caller_aws_and_tf_settings_do_not_leak(monkeypatch):
    for key in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_ENDPOINT_URL_S3", "AWS_ACCESS_KEY_ID", "AWS_REGION",
                "AWS_ENDPOINT_URL", "TF_CLI_ARGS", "TF_VAR_secret", "TF_LOG", "TF_DATA_DIR"):
        monkeypatch.setenv(key, "real")
    monkeypatch.setenv("UNRELATED", "kept")
    fake = Fake()
    run(monkeypatch, fake)
    expected = {
        "AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing", "AWS_REGION": "us-east-1",
        "AWS_ENDPOINT_URL": "http://127.0.0.1:5000", "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_CONFIG_FILE": os.devnull, "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        "TF_PLUGIN_CACHE_DIR": "cache", "TF_PLUGIN_CACHE_MAY_BREAK_DEPENDENCY_LOCK_FILE": "1",
        "AWS_MAX_ATTEMPTS": "2", "TF_IN_AUTOMATION": "1", "TF_INPUT": "0", "CHECKPOINT_DISABLE": "1",
    }
    for _, _, env, _ in fake.calls:
        assert env["TF_CLI_CONFIG_FILE"].endswith("allowed.tfrc")
        assert {k: v for k, v in env.items() if k.startswith(("AWS_", "TF_", "CHECKPOINT"))
                and k != "TF_CLI_CONFIG_FILE"} == expected
        assert env["UNRELATED"] == "kept"
    assert os.environ["AWS_PROFILE"] == "real"


@pytest.mark.parametrize(("reply", "hcl"), [
    ("Here:\n```hcl\na = 1\n```\nDone.", "a = 1\n"),
    ("```terraform\na = 1\n```", "a = 1\n"),
    ("```tf\na = 1\n```", "a = 1\n"),
    ("```HCL \t\na = 1\n```", "a = 1\n"),
    ("```\na = 1\n```", "a = 1\n"),
    ("```hcl\na = 1\n```\nand\n```hcl\nb = 2\n```", "a = 1\n\n\nb = 2\n"),
    ("\n  a = 1\n\n", "a = 1\n"),
    ("<think>\n```hcl\nold = 0\n```\n</think>\n```hcl\na = 1\n```", "a = 1\n"),
    ("<think>one\ntwo</think>a = 1<think>three</think>", "a = 1\n"),
    ("```hcl\na = 1\n```\n```hcl\nb = 2", "a = 1\n"),
    ("```hcl\na = 1", "```hcl\na = 1\n"),
    ("a = 1\r\nb = 2\r\n", "a = 1\nb = 2\n"),
        ("reasoning\n</think>\n\na = 1", "a = 1\n"),
    ("", "\n"),
])
def test_extract_hcl(reply, hcl):
    assert c.extract_hcl(reply) == hcl


def test_extract_hcl_fence_with_windows_newlines():
    assert c.extract_hcl("```hcl\r\na = 1\r\n```\r\n") == "a = 1\n"


def test_extract_hcl_after_a_fence_in_another_language():
    assert c.extract_hcl("```bash\nterraform init\n```\nThen:\n```hcl\na = 1\n```") == "a = 1\n"


@pytest.mark.parametrize("error, calls", [("timed out after 1s", 3), ("read: connection reset by peer", 3),
                                          ("503 Service Unavailable", 3), ("Error: Unsupported argument", 1)])
def test_only_infrastructure_faults_are_retried(monkeypatch, error, calls):
    seen = []
    monkeypatch.setattr(c, "_run", lambda *a: seen.append(a) or (False, "", error))
    assert c._retrying(["x"], Path("."), {}, 1) == (False, "", error)
    assert len(seen) == calls


def test_providers_that_run_commands_are_not_allowed():
    assert "hashicorp/aws" in c.ALLOWED
    assert "external" not in c.ALLOWED and "*" not in c.ALLOWED
