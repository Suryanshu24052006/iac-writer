"""Score Terraform offline: validate, plan against a local fake AWS (moto), then the task's OPA policy.

No cloud account is used. AWS_ENDPOINT_URL sends every AWS call to moto, with made-up credentials.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

ENDPOINT = "http://127.0.0.1:5000"
STAGES = ("init", "validate", "plan", "policy", "pass")
# Terraform providers are programs, and some ("external") run commands even during a plan. Code from a model may only
# use these; Terraform itself refuses to install any other, including one requested by a downloaded module.
PROVIDERS = ("archive", "aws", "cloudinit", "local", "null", "random", "time", "tls")
ALLOWED = "provider_installation {\n  direct {\n    include = [" + ", ".join(
    f'"registry.terraform.io/hashicorp/{name}"' for name in PROVIDERS) + "]\n  }\n}\n"
_FENCE = re.compile(r"^[ \t]*```[ \t]*([\w+-]*)[^\n`]*\n(.*?)^[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE)
_LANGUAGES = {"", "hcl", "terraform", "tf"}
INFRASTRUCTURE = re.compile(
    r"\Atimed out after|connection (?:reset|refused)|TLS handshake|i/o timeout|no such host|Client\.Timeout|"
    r"(?:429|50[0234]) (?:Too Many|Internal|Bad|Service|Gateway)", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>|\A(?:(?!<think>).)*?</think>", re.DOTALL)


@dataclass
class Result:
    stage: str  # the first stage that failed, or "pass"
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.stage == "pass"

    def to_dict(self) -> dict:
        return {**asdict(self), "passed": self.passed}


def extract_hcl(text: str) -> str:
    """The Terraform in a model's reply: fenced blocks if there are any, else the whole reply."""
    text = _THINK.sub("", text.replace("\r\n", "\n"))
    blocks = [body for language, body in _FENCE.findall(text) if language.lower() in _LANGUAGES]
    return ("\n\n".join(blocks) if blocks else text).strip() + "\n"


def environment(plugin_cache: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "TF_"))}
    env.update(
        AWS_ACCESS_KEY_ID="testing", AWS_SECRET_ACCESS_KEY="testing", AWS_REGION="us-east-1",
        AWS_ENDPOINT_URL=ENDPOINT, AWS_EC2_METADATA_DISABLED="true",
        AWS_CONFIG_FILE=os.devnull, AWS_SHARED_CREDENTIALS_FILE=os.devnull,
        TF_PLUGIN_CACHE_DIR=str(plugin_cache), TF_PLUGIN_CACHE_MAY_BREAK_DEPENDENCY_LOCK_FILE="1", AWS_MAX_ATTEMPTS="2",
        TF_IN_AUTOMATION="1", TF_INPUT="0", CHECKPOINT_DISABLE="1",
    )
    return env


def _run(cmd: list[str], cwd: Path, env: dict[str, str], timeout: int) -> tuple[bool, str, str]:
    try:
        p = subprocess.run(cmd, check=False, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "", f"timed out after {timeout}s"
    return p.returncode == 0, p.stdout, p.stderr


def _retrying(cmd: list[str], cwd: Path, env: dict[str, str], timeout: int, tries: int = 3) -> tuple[bool, str, str]:
    """Run again after a timeout or a network fault: those say nothing about the code being checked."""
    for _ in range(tries):
        ok, out, err = _run(cmd, cwd, env, timeout)
        if ok or not INFRASTRUCTURE.search(err):
            break
    return ok, out, err


def check(hcl: str, policy: str, plugin_cache: Path, terraform: str = "terraform", opa: str = "opa",
          timeout: int = 180) -> Result:
    env = environment(plugin_cache)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        (work / "main.tf").write_text(hcl, encoding="utf-8")
        config = work / "allowed.tfrc"
        config.write_text(ALLOWED, encoding="utf-8")
        env["TF_CLI_CONFIG_FILE"] = str(config)
        for stage, args in (
            ("init", ["init", "-no-color"]),
            ("validate", ["validate", "-no-color"]),
            ("plan", ["plan", "-no-color", "-lock=false", "-out=plan.bin"]),
        ):
            ok, out, err = _retrying([terraform, *args], work, env, timeout)
            if not ok:
                return Result(stage, (err or out).strip()[:1500])
        ok, plan, err = _run([terraform, "show", "-json", "plan.bin"], work, env, timeout)
        if not ok:
            return Result("plan", err.strip()[:1500])
        (work / "plan.json").write_text(plan, encoding="utf-8")
        (work / "policy.rego").write_text(policy, encoding="utf-8")
        ok, out, err = _run([opa, "eval", "-f", "json", "-d", "policy.rego", "-i", "plan.json",
                             "data.terraform.policy.main"], work, env, timeout)
        if not ok:
            return Result("policy", (err or out).strip()[:1500])
        found = json.loads(out).get("result") or []
        return Result("pass") if found and found[0]["expressions"][0]["value"] is True else Result("policy")
