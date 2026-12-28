"""Ask the model for Terraform and show how far the code gets: init, validate, plan against moto, policy.

Run: streamlit run app/app.py, with moto_server listening on 127.0.0.1:5000. Nothing is ever applied.
"""

from __future__ import annotations

import shutil
import socket
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iac_writer.check import ENDPOINT, Result, check, extract_hcl

MAX_REQUEST = 4000
MAX_NEW = 2048
NO_POLICY = "package terraform.policy\n\nmain := true\n"


def tool(name: str) -> str:
    """The copy in tools/ if there is one, else the one on PATH."""
    return shutil.which(name, path=str(ROOT / "tools")) or name


def run_check(hcl: str, policy: str) -> Result:
    host, port = ENDPOINT.removeprefix("http://").split(":")
    try:
        socket.create_connection((host, int(port)), timeout=5).close()
    except OSError as exc:
        raise RuntimeError(f"moto is not running at {ENDPOINT}; start it with: moto_server -p {port}") from exc
    cache = ROOT / "work" / "tfcache"
    cache.mkdir(parents=True, exist_ok=True)
    return check(hcl, policy, cache, tool("terraform"), tool("opa"))


def load_generate() -> Callable[[str], str]:
    """The local 2B model, with the verified adapter if it has been trained. Needs the GPU libraries."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import local_gpu

    tok, model = local_gpu.tokenizer(), local_gpu.load()
    adapter = local_gpu.OUT / "verified"
    if (adapter / "adapter_config.json").is_file():
        model = local_gpu.PeftModel.from_pretrained(model, adapter)
    model.eval()

    def generate(request: str) -> str:
        ids, _ = local_gpu.answers(model, tok, [request], MAX_NEW)[0]
        return tok.decode(ids, skip_special_tokens=True)

    return generate


def main(st, generate: Callable[[str], str], checker: Callable[[str, str], Result] = run_check) -> None:
    st.title("Terraform writer")
    st.caption("AWS only. Code is planned against moto, a local fake of AWS, and is never applied.")
    request = st.text_area("Describe the infrastructure", max_chars=MAX_REQUEST).strip()
    policy = st.text_area("OPA policy (optional, package terraform.policy, rule main)").strip()
    if not st.button("Write Terraform"):
        return
    if not request or len(request) > MAX_REQUEST:
        st.warning(f"Enter a description of 1 to {MAX_REQUEST} characters.")
        return
    try:
        with st.spinner("Writing"):
            hcl = extract_hcl(generate(request))
    except Exception as exc:  # noqa: BLE001 - shown on the page instead of a traceback
        st.error(f"The model failed: {type(exc).__name__}: {exc}")
        return
    if not hcl.strip():  # an empty file would validate and plan
        st.error("The model returned no code.")
        return
    st.code(hcl, language="hcl")
    try:
        with st.spinner("Checking"):
            result = checker(hcl, policy or NO_POLICY)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Not checked: {type(exc).__name__}: {exc}")
        return
    if not result.passed:
        st.error(f"Failed at stage: {result.stage}")
        if result.error:
            st.code(result.error, language="text")
    elif policy:
        st.success("Stage: pass (validate, plan and your policy)")
    else:
        st.success("Stage: pass (validate and plan; no policy was given)")


if __name__ == "__main__":
    import streamlit

    load = streamlit.cache_resource(load_generate)
    main(streamlit, lambda request: load()(request))
