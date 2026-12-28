"""Keep only Terraform that stands on its own.

Most public .tf files are one piece of a larger module: they use variables, locals or resources defined in a
sibling file. A model trained on them learns to write configurations that cannot be planned.
"""

from __future__ import annotations

import re

_COMMENT = re.compile(r"/\*[\s\S]*?\*/|(?:^|(?<=\s))(?:#|//)[^\n]*", re.MULTILINE)
_DECLARED = re.compile(r'^\s*(resource|data)\s+"(\w+)"\s+"([\w-]+)"', re.MULTILINE)
_VARIABLE = re.compile(r'^\s*variable\s+"([\w-]+)"\s*\{', re.MULTILINE)
_MODULE = re.compile(r'^\s*module\s+"', re.MULTILINE)
_DATA_REF = re.compile(r"(?<![\w.])data\.(\w+)\.([\w-]+)")
_RESOURCE_REF = re.compile(r"(?<![\w.\"/-])(aws_\w+)\.([\w-]+)")
_LOCAL_FILE = re.compile(r"\b(?:file|filebase64|filemd5|filesha256|filebase64sha256|templatefile|fileset)\s*\(")


def _variables_without_default(hcl: str) -> set[str]:
    missing = set()
    for m in _VARIABLE.finditer(hcl):
        depth, i = 1, m.end()
        while i < len(hcl) and depth:
            depth += {"{": 1, "}": -1}.get(hcl[i], 0)
            i += 1
        if not re.search(r"(?:^|[\s{])default\s*=", hcl[m.end() : i]):
            missing.add(m.group(1))
    return missing


def problems(hcl: str) -> list[str]:
    """Why this file cannot be planned alone; empty if nothing was found."""
    code = _COMMENT.sub("", hcl)
    found = []
    declared = {(kind, t, n) for kind, t, n in _DECLARED.findall(code)}
    variables = set(_VARIABLE.findall(code))
    if used := set(re.findall(r"(?<![\w.])var\.([\w-]+)", code)) - variables:
        found.append("undeclared variable: " + ", ".join(sorted(used)))
    if unset := _variables_without_default(code):
        found.append("variable without a default: " + ", ".join(sorted(unset)))
    if _MODULE.search(code):
        found.append("uses a module")
    if re.search(r"(?<![\w.])local\.\w", code) and not re.search(r"^\s*locals\s*\{", code, re.MULTILINE):
        found.append("undeclared local")
    if any(("data", t, n) not in declared for t, n in _DATA_REF.findall(code)):
        found.append("undeclared data source")
    if any(("resource", t, n) not in declared for t, n in _RESOURCE_REF.findall(code)):
        found.append("undeclared resource")
    if _LOCAL_FILE.search(code):
        found.append("reads a local file")
    return found
