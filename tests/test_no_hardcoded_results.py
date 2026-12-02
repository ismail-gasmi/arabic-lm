"""
Test Suite: Ensure No Evaluation Script Contains Hard-Coded Result Numbers as Literal Strings.

Enforces Task 11 A1 rule:
"A test fails if any evaluation script contains a result number as a literal string."
"""

import ast
import re
from pathlib import Path
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

# Regular expression matching hardcoded percentage claims or accuracy/coverage result strings
HARDCODED_RESULT_PATTERNS = [
    re.compile(r"\b\d+\.\d+%\s+(?:accuracy|acc|coverage|cov)\b", re.IGNORECASE),
    re.compile(r"\b(?:accuracy|acc|coverage|cov)\s+(?:on|of|is|=|:)\s+\d+\.\d+%", re.IGNORECASE),
    re.compile(r"\b(?:resolve|decide)\b.*\bwith\s+\d+\.\d+%\s+accuracy\b", re.IGNORECASE),
    re.compile(r"\b\d+\.\d+%\s+accuracy\s+on\s+\d+\.\d+%\s+coverage\b", re.IGNORECASE),
]


def find_hardcoded_result_strings(py_path: Path):
    """Parse a python file AST and yield (lineno, string_val, pattern_matched) for offending literals."""
    with open(py_path, "r", encoding="utf-8") as f:
        content = f.read()

    try:
        tree = ast.parse(content, filename=str(py_path))
    except SyntaxError:
        return

    # Helper to check if a node is a docstring
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (node.body and isinstance(node.body[0], ast.Expr) and
                    isinstance(node.body[0].value, ast.Constant) and
                    isinstance(node.body[0].value.value, str)):
                docstrings.add(id(node.body[0].value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Skip docstrings at module or function headers if they are pure comments/docs
            # But flag any literal string in executable code (dict values, assignments, returns)
            if id(node) in docstrings:
                continue

            val = node.value.strip()
            for pat in HARDCODED_RESULT_PATTERNS:
                if pat.search(val):
                    yield (getattr(node, "lineno", 0), val, pat.pattern)
                    break


def test_no_hardcoded_results_in_eval_scripts():
    """Verify that no eval_*.py script contains hardcoded result claims as string literals."""
    eval_scripts = sorted(SRC_DIR.rglob("eval_*.py"))
    assert len(eval_scripts) > 0, "No evaluation scripts found under src/"

    offenses = []
    for script_path in eval_scripts:
        for lineno, val, pat in find_hardcoded_result_strings(script_path):
            rel_path = script_path.relative_to(SRC_DIR.parent)
            offenses.append(f"{rel_path}:{lineno} -> {val!r} (matched {pat})")

    assert not offenses, (
        f"Found {len(offenses)} hardcoded result numbers in evaluation scripts:\n" +
        "\n".join(offenses)
    )


def test_no_hardcoded_results_in_all_structure_scripts():
    """Verify that no script in src/structure/*.py contains hardcoded result claims as string literals."""
    struct_scripts = sorted((SRC_DIR / "structure").glob("*.py"))
    assert len(struct_scripts) > 0, "No structure scripts found under src/structure/"

    offenses = []
    for script_path in struct_scripts:
        for lineno, val, pat in find_hardcoded_result_strings(script_path):
            rel_path = script_path.relative_to(SRC_DIR.parent)
            offenses.append(f"{rel_path}:{lineno} -> {val!r} (matched {pat})")

    assert not offenses, (
        f"Found {len(offenses)} hardcoded result numbers in src/structure/*.py scripts:\n" +
        "\n".join(offenses)
    )


def test_no_hardcoded_git_hashes_in_structure_scripts():
    """Verify that no script in src/structure/*.py contains a literal git commit hash."""
    struct_scripts = sorted((SRC_DIR / "structure").glob("*.py"))
    assert len(struct_scripts) > 0, "No structure scripts found under src/structure/"

    commit_hash_re = re.compile(r"^(?=[0-9a-f]{7,40}$)(?=.*\d)(?=.*[a-f]).+$")

    offenses = []
    for script_path in struct_scripts:
        with open(script_path, "r", encoding="utf-8") as f:
            content = f.read()
        try:
            tree = ast.parse(content, filename=str(script_path))
        except SyntaxError:
            continue

        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                if (node.body and isinstance(node.body[0], ast.Expr) and
                        isinstance(node.body[0].value, ast.Constant) and
                        isinstance(node.body[0].value.value, str)):
                    docstrings.add(id(node.body[0].value))

        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings:
                    continue
                val = node.value.strip().lower()
                # Check for commit hash literal in executable code
                if commit_hash_re.match(val):
                    rel_path = script_path.relative_to(SRC_DIR.parent)
                    offenses.append(f"{rel_path}:{node.lineno} -> {val!r}")

    assert not offenses, (
        f"Found {len(offenses)} hardcoded git commit hash literals in src/structure/*.py scripts:\n" +
        "\n".join(offenses) +
        "\nCommit hashes must be dynamically obtained via git rev-parse HEAD at runtime."
    )


def test_detector_catches_planted_violation(tmp_path):
    """Verify that find_hardcoded_result_strings actually catches offending code."""
    bad_code = '''
def fake_eval():
    result = {
        "note": "Deterministic rules resolve jar, idafa, and naat with 99.3% accuracy on 40.5% coverage"
    }
    return result
'''
    bad_file = tmp_path / "eval_fake.py"
    bad_file.write_text(bad_code, encoding="utf-8")

    matches = list(find_hardcoded_result_strings(bad_file))
    assert len(matches) == 1
    lineno, val, pat = matches[0]
    assert "99.3% accuracy on 40.5% coverage" in val
