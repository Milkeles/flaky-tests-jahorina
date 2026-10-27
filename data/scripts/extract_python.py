"""
Extracts a Python test and the code it exercises from a repository at a
given commit. The test side holds the test function with everything that
runs around it (class setup, fixtures, module helpers and globals it
reads); the code side holds the project functions and classes the test
reaches, found with jedi, one level deep.

Author: H. Hristov
"""

import argparse
import ast
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import jedi

sys.path.insert(0, str(Path(__file__).parent))
from common import cap_lines, fetch_commit, full_sha, strip_leaks

SETUP_NAMES = {
    "setUp", "tearDown", "setUpClass", "tearDownClass", "asyncSetUp", "asyncTearDown",
    "setup_method", "teardown_method", "setup_class", "teardown_class", "setup", "teardown",
}
MODULE_SETUP_NAMES = {"setup_module", "teardown_module", "setUpModule", "tearDownModule", "setup_function", "teardown_function"}
WHOLE_CLASS_LIMIT = 80


def is_test_path(path):
    parts = Path(path).parts
    name = Path(path).name
    return (
        name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
        or any(part in ("test", "tests", "testing") for part in parts[:-1])
    )


def source_of(node, lines):
    start = min([node.lineno] + [decorator.lineno for decorator in getattr(node, "decorator_list", [])])
    return "\n".join(lines[start - 1:node.end_lineno])


@lru_cache(maxsize=None)
def parse(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    return ast.parse(text), text.replace("\r\n", "\n").split("\n")


def is_fixture(node):
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if ast.unparse(target).endswith("fixture"):
            return True
    return False


def find_test(tree, function_name, class_name=None, line=None):
    """Returns (class node or None, function node)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            if line and not (node.lineno <= line <= node.end_lineno or abs(node.lineno - line) <= 3):
                continue
            owner = next(
                (parent for parent in ast.walk(tree) if isinstance(parent, ast.ClassDef) and node in parent.body),
                None,
            )
            if class_name and owner and owner.name != class_name and not line:
                continue
            return owner, node
    return None, None


def names_used(node):
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def self_calls(node):
    return {
        child.attr for child in ast.walk(node)
        if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name) and child.value.id in ("self", "cls")
    }


def fixture_definitions(repo, test_path):
    """Fixtures visible to a test file: its own, then conftest.py files up to the root."""
    fixtures = {}
    folders = [test_path.parent, *test_path.parent.parents]
    for folder in folders:
        if not str(folder).startswith(str(repo)):
            break
        for candidate in ([test_path] if folder == test_path.parent else []) + [folder / "conftest.py"]:
            if not candidate.exists():
                continue
            tree, lines = parse(candidate)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and is_fixture(node):
                    fixtures.setdefault(node.name, (candidate, node, lines))
    return fixtures


def fixtures_needed(function, fixtures):
    wanted = [argument.arg for argument in function.args.args if argument.arg not in ("self", "cls")]
    for decorator in function.decorator_list:
        text = ast.unparse(decorator)
        if "usefixtures" in text:
            wanted += re.findall(r"['\"](\w+)['\"]", text)
    autouse = [name for name, (_, node, _) in fixtures.items() if "autouse=True" in ast.unparse(node.decorator_list)]

    found, queue = [], wanted + autouse
    while queue:
        name = queue.pop(0)
        if name in found or name not in fixtures:
            continue
        found.append(name)
        queue += [argument.arg for argument in fixtures[name][1].args.args]
    return found


def test_side(repo, test_path, owner, function):
    """Builds the test code shown to the model, plus the nodes jedi should follow."""
    tree, lines = parse(test_path)
    relative = test_path.relative_to(repo)
    parts, followed = [f"# {relative}"], [(test_path, function)]

    imports = [source_of(node, lines) for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    if imports:
        parts.append("\n".join(imports))

    used = names_used(function)
    pieces = [function]
    if owner:
        called = self_calls(function)
        helpers = [
            node for node in owner.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not function
            and (node.name in SETUP_NAMES or node.name in called)
        ]
        attributes = [node for node in owner.body if isinstance(node, (ast.Assign, ast.AnnAssign))]
        for helper in helpers:
            used |= names_used(helper)
            followed.append((test_path, helper))
        bases = ", ".join(ast.unparse(base) for base in owner.bases)
        header = "\n".join(lines[owner.decorator_list[0].lineno - 1:owner.lineno] if owner.decorator_list else [lines[owner.lineno - 1]])
        body = [source_of(node, lines) for node in attributes + helpers + [function]]
        pieces = []
        parts.append(header if bases or owner.decorator_list else f"class {owner.name}:")
        parts.append("\n\n".join(body))

    module_functions = {
        node.name: node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not is_fixture(node)
    }
    helpers = [module_functions[name] for name in sorted(used) if name in module_functions and module_functions[name] is not function]
    for helper in helpers:
        used |= names_used(helper)
    module_globals = [
        node for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and names_used(node) and {target.id for target in ast.walk(node) if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store)} & used
    ]
    setups = [node for name, node in module_functions.items() if name in MODULE_SETUP_NAMES]

    fixtures = fixture_definitions(repo, test_path)
    fixture_parts = []
    for name in fixtures_needed(function, fixtures):
        path, node, fixture_lines = fixtures[name]
        fixture_parts.append(f"# fixture from {path.relative_to(repo)}\n{source_of(node, fixture_lines)}")
        followed.append((path, node))

    for node in module_globals:
        parts.insert(2, source_of(node, lines))
    for node in setups + helpers:
        parts.append(source_of(node, lines))
        followed.append((test_path, node))
    parts += fixture_parts
    parts += [source_of(node, lines) for node in pieces]
    return "\n\n".join(part for part in parts if part.strip()), followed


def characters(lines, line, byte_offset):
    """ast counts columns in UTF-8 bytes, jedi in characters."""
    return len(lines[line - 1].encode()[:byte_offset].decode(errors="ignore"))


def definitions_reached(repo, followed):
    """Asks jedi where every name in the followed nodes is defined."""
    extra_paths = [str(repo / folder) for folder in ("src", "lib", "python") if (repo / folder).is_dir()]
    project = jedi.Project(repo, smart_sys_path=True, added_sys_path=extra_paths)
    reached = {}
    for path, node in followed:
        script = jedi.Script(path=str(path), project=project)
        _, lines = parse(path)
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                position = (child.lineno, characters(lines, child.lineno, child.col_offset))
            elif isinstance(child, ast.Attribute):
                end = characters(lines, child.end_lineno, child.end_col_offset)
                position = (child.end_lineno, end - len(child.attr))
            else:
                continue
            try:
                found = script.goto(*position, follow_imports=True)
            except Exception:
                continue
            for definition in found:
                module = definition.module_path
                if not module or not str(module).startswith(str(repo)) or is_test_path(Path(module).relative_to(repo)):
                    continue
                if definition.type in ("function", "class") and definition.line:
                    reached.setdefault((Path(module), definition.line), (definition.name, child))
    return reached


def node_at(path, line):
    tree, _ = parse(path)
    return next(node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.lineno == line)


def code_side(repo, followed, invoked_names):
    """Project code the test reaches, and what that code reaches in turn, grouped by file.

    A method whose class is also included appears once, inside the class."""
    nodes = {key: node_at(*key) for key in definitions_reached(repo, followed)}
    deeper = [
        (path, member) for (path, _), node in list(nodes.items())
        for member in ([node] if not isinstance(node, ast.ClassDef) else [
            member for member in node.body
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and (member.name == "__init__" or member.name in invoked_names)
        ])
    ]
    for key in definitions_reached(repo, deeper):
        nodes.setdefault(key, node_at(*key))

    by_file = {}
    for (path, line), node in nodes.items():
        by_file.setdefault(path, []).append(node)
    parts = []
    for path, found in by_file.items():
        lines = parse(path)[1]
        classes = [node for node in found if isinstance(node, ast.ClassDef)]
        chunks = []
        for node in sorted(found, key=lambda node: node.lineno):
            if any(owner is not node and owner.lineno < node.lineno <= owner.end_lineno for owner in classes):
                continue
            if isinstance(node, ast.ClassDef):
                inner = {member.name for member in found if node.lineno < member.lineno <= node.end_lineno}
                chunks.append(class_chunk(node, lines, invoked_names | inner))
            else:
                chunks.append(source_of(node, lines))
        parts.append(f"# {path.relative_to(repo)}\n" + "\n\n".join(chunks))
    return "\n\n".join(parts)


def concrete_class(repo, class_name):
    """The test class a pytest node id names, when the test itself is inherited from a base class elsewhere."""
    for path in sorted(repo.rglob("*.py")):
        if not is_test_path(path.relative_to(repo)):
            continue
        try:
            tree, lines = parse(path)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                return path, node, lines
    return None


def class_chunk(node, lines, invoked_names):
    if node.end_lineno - node.lineno < WHOLE_CLASS_LIMIT:
        return source_of(node, lines)
    kept = [
        member for member in node.body
        if isinstance(member, (ast.Assign, ast.AnnAssign))
        or (isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and (member.name == "__init__" or member.name in invoked_names))
    ]
    header = lines[node.lineno - 1]
    return header + "\n" + "\n\n".join(source_of(member, lines) for member in kept) + "\n    # ... other members omitted"


def extract(candidate):
    sha = full_sha(candidate["repo_url"], candidate["commit_sha"])
    repo = fetch_commit(candidate["repo_url"], sha).resolve()
    test_path = repo / candidate["test_file"]
    tree, _ = parse(test_path)
    owner, function = find_test(tree, candidate["function"], candidate.get("class_name"), candidate.get("line"))
    if function is None:
        return {"id": candidate["id"], "problem": f"{candidate['function']} not found in {candidate['test_file']}"}

    test_code, followed = test_side(repo, test_path, owner, function)
    test_name = f"{owner.name}::{function.name}" if owner else function.name
    wanted_class = candidate.get("class_name")
    if owner and wanted_class and owner.name != wanted_class and (found := concrete_class(repo, wanted_class)):
        path, node, lines = found
        test_code = f"# {path.relative_to(repo)}\n{source_of(node, lines)}\n\n{test_code}"
        followed.append((path, node))
        test_name = f"{wanted_class}::{function.name}"
    invoked = {child.attr for _, node in followed for child in ast.walk(node) if isinstance(child, ast.Attribute)}
    invoked |= {child.id for _, node in followed for child in ast.walk(node) if isinstance(child, ast.Name)}
    code = code_side(repo, followed, invoked)

    test_code, test_leaks = strip_leaks(test_code, "#")
    code, code_leaks = strip_leaks(code, "#")
    test_code, test_truncated = cap_lines(test_code)
    code, code_truncated = cap_lines(code)
    record = {
        "id": candidate["id"],
        "commit_sha": sha,
        "test_file": candidate["test_file"],
        "test_name": test_name,
        "test_code": test_code,
        "code": code,
        "cut_method": "static",
        "truncated": test_truncated or code_truncated,
        "leak_markers": test_leaks + code_leaks,
        "n_lines_test": len(test_code.splitlines()),
        "n_lines_code": len(code.splitlines()),
    }
    if not code.strip():
        record["problem"] = "no project code reached from the test"
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="jsonl with id, repo_url, commit_sha, test_file, function, class_name, line")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    done = set()
    if args.output.exists():
        done = {json.loads(line)["id"] for line in args.output.read_text().split("\n") if line.strip()}

    for line in args.candidates.read_text().split("\n"):
        candidate = json.loads(line)
        if candidate["id"] in done:
            continue
        try:
            record = extract(candidate)
        except Exception as failure:
            record = {"id": candidate["id"], "problem": f"{type(failure).__name__}: {failure}"[:300]}
        with args.output.open("a") as output:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{candidate['id']}: {record.get('problem', 'ok')}")


if __name__ == "__main__":
    main()
