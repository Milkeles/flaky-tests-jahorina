"""
Extracts Java tests and the repository methods they exercise, using
syntax trees and imports to resolve production classes at depth one.

Author: H. Hristov
"""

import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from tree_sitter import Language, Parser
import tree_sitter_java

# Isolated Python omits the script directory, including the shared helpers.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIELDS, MAX_CODE_LINES, cap_lines, fetch_commit, list_files, prefetch, read_file, strip_leaks


CLASS_NODES = {
    "class_declaration", "interface_declaration", "enum_declaration",
    "record_declaration", "annotation_type_declaration",
}
SETUP_NAMES = {"Before", "BeforeEach", "BeforeClass", "BeforeAll",
               "After", "AfterEach", "AfterClass", "AfterAll"}
METHOD_NODES = {"method_declaration", "constructor_declaration", "compact_constructor_declaration"}


def walk(node):
    pending = [node]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(reversed(current.named_children))


def normalise_path(path):
    if not path:
        return ""
    return str(PurePosixPath(str(path).replace("\\", "/"))).removeprefix("./").strip("/")


def is_test_file(path):
    return "test" in PurePosixPath(path).parts


def base_type(name):
    name = re.sub(r"@[\w.]+(?:\([^)]*\))?\s*", "", name)
    while re.search(r"<[^<>]*>", name):
        name = re.sub(r"<[^<>]*>", "", name)
    return re.sub(r"\s|\[\]|\.\.\.", "", name).replace("$", ".")


def type_names(source, node):
    for child in walk(node):
        if child.type not in {"type_identifier", "scoped_type_identifier"}:
            continue
        if child.parent and child.parent.type == "scoped_type_identifier":
            continue
        yield base_type(source.text(child))


@dataclass(eq=False)
class JavaClass:
    source: object
    node: object
    name: str
    qualified_name: str
    fields: list = field(default_factory=list)
    methods: dict = field(default_factory=lambda: defaultdict(list))
    constructors: list = field(default_factory=list)

    def is_abstract(self):
        return self.node.type == "interface_declaration" or any(
            child.type == "abstract" for node in self.node.named_children
            if node.type == "modifiers" for child in node.children)

    def setup_methods(self):
        result = []
        for name, methods in self.methods.items():
            for method in methods:
                modifiers = next((n for n in method.named_children if n.type == "modifiers"), None)
                annotations = set()
                if modifiers:
                    for annotation in modifiers.named_children:
                        if annotation.type in {"annotation", "marker_annotation"}:
                            annotations.add(self.source.text(annotation.child_by_field_name("name")).split(".")[-1])
                if annotations & SETUP_NAMES or name in {"setUp", "tearDown"}:
                    result.append(method)
        return result


class JavaFile:
    def __init__(self, path, code, parser):
        self.path = path
        self.data = code.encode("utf-8")
        self.root = parser.parse(self.data).root_node
        self.package = ""
        self.imports = []
        self.static_imports = []
        self.classes = []
        for node in self.root.named_children:
            if node.type == "package_declaration":
                names = [n for n in node.named_children if n.type in {"identifier", "scoped_identifier"}]
                if names:
                    self.package = self.text(names[-1])
            elif node.type == "import_declaration":
                names = [n for n in node.named_children if n.type in {"identifier", "scoped_identifier"}]
                if not names:
                    continue
                value = self.text(names[0])
                if any(n.type == "asterisk" for n in node.named_children):
                    value += ".*"
                if any(n.type == "static" for n in node.children):
                    self.static_imports.append(value)
                else:
                    self.imports.append(value)
            elif node.type in CLASS_NODES:
                self.add_class(node, self.package)

    def text(self, node):
        return self.data[node.start_byte:node.end_byte].decode("utf-8") if node else ""

    def add_class(self, node, prefix):
        name = self.text(node.child_by_field_name("name"))
        cls = JavaClass(self, node, name, ".".join(filter(None, [prefix, name])))
        self.classes.append(cls)
        body = node.child_by_field_name("body")
        members = list(body.named_children) if body else []
        for member in members:
            if member.type == "enum_body_declarations":
                members.extend(member.named_children)
            elif member.type in CLASS_NODES:
                self.add_class(member, cls.qualified_name)
            elif member.type in {"field_declaration", "constant_declaration"}:
                cls.fields.append(member)
            elif member.type == "method_declaration":
                cls.methods[self.text(member.child_by_field_name("name"))].append(member)
            elif member.type in {"constructor_declaration", "compact_constructor_declaration"}:
                cls.constructors.append(member)


class Repository:
    def __init__(self, folder, parser, module=""):
        self.folder = folder
        self.parser = parser
        self.module = normalise_path(module)
        self.paths = sorted(path for path in list_files(folder) if path.endswith(".java"))
        prefetch(folder, ".java")
        self.by_name = defaultdict(list)
        for path in self.paths:
            self.by_name[PurePosixPath(path).stem].append(path)
        self.files = {}
        self.failures = {}
        self.resolutions = {}
        self.test_sources = set()
        self.implementations = None

    def source(self, path):
        if path not in self.files and path not in self.failures:
            try:
                self.files[path] = JavaFile(path, read_file(self.folder, path), self.parser)
            except Exception as error:
                self.failures[path] = f"cannot read or parse {path}: {one_line(error)}"
        return self.files.get(path)

    def preferred(self, classes, source):
        if not classes:
            return None
        source_root = source.path.split("/src/", 1)[0] if "/src/" in source.path else ""

        def rank(cls):
            path = cls.source.path
            return (bool(source_root and path.startswith(source_root + "/")),
                    bool(self.module and path.startswith(self.module + "/")))

        best = max(rank(cls) for cls in classes)
        choices = [cls for cls in classes if rank(cls) == best]
        return choices[0] if len(choices) == 1 else None

    def qualified(self, name, source, production):
        parts = name.split(".")
        matches = []
        for part in parts:
            for path in self.by_name.get(part, []):
                if production and (is_test_file(path) or path in self.test_sources):
                    continue
                candidate = self.source(path)
                if candidate:
                    matches.extend(cls for cls in candidate.classes if cls.qualified_name == name)
        return self.preferred(list(dict.fromkeys(matches)), source)

    def resolve(self, name, source, owner=None, production=True):
        name = base_type(name)
        key = (name, source.path, owner.qualified_name if owner else "", production)
        if key in self.resolutions:
            return self.resolutions[key]
        self.resolutions[key] = None
        if not name or name in {"var", "void", "boolean", "byte", "char", "short", "int", "long", "float", "double"}:
            return None
        first, _, rest = name.partition(".")
        explicit = []
        for imported in source.imports + source.static_imports:
            if imported.rsplit(".", 1)[-1] == first:
                explicit.append(imported + ("." + rest if rest else ""))
        lexical = []
        if owner:
            prefix = owner.qualified_name
            while prefix != source.package and prefix:
                lexical.append(prefix + "." + name)
                prefix = prefix.rpartition(".")[0]
        same_package = ".".join(filter(None, [source.package, name]))
        wildcards = [value[:-1] + name for value in source.imports + source.static_imports if value.endswith(".*")]
        direct = [name] if "." in name else []
        for group in (direct, lexical, explicit, [same_package], wildcards):
            matches = [self.qualified(value, source, production) for value in group]
            matches = list(dict.fromkeys(cls for cls in matches if cls))
            if matches:
                result = matches[0] if len(matches) == 1 else None
                self.resolutions[key] = result
                return result
            if group is explicit and explicit:
                return None
        return None

    def implementation(self, cls):
        if self.implementations is None:
            self.implementations = defaultdict(set)
            for path in self.paths:
                if is_test_file(path) or path in self.test_sources:
                    continue
                source = self.source(path)
                for candidate in source.classes if source else []:
                    if candidate.is_abstract() or candidate.node.type == "annotation_type_declaration":
                        continue
                    self.implementations[candidate.name].add(candidate)
                    superclass = candidate.node.child_by_field_name("superclass")
                    interfaces = candidate.node.child_by_field_name("interfaces")
                    parents = list(superclass.named_children) if superclass else []
                    if interfaces and interfaces.named_children:
                        parents += list(interfaces.named_children[0].named_children)
                    for parent in parents:
                        base = self.resolve(source.text(parent), source, candidate)
                        if base:
                            self.implementations[base].add(candidate)
        matches = (self.implementations[cls] | self.implementations[cls.name + "Impl"]
                   | self.implementations["Default" + cls.name])
        return next(iter(matches)) if len(matches) == 1 else None


def test_paths(repo, candidate):
    supplied = normalise_path(candidate.get("test_file"))
    if supplied and supplied in repo.paths:
        return [supplied]
    names = set(candidate["test_class"].replace("$", ".").split("."))
    paths = [path for name in names for path in repo.by_name.get(name, [])
             if not repo.module or path.startswith(repo.module + "/")]
    return sorted(set(paths), key=lambda path: ("/src/test/" not in "/" + path, not is_test_file(path), path))


def method_body(source, method):
    return source.text(method.child_by_field_name("body") or method)


def normalise_code(code):
    return re.sub(r"\s+", "", code)


def known_body(code, parser, method_name):
    source = JavaFile("known.java", "class Known {\n" + code + "\n}", parser)
    for cls in source.classes:
        if method_name in cls.methods:
            return normalise_code(method_body(source, cls.methods[method_name][0]))
    return normalise_code(code)


def find_test(candidate, parser):
    known = candidate.get("known_test_code")
    expected = known_body(known, parser, candidate["test_method"]) if known else None
    wanted = candidate["test_class"].replace("$", ".")
    best = None
    errors = []
    for sha in candidate["commit_shas"]:
        try:
            folder = fetch_commit(candidate["repo_url"], sha, checkout=False)
            repo = Repository(folder, parser, candidate.get("module"))
            for path in test_paths(repo, candidate):
                source = repo.source(path)
                if not source:
                    continue
                for cls in source.classes:
                    if cls.qualified_name != wanted and not cls.qualified_name.endswith("." + wanted):
                        continue
                    for method in cls.methods.get(candidate["test_method"], []):
                        ratio = None
                        if expected is not None:
                            actual = normalise_code(method_body(source, method))
                            ratio = difflib.SequenceMatcher(None, expected, actual, autojunk=False).ratio()
                        found = (repo, cls, method, sha, ratio)
                        if best is None or (ratio is not None and ratio > best[-1]):
                            best = found
                        if expected is None:
                            return found, []
            errors.extend(repo.failures.values())
            if not best and any(source.root.has_error for source in repo.files.values()):
                errors.append(f"{sha}: syntax errors in candidate test files")
        except Exception as error:
            errors.append(f"{sha}: {one_line(error)}")
    return best, errors


def called_helpers(cls, methods):
    names = set()
    for method in methods:
        for node in walk(method):
            if node.type != "method_invocation":
                continue
            receiver = cls.source.text(node.child_by_field_name("object"))
            if receiver in {"", "this", cls.name, cls.qualified_name}:
                names.add(cls.source.text(node.child_by_field_name("name")))
    return [method for name in sorted(names) for method in cls.methods.get(name, [])]


def unique_nodes(nodes):
    return list({node.start_byte: node for node in nodes}.values())


def test_context(repo, cls, method):
    providers = []
    provider_names = set()
    for methods in cls.methods.values():
        for member in methods:
            modifiers = next((n for n in member.named_children if n.type == "modifiers"), None)
            for annotation in modifiers.named_children if modifiers else []:
                name = cls.source.text(annotation.child_by_field_name("name")).split(".")[-1]
                if name == "Parameters":
                    providers.append(member)
                elif name == "MethodSource" and member == method:
                    names = [cls.source.text(n)[1:-1] for n in walk(annotation) if n.type == "string_literal"]
                    provider_names.update(names or [cls.source.text(method.child_by_field_name("name"))])
    providers += [member for name in sorted(provider_names) for member in cls.methods.get(name, [])]
    seeds = [method] + cls.setup_methods() + cls.constructors + providers
    selected = unique_nodes(seeds + cls.fields + called_helpers(cls, seeds))
    references = {cls.source.text(n) for root in selected for n in walk(root)
                  if n.type in {"identifier", "type_identifier"}}
    body = cls.node.child_by_field_name("body")
    selected += [n for n in body.named_children if n.type in CLASS_NODES
                 and cls.source.text(n.child_by_field_name("name")) in references]
    contexts = [(cls, selected)]
    superclass = cls.node.child_by_field_name("superclass")
    if superclass and superclass.named_children:
        parent = repo.resolve(cls.source.text(superclass.named_children[-1]), cls.source, cls, production=False)
        if parent:
            setup = parent.setup_methods()
            contexts.append((parent, unique_nodes(parent.fields + setup + called_helpers(parent, setup))))
    return contexts


def class_snippet(cls, nodes, prefix):
    if not nodes:
        return ""
    body = cls.node.child_by_field_name("body")
    header = cls.source.data[cls.node.start_byte:body.start_byte].decode("utf-8").rstrip()
    return prefix + "\n" + header + " {\n" + "\n\n".join(cls.source.text(node) for node in nodes) + "\n}"


def declarations(source, nodes):
    result = []
    for root in nodes:
        for node in walk(root):
            type_node = node.child_by_field_name("type")
            if not type_node:
                continue
            if node.type in {"field_declaration", "constant_declaration", "local_variable_declaration"}:
                for declaration in node.named_children:
                    if declaration.type == "variable_declarator":
                        result.append((source.text(declaration.child_by_field_name("name")),
                                       source.text(type_node), declaration.child_by_field_name("value")))
            elif node.type in {"formal_parameter", "spread_parameter", "catch_formal_parameter", "enhanced_for_statement"}:
                name_node = node.child_by_field_name("name")
                if name_node:
                    result.append((source.text(name_node), source.text(type_node), None))
    return result


class ProductionCode:
    def __init__(self, repo):
        self.repo = repo
        self.classes = {}
        self.methods = defaultdict(set)
        self.constructed = set()
        self.direct = set()

    def resolve(self, name, owner):
        cls = self.repo.resolve(name, owner.source, owner)
        if cls:
            self.classes[(cls.source.path, cls.qualified_name)] = cls
        return cls

    def declaring_class(self, cls, name):
        for depth in range(3):
            if name in cls.methods:
                return cls
            superclass = cls.node.child_by_field_name("superclass")
            if depth == 2 or not superclass or not superclass.named_children:
                break
            cls = self.resolve(cls.source.text(superclass.named_children[-1]), cls)
            if not cls:
                break
        return None

    def expression_type(self, node, owner, variables, depth=0):
        if node is None or depth > 12:
            return None
        source = owner.source
        value = source.text(node)
        if node.type in {"identifier", "this"}:
            if value in variables:
                return variables[value]
            return self.resolve(value, owner)
        if node.type in {"object_creation_expression", "cast_expression"}:
            return self.resolve(source.text(node.child_by_field_name("type")), owner)
        if node.type == "parenthesized_expression" and node.named_children:
            return self.expression_type(node.named_children[0], owner, variables, depth + 1)
        if node.type == "field_access":
            receiver = node.child_by_field_name("object")
            field_name = source.text(node.child_by_field_name("field"))
            if source.text(receiver) in {"this", "super"}:
                return variables.get("this." + field_name, variables.get(field_name))
            cls = self.expression_type(receiver, owner, variables, depth + 1)
            if cls:
                for name, type_name, _ in declarations(cls.source, cls.fields):
                    if name == field_name:
                        return self.resolve(type_name, cls)
            return self.resolve(value, owner)
        if node.type == "method_invocation":
            cls = self.call_owner(node, owner, variables, depth + 1)
            if cls:
                name = source.text(node.child_by_field_name("name"))
                cls = self.declaring_class(cls, name)
                types = {self.resolve(cls.source.text(method.child_by_field_name("type")), cls)
                         for method in cls.methods.get(name, [])} if cls else set()
                types.discard(None)
                if len(types) == 1:
                    return types.pop()
        return None

    def call_owner(self, node, owner, variables, depth=0):
        receiver = node.child_by_field_name("object")
        if receiver:
            return self.expression_type(receiver, owner, variables, depth + 1)
        name = owner.source.text(node.child_by_field_name("name"))
        if name in owner.methods:
            return None
        matches = []
        for imported in owner.source.static_imports:
            class_name, _, member = imported.rpartition(".")
            if member in {name, "*"}:
                cls = self.resolve(class_name, owner)
                if cls and self.declaring_class(cls, name):
                    matches.append(cls)
        matches = list(dict.fromkeys(matches))
        return matches[0] if len(matches) == 1 else None

    def variables(self, owner, nodes, inherited):
        variables = dict(inherited)
        fields = declarations(owner.source, owner.fields)
        for name, type_name, value in fields + declarations(owner.source, nodes):
            cls = self.resolve(type_name, owner)
            if type_name == "var" and value:
                cls = self.expression_type(value, owner, variables)
            variables[name] = cls
        for name, type_name, value in fields:
            variables["this." + name] = self.resolve(type_name, owner)
        return variables

    def collect(self, contexts):
        test_method = contexts[0][1][0]
        inherited = {}
        if len(contexts) > 1:
            parent, nodes = contexts[1]
            inherited = self.variables(parent, [], {})
        pending = []
        for owner, nodes in contexts:
            for root in nodes:
                for name in type_names(owner.source, root):
                    self.resolve(name, owner)
                variables = self.variables(owner, [root], inherited if owner == contexts[0][0] else {})
                for node in walk(root):
                    if node.type == "object_creation_expression":
                        cls = self.resolve(owner.source.text(node.child_by_field_name("type")), owner)
                        if cls:
                            self.constructed.add(cls)
                    elif node.type == "method_invocation":
                        pending.append((owner, node, variables))
        unresolved = []
        for owner, node, variables in pending:
            name = owner.source.text(node.child_by_field_name("name"))
            cls = self.call_owner(node, owner, variables)
            if cls:
                self.methods[cls].add(name)
                if owner == contexts[0][0] and test_method.start_byte <= node.start_byte < test_method.end_byte:
                    self.direct.add(cls)
            else:
                receiver = owner.source.text(node.child_by_field_name("object"))
                if not (receiver in {"", "this", owner.name, owner.qualified_name} and name in owner.methods):
                    unresolved.append(name)
        for name in unresolved:
            matches = [cls for cls in self.classes.values() if name in cls.methods]
            if len(matches) == 1:
                self.methods[matches[0]].add(name)
        for cls in list(self.classes.values()):
            if cls.is_abstract():
                implementation = self.repo.implementation(cls)
                if implementation:
                    self.classes[(implementation.source.path, implementation.qualified_name)] = implementation
                    self.methods[implementation].update(self.methods[cls])
                    if cls in self.direct:
                        self.direct.add(implementation)
        for cls in list(self.classes.values()):
            for name in sorted(self.methods[cls]):
                declaring = self.declaring_class(cls, name)
                if declaring:
                    self.methods[declaring].add(name)
                    if cls in self.direct:
                        self.direct.add(declaring)
        chunks = []
        paths = []
        ordered = sorted(self.classes.items(), key=lambda item: (
            item[1] not in self.direct, not bool(self.methods[item[1]]), item[0]))
        for key, cls in ordered:
            methods = [method for name in sorted(self.methods[cls]) for method in cls.methods.get(name, [])]
            constructors = cls.constructors if cls in self.constructed else []
            references = {cls.source.text(n) for root in methods + constructors for n in walk(root)
                          if n.type == "identifier"}
            fields = [node for node in cls.fields if any(name in references
                      for name, _, _ in declarations(cls.source, [node]))]
            nodes = unique_nodes(methods + constructors + fields)
            if nodes:
                chunks.append(class_snippet(cls, nodes, "// " + cls.source.path))
            paths.append(cls.source.path)
        return "\n\n".join(chunks), sorted(set(paths))


def clean_code(code):
    code, removed = strip_leaks(code, "//")
    code, truncated = cap_lines(code, MAX_CODE_LINES)
    if truncated:
        code = code.removesuffix("# ... truncated") + "// ... truncated"
    return code, removed, truncated


def one_line(value):
    return " ".join(str(value).split())


def empty_record(candidate):
    values = {
        "id": candidate.get("id"), "test_file": candidate.get("test_file"),
        "test_name": f"{candidate.get('test_class', '')}.{candidate.get('test_method', '')}",
        "commit_sha": None, "test_code": "", "code": "", "cut_method": "static",
        "truncated": False, "leak_markers": [], "n_lines_test": 0, "n_lines_code": 0,
    }
    record = {name: values[name] for name in FIELDS if name in values}
    record.update(match_ratio=None, resolved_classes=[])
    return record


def extract(candidate: dict) -> dict:
    record = empty_record(candidate)
    try:
        for key in ("id", "repo_url", "test_class", "test_method", "commit_shas"):
            if not candidate.get(key) and candidate.get(key) != 0:
                raise ValueError(f"missing {key}")
        if not isinstance(candidate["commit_shas"], list):
            raise ValueError("commit_shas must be a list")
        parser = Parser(Language(tree_sitter_java.language()))
        found, errors = find_test(candidate, parser)
        if not found:
            record["problem"] = "test method not found" + (": " + "; ".join(dict.fromkeys(errors)) if errors else "")
            return record
        repo, cls, method, sha, ratio = found
        record.update(test_file=cls.source.path, commit_sha=sha, match_ratio=ratio)
        contexts = test_context(repo, cls, method)
        repo.test_sources.update(owner.source.path for owner, _ in contexts)
        test_code = "\n\n".join(class_snippet(owner, nodes, "// class " + owner.qualified_name)
                                 for owner, nodes in contexts if nodes)
        production = ProductionCode(repo)
        code, paths = production.collect(contexts)
        record["resolved_classes"] = paths
        record["test_code"], test_removed, test_truncated = clean_code(test_code)
        record["code"], code_removed, code_truncated = clean_code(code)
        record["truncated"] = test_truncated or code_truncated
        record["leak_markers"] = test_removed + code_removed
        record["n_lines_test"] = len(record["test_code"].splitlines())
        record["n_lines_code"] = len(record["code"].splitlines())
        problems = []
        if not code:
            problems.append("no production members resolved from test types, imports and calls")
        sources = {owner.source for owner, _ in contexts} | {owner.source for owner in production.classes.values()}
        for source in sorted(sources, key=lambda source: source.path):
            if source.root.has_error:
                problems.append(f"Java syntax errors in {source.path}; extraction may be incomplete")
        problems.extend(repo.failures.values())
        if problems:
            record["problem"] = "; ".join(dict.fromkeys(problems))
    except Exception as error:
        record["problem"] = one_line(error)
    return record


def completed_ids(path):
    result = set()
    if path.exists():
        with path.open(encoding="utf-8") as saved:
            for number, line in enumerate(saved, 1):
                if not line.strip():
                    continue
                try:
                    result.add(json.loads(line)["id"])
                except (ValueError, KeyError, TypeError) as error:
                    print(f"output line {number}: {one_line(error)}", file=sys.stderr)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="candidate records in JSONL format")
    parser.add_argument("output", type=Path, help="append extracted records, skipping saved ids")
    args = parser.parse_args()
    if args.candidates.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    done = completed_ids(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if args.output.exists() and args.output.stat().st_size:
        with args.output.open("rb") as saved:
            saved.seek(-1, 2)
            needs_newline = saved.read(1) != b"\n"
    with args.candidates.open(encoding="utf-8") as candidates, args.output.open("a", encoding="utf-8") as output:
        if needs_newline:
            output.write("\n")
        for number, line in enumerate(candidates, 1):
            if not line.strip():
                continue
            test_id = f"input line {number}"
            try:
                candidate = json.loads(line)
                test_id = candidate["id"]
                if test_id in done:
                    continue
                record = extract(candidate)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                done.add(test_id)
                if record.get("problem"):
                    print(f"{one_line(test_id)}: {one_line(record['problem'])}", file=sys.stderr)
            except Exception as error:
                print(f"{one_line(test_id)}: {one_line(error)}", file=sys.stderr)


if __name__ == "__main__":
    main()
