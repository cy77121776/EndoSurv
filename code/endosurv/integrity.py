import argparse
import ast
import hashlib
import io
import json
import logging
import tokenize
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


@dataclass(frozen=True)
class FileDigest:
    relative: str
    sha256: str
    size: int
    effective_python_lines: int


@dataclass(frozen=True)
class Definition:
    module: str
    name: str
    start: int
    end: int


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def line_count(content: bytes) -> int:
    excluded = {
        tokenize.COMMENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.NL,
        tokenize.NEWLINE,
    }
    covered = set()
    for token in tokenize.tokenize(io.BytesIO(content).readline):
        if token.type == tokenize.COMMENT:
            raise ValueError("Source comments detected")
        if token.type in excluded:
            continue
        if token.type == tokenize.OP and token.string in "([{,}])":
            continue
        covered.add(token.start[0])
    return len(covered)


def definitions(tree: ast.Module, module: str) -> Iterator[Definition]:
    for statement in tree.body:
        if isinstance(statement, (ast.ClassDef, ast.FunctionDef)):
            yield Definition(
                module, statement.name, statement.lineno, statement.end_lineno or statement.lineno
            )
        if isinstance(statement, ast.ClassDef):
            for method in statement.body:
                if isinstance(method, ast.FunctionDef):
                    yield Definition(
                        module,
                        statement.name + "." + method.name,
                        method.lineno,
                        method.end_lineno or method.lineno,
                    )


def execution_checks(tree: ast.Module, module: str) -> dict[str, str]:
    bodies: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Pass):
            raise ValueError(f"Empty statement in {module}")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            raise ValueError(f"Unused expression in {module}")
        if isinstance(node, (ast.If, ast.While)) and isinstance(node.test, ast.Constant):
            raise ValueError(f"Constant conditional in {module}")
        if (
            isinstance(node, ast.Raise)
            and isinstance(node.exc, ast.Name)
            and node.exc.id == "NotImplementedError"
        ):
            raise ValueError(f"Unimplemented branch in {module}")
        if not isinstance(node, ast.FunctionDef):
            continue
        if len(node.body) == 1 and isinstance(node.body[0], ast.Return) and node.body[0].value is None:
            raise ValueError(f"Empty function in {module}")
        if (node.end_lineno or node.lineno) - node.lineno < 6:
            continue
        normalized = ast.Module(body=node.body, type_ignores=[])
        signature = sha(ast.dump(normalized, include_attributes=False).encode())
        label = f"{module}.{node.name}"
        if signature in bodies:
            raise ValueError(f"Duplicate function bodies {label} and {bodies[signature]}")
        bodies[signature] = label
    return bodies


def module_graph(trees: dict[str, ast.Module]) -> dict[str, list[str]]:
    edges: dict[str, set[str]] = {m: set() for m in trees}
    for name, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                imported = node.module or "__init__"
                if imported not in trees:
                    raise ValueError(f"Unknown internal module {imported}")
                edges[name].add(imported)
    reached: set[str] = set()
    pending = ["experiments", "integrity"]
    while pending:
        current = pending.pop()
        if current in reached:
            continue
        reached.add(current)
        pending.extend(edges[current] - reached)
    unused = trees.keys() - reached
    if unused:
        raise ValueError(f"Unreachable internal modules {sorted(unused)}")
    return {name: sorted(targets) for name, targets in edges.items()}


def map_review(root: Path, symbols: dict[str, Definition]) -> int:
    document = json.loads((root / "claim_to_code.json").read_text())
    paper = json.loads((root / "study_record.json").read_text())
    if document["source_sha256"] != paper["source_sha256"]:
        raise ValueError("Inconsistent manuscript identity")
    covered = set()
    used = set()
    for entry in document["claims"]:
        identifier = entry["id"]
        if identifier in used:
            raise ValueError("Duplicate claim identifier")
        used.add(identifier)
        if not entry["location"] or not entry["claim"]:
            raise ValueError("Claim without source location or statement")
        if not entry["symbols"] and entry["status"] != "BLOCKED":
            raise ValueError("Implementation reference required")
        for ref in entry["symbols"]:
            if ref not in symbols:
                raise ValueError(f"Unresolved method reference {ref}")
        covered.update(entry.get("items", []))
    required = {f"table_{n}" for n in range(1, 7)}
    required.update(f"figure_{n}" for n in range(1, 5))
    required.update(("equation_1", "equation_2"))
    if required - covered:
        raise ValueError(f"Missing numbered items {sorted(required-covered)}")
    return len(used)


def dataset_review(root: Path) -> int:
    urls = (root / "dataset_urls.txt").read_text().splitlines()
    record = json.loads((root / "study_record.json").read_text())
    expected = [d for d in record["datasets"] if "link_line" in d]
    if len(set(urls)) != len(expected) or len(urls) != len(expected):
        raise ValueError("Incorrect number of official landing pages")
    for dataset in expected:
        index = dataset["link_line"] - 1
        parsed = urlsplit(urls[index])
        if parsed.netloc != "physionet.org" or parsed.scheme != "https" or parsed.query or parsed.fragment:
            raise ValueError("Unexpected dataset host or URL form")
        if parsed.path.strip("/").split("/")[-1] != dataset["version"]:
            raise ValueError("Dataset version mismatch")
    return len(urls)


def inventory(root: Path) -> Iterator[Path]:
    excluded = {".git", ".mypy_cache", ".ruff_cache", "__pycache__"}
    if not (root / "README.md").is_file():
        raise ValueError("Project introduction is missing")
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root)
        if excluded.intersection(relative.parts):
            continue
        if item.is_symlink():
            raise ValueError("Release cannot contain symbolic links")
        extra_document = item.suffix.lower() == ".md" and relative.as_posix() != "README.md"
        if item.name in (".github", "workflows") or extra_document:
            raise ValueError("Unexpected release layout")
        if item.is_dir() or relative.as_posix() == "integrity_manifest.json":
            continue
        if item.suffix in (".csv", ".gz", ".pt", ".log", ".pkl", ".npz", ".pdf", ".pyc"):
            raise ValueError("Remove study data or training artifacts before archiving")
        yield item


def fingerprints(root: Path) -> dict[str, Any]:
    files = []
    functions: dict[str, str] = {}
    definitions_by_name = {}
    modules = {}
    total = 0
    implementation = 0
    for path in inventory(root):
        data = path.read_bytes()
        relative = path.relative_to(root).as_posix()
        count = 0
        if path.suffix == ".py":
            if not relative.startswith("code/"):
                raise ValueError("Code outside source directory")
            count = line_count(data)
            tree = ast.parse(data)
            total += count
            signatures = execution_checks(tree, path.stem)
            duplicates = functions.keys() & signatures.keys()
            if duplicates:
                raise ValueError(f"Duplicated functions in {relative}")
            functions.update(signatures)
            if path.parent.name == "endosurv":
                modules[path.stem] = tree
                implementation += count
                for symbol in definitions(tree, path.stem):
                    definitions_by_name[symbol.module + "." + symbol.name] = symbol
        files.append(asdict(FileDigest(relative, sha(data), len(data), count)))
    if total < 4500:
        raise ValueError("Insufficient substantive source lines")
    claims = map_review(root, definitions_by_name)
    return {
        "algorithm": "SHA-256",
        "manifest_excludes_itself": True,
        "files": files,
        "line_count_rule": "Python tokens excluding blank lines, comments and delimiter-only lines",
        "effective_python_lines": total,
        "package_lines": implementation,
        "resolved_claims": claims,
        "dataset_pages": dataset_review(root),
        "module_dependencies": module_graph(modules),
        "definitions": {k: [v.start, v.end] for k, v in sorted(definitions_by_name.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="endosurv.integrity")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    current = fingerprints(root)
    manifest = root / "integrity_manifest.json"
    if args.write:
        manifest.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n")
    elif json.loads(manifest.read_text()) != current:
        raise ValueError("Distribution differs from the recorded manifest")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("%d files with %d resolved claims", len(current["files"]), current["resolved_claims"])


if __name__ == "__main__":
    main()
