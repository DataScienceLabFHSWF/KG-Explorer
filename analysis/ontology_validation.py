"""Offline review of a curated ontology and optional SHACL validation."""
from __future__ import annotations

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax import SAXException

from rdflib import Graph, URIRef
from rdflib.exceptions import ParserError
from rdflib.namespace import OWL, RDF, RDFS, SH

from analysis.ontology_conformance import (
    Issue,
    Ontology,
    check_ontology_structure,
    project_ontology,
    write_outputs,
)

logger = logging.getLogger(__name__)
_FORMATS = {".ttl": "turtle", ".nt": "nt", ".rdf": "xml", ".owl": "xml"}


def _read_graph(path: Path) -> Graph:
    fmt = _FORMATS.get(path.suffix.lower())
    if not fmt:
        raise ValueError(f"{path}: use Turtle (.ttl), N-Triples (.nt), or RDF/XML (.rdf/.owl)")
    try:
        graph = Graph().parse(path.resolve(strict=True), format=fmt)
    except (OSError, SyntaxError, ParserError, SAXException) as exc:
        raise ValueError(f"Cannot read RDF from {path}: {exc}") from exc
    imports = sorted({str(iri) for iri in graph.objects(None, OWL.imports)})
    if imports:
        raise ValueError(f"{path}: unresolved owl:imports: {', '.join(imports)}. "
                         "Supply a merged local graph with the import declarations removed.")
    if not graph:
        raise ValueError(f"{path}: the RDF graph is empty")
    return graph


def _named_class_checks(graph: Graph, onto: Ontology, data: Graph | None,
                        term_id=str) -> list[Issue]:
    thing, nothing = term_id(OWL.Thing), term_id(OWL.Nothing)

    def shown(cls: str) -> str:
        return f"<{cls}>" if term_id is str else cls
    # Keep explicit equivalences out of the asserted-subclass cycle lint.
    hierarchy = Ontology(onto.labels, {c: set(ps) for c, ps in onto.parents.items()},
                         onto.properties, onto.disjoint, onto.top)
    named_classes = set(onto.labels) | {c for pair in onto.disjoint for c in pair} | {thing}
    for left, right in graph.subject_objects(OWL.equivalentClass):
        if isinstance(left, URIRef) and isinstance(right, URIRef):
            a, b = term_id(left), term_id(right)
            hierarchy.parents.setdefault(a, set()).add(b)
            hierarchy.parents.setdefault(b, set()).add(a)
            named_classes.update((a, b))

    def conflict(types: set[str]) -> str | None:
        if nothing in types:
            return f"entails membership in {shown(nothing)}"
        for pair in sorted(tuple(sorted(p)) for p in onto.disjoint):
            if all(cls in types for cls in pair):
                return "requires membership in disjoint classes " + ", ".join(
                    shown(cls) for cls in pair
                )
        return None

    closure = {cls: hierarchy.ancestors(cls) | {thing} for cls in named_classes | {nothing}}
    issues = []
    for cls in sorted(named_classes - {nothing}):
        evidence = conflict(closure[cls])
        if evidence:
            issues.append(Issue(
                "ontology", "unsatisfiable_named_class", 1.0, subject=cls, evidence=evidence,
                question="Which subclass, equivalence, or disjointness axiom should change?",
                level="error",
            ))

    asserted_types = defaultdict(set)
    for source in (graph, data):
        if source is not None:
            for entity, cls in source.subject_objects(RDF.type):
                if term_id(cls) in closure:
                    asserted_types[entity].update(closure[term_id(cls)])
    for entity, types in asserted_types.items():
        evidence = conflict(types)
        if evidence:
            issues.append(Issue(
                "fallacy", "inconsistent_asserted_types", 1.0, subject=term_id(entity),
                evidence=evidence, question="Which type assertion or ontology axiom is incorrect?",
                level="error",
            ))
    return issues


def _shacl_checks(data: Graph, shapes: Graph, inference: str,
                  ontology: Graph | None) -> tuple[bool, list[Issue]]:
    from pyshacl import validate
    from pyshacl.errors import ReportableRuntimeError

    explicit_targets = (SH.targetClass, SH.targetNode, SH.targetSubjectsOf, SH.targetObjectsOf)
    if not any((None, target, None) in shapes for target in explicit_targets) and not any(
        (shape, RDF.type, RDFS.Class) in shapes
        for kind in (SH.NodeShape, SH.PropertyShape) for shape in shapes.subjects(RDF.type, kind)
    ):
        raise ValueError("The SHACL graph has no standard targets; check --shapes.")

    try:
        conforms, report, _ = validate(
            data, shacl_graph=shapes, ont_graph=ontology, inference=inference, meta_shacl=True,
        )
    except (ReportableRuntimeError, ValueError) as exc:
        raise ValueError(f"SHACL validation could not run: {exc}") from exc
    if not isinstance(report, Graph):
        raise ValueError(f"SHACL validation could not run: {report}")

    issues = []
    for result in set(report.objects(None, SH.result)):
        level = report.value(result, SH.resultSeverity)
        blocking = level not in (SH.Warning, SH.Info)
        messages = sorted({str(m) for m in report.objects(result, SH.resultMessage)})
        shape = report.value(result, SH.sourceShape)
        component = report.value(result, SH.sourceConstraintComponent)
        issues.append(Issue(
            "conformance", "shacl_result", 1.0 if blocking else 0.5,
            subject=str(report.value(result, SH.focusNode, default="")),
            relation=str(report.value(result, SH.resultPath, default="")),
            obj=str(report.value(result, SH.value, default="")),
            evidence=f"{level}; shape {shape}; constraint {component}: {'; '.join(messages)}",
            question="Should the assertion be corrected, completed, or the shape revised?",
            level="error" if blocking else "warning",
        ))
    return bool(conforms), issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--data", type=Path, help="Optional RDF snapshot to check alongside the ontology")
    parser.add_argument("--shapes", type=Path, help="SHACL graph; targets --data, or the ontology if omitted")
    parser.add_argument("--inference", choices=("none", "rdfs"), default="none",
                        help="SHACL entailment regime (default: none)")
    parser.add_argument("--output-dir", type=Path, default=Path("output") / "ontology_validation")
    parser.add_argument("--fail-on", choices=("error", "warning", "never"), default="error")
    args = parser.parse_args(argv)
    if args.inference != "none" and args.shapes is None:
        parser.error("--inference requires --shapes")
    try:
        graph = _read_graph(args.ontology)
        data = _read_graph(args.data) if args.data else None
        onto = project_ontology(graph, use_iris=True)
        issues = check_ontology_structure(onto, show_iris=True)
        issues.extend(_named_class_checks(graph, onto, data))
        shacl = None
        if args.shapes:
            shapes = _read_graph(args.shapes)
            conforms, results = _shacl_checks(
                graph if data is None else data, shapes, args.inference,
                graph if data is not None and args.inference == "rdfs" else None,
            )
            issues.extend(results)
            shacl = {"conforms": conforms, "inference": args.inference, "results": len(results)}
        issues.sort(key=lambda i: (-i.severity, i.kind, i.subject, i.relation, i.obj, i.evidence))
        counts = Counter(i.level for i in issues)
        summary = {
            "mode": "curated",
            "inputs": {name: str(p.resolve()) if p else None for name, p in
                       (("ontology", args.ontology), ("data", args.data), ("shapes", args.shapes))},
            "issues_by_kind": dict(Counter(i.kind for i in issues)),
            "issues_by_level": dict(counts),
            "shacl": shacl,
        }
        paths = write_outputs(issues, summary, args.output_dir, top_n=None)
    except (ImportError, OSError, SyntaxError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    print(f"Ontology review: {counts['error']} errors, {counts['warning']} warnings. "
          f"Reports: {paths['json']}, {paths['csv']}")
    return int(args.fail_on != "never" and (
        counts["error"] > 0 or (args.fail_on == "warning" and counts["warning"] > 0)
    ))


if __name__ == "__main__":
    raise SystemExit(main())
