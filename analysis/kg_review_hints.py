"""Ontology-aware review hints for any RDF ontology and knowledge graph.

Combines conformance checks with structural and topological signals and writes
a ranked, versioned list of questions for a domain expert. Nothing here
depends on the fusion pipeline or Neo4j: inputs are an OWL/RDFS ontology and an
RDF instance graph.

Optional *contexts* group entities that are stated together (documents,
sources, named graphs, events). Papers in the fusion KG are one such case. With
contexts, the tool can find higher-order gaps (entities discussed pairwise but
never together). Without contexts, it still runs the analyses that only need
typed relations.

Usage
-----
    python -m analysis.kg_review_hints --ontology onto.ttl --kg kg.ttl
    python -m analysis.kg_review_hints --ontology onto.ttl --kg kg.ttl \\
        --context-predicate ex:mentionedIn --graded ex:outperforms
    python -m analysis.kg_review_hints --ontology onto.ttl --kg kg.trig --named-graph-contexts

See ``docs/GAP_AND_FALLACY_MEASURES.md`` (section "Review hints for any KG").
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import Callable
from xml.sax import SAXException

import networkx as nx
import numpy as np
from rdflib import BNode, Dataset, Graph, Literal, URIRef
from rdflib.exceptions import ParserError
from rdflib.graph import DATASET_DEFAULT_GRAPH_ID
from rdflib.namespace import DC, DCTERMS, OWL, RDF, RDFS, SH, SKOS, XSD, NamespaceManager

from analysis.ontology_conformance import (
    _OWL_CHARACTERISTICS,
    Issue,
    KGView,
    Ontology,
    PropertySpec,
    _label,
    _local,
    _ontology_properties_between,
    _spreadsheet_text,
    _types_satisfy,
    check_class_pair_gaps,
    check_class_usage,
    check_domain_range,
    check_ontology_structure,
    check_relative_completeness,
    check_triple_plausibility,
    check_types_sdtype,
    check_uninstantiated_properties,
    project_ontology,
    summary_measures,
)
from analysis.ontology_validation import _named_class_checks, _read_graph

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "kg-review-hints/1"
_DATASET_FORMATS = {".trig": "trig", ".nq": "nquads"}
_SCHEMA_NAMESPACES = tuple(str(ns) for ns in (RDF, RDFS, OWL, XSD, SH))
_SCHEMA_TYPES = (
    OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty,
    RDF.Property, OWL.Ontology, OWL.Restriction, OWL.AllDisjointClasses, RDFS.Datatype,
    SH.NodeShape, SH.PropertyShape,
)
_SCHEMA_LINKS = (
    RDFS.subClassOf, OWL.equivalentClass, OWL.disjointWith, RDFS.domain, RDFS.range,
    RDFS.subPropertyOf, OWL.inverseOf, OWL.equivalentProperty,
)
DECISIONS = {
    "ontology": ["change_ontology", "accept_as_intended"],
    "fallacy": ["fix_kg", "change_ontology", "accept_as_intended"],
    "gap": ["fix_kg", "collect_evidence", "change_ontology", "no_relation_intended"],
}
# Literal-valued predicates from these vocabularies are treated as annotations
# when the ontology does not declare them.
_ANNOTATION_NAMESPACES = tuple(str(ns) for ns in (SKOS, DC, DCTERMS))
_LITERAL_RANGES = (RDFS.Literal, RDF.langString, RDF.PlainLiteral, RDF.XMLLiteral, RDF.HTML,
                   RDF.JSON, OWL.real, OWL.rational)
# Built-in datatype derivation (XSD 1.1 / OWL 2), so e.g. xsd:int satisfies xsd:integer.
_DATATYPE_BASE = {
    XSD.decimal: OWL.rational, OWL.rational: OWL.real,
    XSD.integer: XSD.decimal, XSD.long: XSD.integer, XSD.int: XSD.long, XSD.short: XSD.int,
    XSD.byte: XSD.short, XSD.nonNegativeInteger: XSD.integer,
    XSD.positiveInteger: XSD.nonNegativeInteger, XSD.unsignedLong: XSD.nonNegativeInteger,
    XSD.unsignedInt: XSD.unsignedLong, XSD.unsignedShort: XSD.unsignedInt,
    XSD.unsignedByte: XSD.unsignedShort, XSD.nonPositiveInteger: XSD.integer,
    XSD.negativeInteger: XSD.nonPositiveInteger, XSD.normalizedString: XSD.string,
    XSD.token: XSD.normalizedString, XSD.language: XSD.token, XSD.Name: XSD.token,
    XSD.NCName: XSD.Name, XSD.NMTOKEN: XSD.token, XSD.dateTimeStamp: XSD.dateTime,
    XSD.string: RDF.PlainLiteral, RDF.langString: RDF.PlainLiteral,
}


@dataclass
class DatatypeSpec:
    """A literal-valued property: named domains and datatype ranges (both intersected)."""
    name: str
    domains: list[str]
    ranges: list[URIRef]
    functional: bool
    complex_signature: bool = False


@dataclass
class Inputs:
    ontology_graph: Graph
    kg_graph: Graph
    onto: Ontology
    kg: KGView
    term: Callable[[object], str]
    contexts: dict[str, set[str]]
    same_as: list[tuple[str, str]]
    entity_labels: dict[str, str]
    undeclared_types: Counter
    undeclared_predicates: Counter
    complex_signatures: list[str]
    datatype_properties: dict[str, DatatypeSpec]
    literal_triples: list[tuple[str, str, Literal]]
    undeclared_literal_predicates: Counter
    property_kind_mismatches: list[tuple[str, str, str, str]]


# ── Loading ───────────────────────────────────────────────────────────────────

def _read_kg(path: Path) -> tuple[Graph, dict[str, list[tuple]]]:
    """Read triples, keeping named-graph membership for TriG and N-Quads."""
    fmt = _DATASET_FORMATS.get(path.suffix.lower())
    if fmt is None:
        return _read_graph(path), {}
    dataset = Dataset()
    try:
        dataset.parse(path.resolve(strict=True), format=fmt)
    except (OSError, SyntaxError, ParserError, SAXException, ValueError) as exc:
        raise ValueError(f"Cannot read RDF from {path}: {exc}") from exc
    graph = Graph()
    for prefix, ns in dataset.namespaces():
        graph.bind(prefix, ns, override=False)
    named: dict[str, list[tuple]] = defaultdict(list)
    for s, p, o, g in dataset.quads((None, None, None, None)):
        graph.add((s, p, o))
        gid = getattr(g, "identifier", g)
        if gid is not None and gid != DATASET_DEFAULT_GRAPH_ID:
            named[gid].append((s, p, o))
    if not graph:
        raise ValueError(f"{path}: the RDF graph is empty")
    return graph, named


def _make_namer(*graphs: Graph) -> Callable[[object], str]:
    """Stable, readable identifiers: CURIEs for bound prefixes, <IRI> otherwise."""
    nm = NamespaceManager(Graph(), bind_namespaces="core")
    for g in graphs:
        for prefix, ns in sorted(g.namespaces()):
            nm.bind(prefix, ns, override=False, replace=False)
    cache: dict[object, str] = {}

    def term(node) -> str:
        name = cache.get(node)
        if name is None:
            name = f"_:{node}" if isinstance(node, BNode) else nm.normalizeUri(node)
            cache[node] = name
        return name

    return term


def resolve_term(value: str, *graphs: Graph) -> URIRef:
    """Turn a CLI value (full IRI, <IRI>, or CURIE with a prefix from the inputs) into an IRI."""
    value = value.strip()
    if value.startswith("<") and value.endswith(">"):
        return URIRef(value[1:-1])
    prefix, sep, local = value.partition(":")
    if sep and not local.startswith("//"):
        for g in graphs:
            for bound, ns in g.namespaces():
                if bound == prefix:
                    return URIRef(str(ns) + local)
    if not sep:
        raise ValueError(f"'{value}' is neither an IRI nor a CURIE with a known prefix")
    return URIRef(value)


def _is_datatype_range(graph: Graph, node) -> bool:
    return (node in _LITERAL_RANGES or str(node).startswith(str(XSD))
            or (node, RDF.type, RDFS.Datatype) in graph)


def _checkable_datatype(node) -> bool:
    return node in _LITERAL_RANGES or node in _DATATYPE_BASE or str(node).startswith(str(XSD))


def project_property_declarations(graph: Graph, onto: Ontology, term: Callable[[object], str]
                                  ) -> dict[str, DatatypeSpec]:
    """Add plain ``rdf:Property`` relations to ``onto`` and return literal-valued properties.

    ``owl:DatatypeProperty`` and any ``rdf:Property`` whose range is a datatype
    are literal-valued. Other ``rdf:Property`` declarations are treated like
    object properties. Annotation properties are left out.
    """
    annotation = set(graph.subjects(RDF.type, OWL.AnnotationProperty))
    literal_valued = {p for p in graph.subjects(RDF.type, OWL.DatatypeProperty)
                      if isinstance(p, URIRef)}
    for p in set(graph.subjects(RDF.type, RDF.Property)):
        if not isinstance(p, URIRef) or p in annotation or p in literal_valued:
            continue
        if any(_is_datatype_range(graph, r) for r in graph.objects(p, RDFS.range)):
            literal_valued.add(p)
        elif term(p) not in onto.properties:
            dom, rng = (min((v for v in graph.objects(p, role) if v != OWL.Thing), default=None)
                        for role in (RDFS.domain, RDFS.range))
            onto.properties[term(p)] = PropertySpec(
                name=term(p), domain=term(dom) if dom is not None else None,
                range=term(rng) if rng is not None else None,
                characteristics={_OWL_CHARACTERISTICS[_local(t)] for t in graph.objects(p, RDF.type)
                                 if _local(t) in _OWL_CHARACTERISTICS},
            )

    specs = {}
    for p in sorted(literal_valued):
        domains = [d for d in graph.objects(p, RDFS.domain) if d != OWL.Thing]
        ranges = [r for r in graph.objects(p, RDFS.range) if r != RDFS.Literal]
        specs[term(p)] = DatatypeSpec(
            name=term(p),
            domains=sorted(term(d) for d in domains if isinstance(d, URIRef)),
            ranges=sorted(r for r in ranges if isinstance(r, URIRef) and _checkable_datatype(r)),
            functional=(p, RDF.type, OWL.FunctionalProperty) in graph,
            complex_signature=any(not isinstance(d, URIRef) for d in domains)
            or any(not (isinstance(r, URIRef) and _checkable_datatype(r)) for r in ranges),
        )
    return specs


def load_inputs(ontology_path: Path, kg_path: Path, *,
                context_predicates: tuple[str, ...] = (),
                member_predicates: tuple[str, ...] = (),
                named_graph_contexts: bool = False) -> Inputs:
    onto_graph = _read_graph(ontology_path)
    kg_graph, named = _read_kg(kg_path)
    if named_graph_contexts and not named:
        raise ValueError("--named-graph-contexts needs a TriG (.trig) or N-Quads (.nq) "
                         "file with at least one named graph")
    term = _make_namer(onto_graph, kg_graph)
    onto = project_ontology(onto_graph, term_id=term)
    datatype_properties = project_property_declarations(onto_graph, onto, term)

    data = onto_graph + kg_graph
    schema_nodes: set = set()
    for t in _SCHEMA_TYPES:
        schema_nodes.update(data.subjects(RDF.type, t))
    for link in _SCHEMA_LINKS:
        for s, o in data.subject_objects(link):
            schema_nodes.update((s, o))
    ctx_preds = [resolve_term(v, onto_graph, kg_graph) for v in context_predicates]
    member_preds = [resolve_term(v, onto_graph, kg_graph) for v in member_predicates]
    skip_predicates = set(data.subjects(RDF.type, OWL.AnnotationProperty))
    skip_predicates |= set(ctx_preds) | set(member_preds)

    def is_entity(node) -> bool:
        return (isinstance(node, URIRef) and node not in schema_nodes
                and not str(node).startswith(_SCHEMA_NAMESPACES))

    entity_types: dict[str, set[str]] = defaultdict(set)
    undeclared_types: Counter = Counter()
    for s, c in data.subject_objects(RDF.type):
        if not is_entity(s) or not isinstance(c, URIRef) or c in (OWL.NamedIndividual, OWL.Thing):
            continue
        if str(c).startswith(_SCHEMA_NAMESPACES):
            continue
        cid = term(c)
        entity_types[term(s)].add(cid)
        if cid not in onto.labels:
            undeclared_types[cid] += 1

    edges: list[tuple[str, str, str, float]] = []
    same_as: set[tuple[str, str]] = set()
    undeclared_predicates: Counter = Counter()
    literal_triples: list[tuple[str, str, Literal]] = []
    undeclared_literal_predicates: Counter = Counter()
    kind_mismatches: set[tuple[str, str, str, str]] = set()
    for s, p, o in data:
        if (not is_entity(s) or p == RDF.type or p in skip_predicates
                or str(p).startswith(_SCHEMA_NAMESPACES)):
            if p == OWL.sameAs and is_entity(s) and is_entity(o):
                same_as.add(tuple(sorted((term(s), term(o)))))
            continue
        pid = term(p)
        if isinstance(o, Literal):
            if pid in datatype_properties:
                literal_triples.append((term(s), pid, o))
            elif pid in onto.properties:
                kind_mismatches.add((term(s), pid, str(o)[:80], "object"))
            elif not str(p).startswith(_ANNOTATION_NAMESPACES):
                undeclared_literal_predicates[pid] += 1
            continue
        if not is_entity(o):
            continue
        if pid in datatype_properties:
            kind_mismatches.add((term(s), pid, term(o), "datatype"))
            continue
        edges.append((term(s), pid, term(o), 1.0))
        if pid not in onto.properties:
            undeclared_predicates[pid] += 1
    edges.sort()
    literal_triples.sort(key=lambda t: (t[0], t[1], str(t[2]), str(t[2].datatype),
                                        t[2].language or ""))

    contexts: dict[str, set[str]] = defaultdict(set)
    for pred in ctx_preds:
        found = False
        for e, c in data.subject_objects(pred):
            if is_entity(e) and isinstance(c, (URIRef, BNode)):
                contexts[term(c)].add(term(e))
                found = True
        if not found:
            raise ValueError(f"--context-predicate {term(pred)} links no entity to a context")
    for pred in member_preds:
        found = False
        for c, e in data.subject_objects(pred):
            if is_entity(e) and isinstance(c, (URIRef, BNode)):
                contexts[term(c)].add(term(e))
                found = True
        if not found:
            raise ValueError(f"--member-predicate {term(pred)} links no context to an entity")
    if named_graph_contexts:
        for gid, triples in named.items():
            members = {term(x) for s, _, o in triples for x in (s, o) if is_entity(x)}
            if members:
                contexts[term(gid)] |= members

    if not edges and not entity_types and not contexts and not literal_triples:
        raise ValueError(f"{kg_path}: no instance data (typed entities or entity-to-entity "
                         "triples) found")

    entity_labels: dict[str, str] = {}
    for s, lbl in sorted(data.subject_objects(RDFS.label), key=lambda x: (str(x[0]), str(x[1]))):
        if is_entity(s):
            entity_labels.setdefault(term(s), str(lbl))

    # Domains/ranges given as class expressions (e.g. owl:unionOf) cannot be
    # checked against named types, so they are left unconstrained.
    complex_signatures = sorted(
        [spec.name for spec in onto.properties.values()
         if any(v and v.startswith("_:") for v in (spec.domain, spec.range))]
        + [spec.name for spec in datatype_properties.values() if spec.complex_signature]
    )

    return Inputs(
        ontology_graph=onto_graph, kg_graph=kg_graph, onto=onto,
        kg=KGView(entity_types=dict(entity_types), edges=edges), term=term,
        contexts=dict(contexts), same_as=sorted(same_as), entity_labels=entity_labels,
        undeclared_types=undeclared_types, undeclared_predicates=undeclared_predicates,
        complex_signatures=complex_signatures, datatype_properties=datatype_properties,
        literal_triples=literal_triples,
        undeclared_literal_predicates=undeclared_literal_predicates,
        property_kind_mismatches=sorted(kind_mismatches),
    )


class _CachedOntology(Ontology):
    """Read-only ontology view with memoized superclass closures."""

    def ancestors(self, cls: str) -> set[str]:
        cache = self.__dict__.setdefault("_ancestor_cache", {})
        if cls not in cache:
            cache[cls] = frozenset(super().ancestors(cls))
        return set(cache[cls])


def _without_complex_signatures(onto: Ontology) -> Ontology:
    props = {}
    for name, spec in onto.properties.items():
        props[name] = type(spec)(
            name=spec.name,
            domain=None if spec.domain and spec.domain.startswith("_:") else spec.domain,
            range=None if spec.range and spec.range.startswith("_:") else spec.range,
            characteristics=set(spec.characteristics),
        )
    return _CachedOntology(onto.labels, onto.parents, props, onto.disjoint, onto.top)


# ── Shared helpers ────────────────────────────────────────────────────────────

def primary_types(kg: KGView, onto: Ontology) -> dict[str, str]:
    """Most specific asserted type per entity (ties broken by name for determinism)."""
    out = {}
    for ent, types in kg.entity_types.items():
        specific = [t for t in types if not any(t != u and t in onto.ancestors(u) for u in types)]
        out[ent] = min(specific or types)
    return out


def _schema_verdict(onto: Ontology, a: str | None, b: str | None) -> str:
    if not a or not b:
        return "an entity is untyped - type it first"
    allowed = sorted(set(_ontology_properties_between(onto, a, b)))
    if allowed:
        return f"KG gap: the ontology allows {allowed[:5]}"
    return "schema gap: no ontology property with a specific domain/range connects these classes"


def _cap_per_entity(candidates: list[tuple[float, tuple[str, ...], Issue]],
                    per_entity: int) -> list[Issue]:
    """Keep the strongest candidates while limiting how often one entity appears."""
    used: Counter = Counter()
    kept = []
    for _, members, issue in sorted(candidates, key=lambda c: (-c[0], c[1])):
        if any(used[m] >= per_entity for m in members):
            continue
        used.update(members)
        kept.append(issue)
    return kept


# ── Relation logic from declared property characteristics ───────────────────

def property_semantics(onto: Ontology, acyclic: tuple[str, ...] = ()) -> dict[str, set[str]]:
    """Characteristics per property; strict orders (transitive + asymmetric/irreflexive) are acyclic."""
    sem = {}
    for name, spec in onto.properties.items():
        chars = set(spec.characteristics)
        if "transitive" in chars and chars & {"asymmetric", "irreflexive"}:
            chars.add("acyclic")
        sem[name] = chars
    for prop in acyclic:
        sem.setdefault(prop, set()).add("acyclic")
    for chars in sem.values():
        if "acyclic" in chars:
            chars.add("irreflexive")
    return sem


def check_property_logic(kg: KGView, semantics: dict[str, set[str]],
                         same_as: list[tuple[str, str]] = (), max_cycles: int = 50) -> list[Issue]:
    canon = nx.utils.UnionFind()
    for a, b in same_as:
        canon.union(a, b)
    by_rel: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for s, rel, o, _ in kg.edges:
        by_rel[rel].append((s, o))

    issues: list[Issue] = []
    for rel in sorted(by_rel):
        chars = semantics.get(rel, set())
        pairs = sorted(set(by_rel[rel]))
        pair_set = set(pairs)
        if "irreflexive" in chars:
            for s, o in pairs:
                if s == o:
                    issues.append(Issue(
                        "fallacy", "self_loop", 0.9, subject=s, relation=rel, obj=o,
                        evidence=f"{rel} is irreflexive (declared or implied by a strict order)",
                        question=f"Can '{s}' be related to itself by {rel}? Likely a linking error.",
                    ))
        if "asymmetric" in chars:
            for s, o in pairs:
                if s < o and (o, s) in pair_set:
                    issues.append(Issue(
                        "fallacy", "asymmetry_violation", 0.85, subject=s, relation=rel, obj=o,
                        evidence=f"both '{s} {rel} {o}' and '{o} {rel} {s}' are asserted",
                        question=f"Which direction of {rel} between '{s}' and '{o}' is correct?",
                    ))
        if "acyclic" in chars:
            g = nx.DiGraph((s, o) for s, o in pairs if s != o)
            comps = [c for c in nx.strongly_connected_components(g)
                     if len(c) > 2 or (len(c) == 2 and "asymmetric" not in chars)]
            for comp in sorted(comps, key=lambda c: (-len(c), min(c)))[:max_cycles]:
                cycle = nx.find_cycle(g.subgraph(comp), source=min(comp))
                path = " -> ".join([cycle[0][0]] + [v for _, v in cycle])
                issues.append(Issue(
                    "fallacy", "relation_cycle", 0.8, subject=path, relation=rel,
                    evidence=f"{len(comp)} entities form a cycle in {rel}, which should be a "
                             "strict order",
                    question=f"Which {rel} statement in this cycle is wrong?",
                ))
        for kind, functional, position in (("functional_conflict", "functional", 0),
                                           ("inverse_functional_conflict",
                                            "inverse_functional", 1)):
            if functional not in chars:
                continue
            values: dict[str, set[str]] = defaultdict(set)
            for pair in pairs:
                key, value = pair[position], pair[1 - position]
                values[key].add(canon[value])
            for key, vals in sorted(values.items()):
                if len(vals) < 2:
                    continue
                shown = sorted(v for s, o in pairs for v in ((o,) if position == 0 else (s,))
                               if (s if position == 0 else o) == key)
                issues.append(Issue(
                    "fallacy", kind, 0.6, subject=key, relation=rel, obj=", ".join(shown),
                    evidence=f"{rel} is {functional.replace('_', ' ')} but '{key}' has "
                             f"{len(vals)} distinct values",
                    question="Are these values the same entity (merge or owl:sameAs), "
                             "or is one of them wrong?",
                ))
    return issues


# ── Literal values of datatype properties ─────────────────────────────────────

def _literal_datatype(lit: Literal) -> URIRef:
    if lit.language:
        return RDF.langString
    return lit.datatype or XSD.string


def _datatype_satisfies(datatype: URIRef, required: URIRef) -> bool:
    if required == RDFS.Literal:
        return True
    node = datatype
    while node is not None:
        if node == required:
            return True
        node = _DATATYPE_BASE.get(node)
    return False


def _literal_text(lit: Literal, term: Callable[[object], str]) -> str:
    text = str(lit)
    text = f'"{text[:60]}…"' if len(text) > 60 else f'"{text}"'
    if lit.language:
        return f"{text}@{lit.language}"
    return f"{text}^^{term(lit.datatype)}" if lit.datatype else text


def check_literal_values(inputs: Inputs, onto: Ontology) -> list[Issue]:
    """Domain, datatype, lexical form, and functionality of literal-valued properties."""
    term, kg, specs = inputs.term, inputs.kg, inputs.datatype_properties
    issues: list[Issue] = []
    values: dict[tuple[str, str], dict[tuple, Literal]] = defaultdict(dict)
    for s, pid, lit in inputs.literal_triples:
        spec = specs[pid]
        shown = _literal_text(lit, term)
        if lit.ill_typed:
            issues.append(Issue(
                "fallacy", "ill_typed_literal", 0.9, subject=s, relation=pid, obj=shown,
                evidence=f"'{lit}' is not a valid lexical form of {term(lit.datatype)}",
                question=f"Correct the value of '{pid}' on '{s}' or change its datatype.",
                level="error",
            ))
        types = kg.entity_types.get(s, set())
        for dom in spec.domains:
            if types and not _types_satisfy(types, dom, onto):
                issues.append(Issue(
                    "fallacy", "domain_violation", 0.8, subject=s, relation=pid, obj=shown,
                    evidence=f"{s} is {sorted(_label(onto, t) for t in types)}; "
                             f"domain requires {_label(onto, dom)}",
                    question=f"Is the value wrong, is '{s}' mistyped, or is the domain of "
                             f"'{pid}' too narrow?",
                ))
        datatype = _literal_datatype(lit)
        wrong = [term(r) for r in spec.ranges if not _datatype_satisfies(datatype, r)]
        if wrong:
            issues.append(Issue(
                "fallacy", "datatype_mismatch", 0.75, subject=s, relation=pid, obj=shown,
                evidence=f"value has datatype {term(datatype)}; range requires "
                         f"{' and '.join(wrong)}",
                question=f"Convert the value, or should the range of '{pid}' allow "
                         f"{term(datatype)}?",
            ))
        if spec.functional:
            value = lit.value if lit.value is not None and not lit.ill_typed else str(lit)
            # xsd:decimal and its derived integer types share one value space (owl:real).
            space = ("real" if isinstance(value, (int, Decimal)) and not isinstance(value, bool)
                     else type(value).__name__)
            key = (lit.language or "", space, value)
            values[(s, pid)].setdefault(key, lit)

    for (s, pid), distinct in sorted(values.items()):
        if len(distinct) < 2:
            continue
        shown = sorted(_literal_text(lit, term) for lit in distinct.values())
        issues.append(Issue(
            "fallacy", "functional_conflict", 0.7, subject=s, relation=pid, obj=", ".join(shown),
            evidence=f"{pid} is functional but '{s}' has {len(distinct)} distinct values",
            question="Which value is correct, or should the property allow several values?",
            level="error",
        ))

    for s, pid, obj, declared in inputs.property_kind_mismatches:
        expected, got = (("an entity", "a literal") if declared == "object"
                         else ("a literal", "an entity"))
        issues.append(Issue(
            "fallacy", "property_kind_mismatch", 0.8, subject=s, relation=pid, obj=obj,
            evidence=f"'{pid}' is declared as a {declared} property (expects {expected}) but "
                     f"the value is {got}",
            question=f"Is the value wrong, or should '{pid}' be declared as the other kind of "
                     "property?",
        ))

    used = {pid for _, pid, _ in inputs.literal_triples}
    for pid, spec in sorted(specs.items()):
        if pid not in used:
            ranges = " and ".join(term(r) for r in spec.ranges) or "-"
            issues.append(Issue(
                "gap", "uninstantiated_property", 0.35, relation=pid,
                evidence=f"datatype property, range={ranges}; 0 KG triples",
                question=f"The ontology defines '{pid}' but no entity has a value for it. "
                         "Populate it or drop it.",
            ))
    return issues


# ── Topology without contexts ─────────────────────────────────────────────────

def check_triadic_closure(kg: KGView, onto: Ontology, *, min_support: int = 20,
                          min_rate: float = 0.5, max_degree: int = 100,
                          per_entity: int = 5, max_candidates: int = 200_000
                          ) -> tuple[list[Issue], dict]:
    """Open wedges a-b-c whose class pattern is usually closed by a direct a-c relation.

    In the flag complex of the typed-relation graph, each closed wedge fills a
    2-simplex. A wedge pattern (class of a, class of b, class of c) that is
    closed in most instances but open in a few marks those few as likely gaps.
    """
    primary = primary_types(kg, onto)
    adj: dict[str, set[str]] = defaultdict(set)
    for s, _, o, _ in kg.edges:
        if s != o:
            adj[s].add(o)
            adj[o].add(s)
    hubs = {n for n, nb in adj.items() if len(nb) > max_degree}

    def wedges():
        for b in sorted(adj):
            if b in hubs or b not in primary:
                continue
            for a, c in combinations(sorted(x for x in adj[b] if x in primary), 2):
                ta, tc = primary[a], primary[c]
                if (ta, a) > (tc, c):
                    a, c, ta, tc = c, a, tc, ta
                yield (ta, primary[b], tc), a, b, c

    total: Counter = Counter()
    closed: Counter = Counter()
    for key, a, _, c in wedges():
        total[key] += 1
        if c in adj[a]:
            closed[key] += 1
    rates = {k: closed[k] / n for k, n in total.items()
             if n >= min_support and closed[k] / n >= min_rate and closed[k] < n}

    best: dict[tuple[str, str], tuple[float, tuple, list[str]]] = {}
    truncated = False
    for key, a, b, c in wedges():
        if key not in rates or c in adj[a]:
            continue
        pair = (a, c) if a < c else (c, a)
        if pair not in best and len(best) >= max_candidates:
            truncated = True
            continue
        rate = rates[key]
        entry = best.setdefault(pair, (rate, key, []))
        entry[2].append(b)
        if rate > entry[0]:
            best[pair] = (rate, key, entry[2])

    candidates = []
    for (a, c), (rate, key, centers) in best.items():
        support = total[key]
        severity = round(min(0.8, rate * (0.5 + 0.5 * min(1.0, support / (5 * min_support)))), 3)
        ta, tb, tc = key
        issue = Issue(
            "gap", "open_triad", severity, subject=a, obj=c,
            evidence=f"{closed[key]}/{support} ({rate:.0%}) '{_label(onto, ta)}'-"
                     f"'{_label(onto, tb)}'-'{_label(onto, tc)}' paths are closed by a direct "
                     f"relation; '{a}' and '{c}' share {len(centers)} neighbour(s) "
                     f"(e.g. {sorted(centers)[:3]}) but are not linked; "
                     f"{_schema_verdict(onto, primary.get(a), primary.get(c))}",
            question=f"Should '{a}' be related to '{c}'? If so, by which relation?",
        )
        candidates.append((severity, (a, c), issue))
    stats = {"hubs_skipped": len(hubs), "wedge_patterns": len(total),
             "patterns_flagged": len(rates), "candidates_truncated": truncated}
    return _cap_per_entity(candidates, per_entity), stats


def check_graded_relations(kg: KGView, graded: tuple[str, ...], max_cycles: int = 50
                           ) -> tuple[list[Issue], dict]:
    """HodgeRank on comparison relations: 's P o' means s ranks above o.

    Least squares fits a global score to the net comparison flow. The residual
    (curl + harmonic part) is the share of claims no consistent ranking explains.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr

    issues: list[Issue] = []
    summary: dict[str, dict] = {}
    for prop in graded:
        flow: Counter = Counter()
        for s, rel, o, _ in kg.edges:
            if rel != prop or s == o:
                continue
            if s < o:
                flow[(s, o)] += 1
            else:
                flow[(o, s)] -= 1
        pairs = sorted(p for p, v in flow.items() if v)
        if not pairs:
            summary[prop] = {"comparisons": 0}
            continue
        nodes = sorted({x for p in pairs for x in p})
        idx = {n: i for i, n in enumerate(nodes)}
        rows = np.repeat(np.arange(len(pairs)), 2)
        cols = np.array([idx[x] for p in pairs for x in p])
        vals = np.tile([1.0, -1.0], len(pairs))
        incidence = coo_matrix((vals, (rows, cols)), shape=(len(pairs), len(nodes))).tocsr()
        f = np.array([flow[p] for p in pairs], dtype=float)
        potential = lsqr(incidence, f, atol=1e-12, btol=1e-12)[0]
        residual = f - incidence @ potential
        ratio = float(residual @ residual) / float(f @ f)
        summary[prop] = {"comparisons": len(pairs), "entities": len(nodes),
                         "inconsistency_ratio": round(ratio, 4)}

        above = nx.DiGraph()
        for (a, b), v in flow.items():
            if v > 0:
                above.add_edge(a, b)
            elif v < 0:
                above.add_edge(b, a)
        position = {p: i for i, p in enumerate(pairs)}
        comps = [c for c in nx.strongly_connected_components(above) if len(c) > 1]
        for comp in sorted(comps, key=lambda c: (-len(c), min(c)))[:max_cycles]:
            cycle = nx.find_cycle(above.subgraph(comp), source=min(comp))
            path = " -> ".join([cycle[0][0]] + [v for _, v in cycle])
            ids = [position[p] for p in pairs if p[0] in comp and p[1] in comp]
            local = float(residual[ids] @ residual[ids]) / float(f[ids] @ f[ids])
            triads = sum(
                1 for a, b, c in combinations(sorted(comp), 3)
                if above.has_edge(a, b) and above.has_edge(b, c) and above.has_edge(c, a)
                or above.has_edge(b, a) and above.has_edge(c, b) and above.has_edge(a, c)
            )
            issues.append(Issue(
                "fallacy", "comparison_cycle", round(0.5 + 0.4 * min(1.0, local), 3),
                subject=path, relation=prop,
                evidence=f"{len(comp)} entities, {triads} cyclic triad(s); {local:.0%} of the "
                         f"{prop} flow among them fits no consistent ranking (HodgeRank residual)",
                question=f"Which {prop} statement in this cycle is wrong, or do the "
                         "comparisons hold under different conditions?",
            ))
    return issues, summary


# ── Topology with contexts ────────────────────────────────────────────────────

def context_support(contexts: dict[str, set[str]], max_context_size: int
                    ) -> tuple[Counter, dict[str, set[str]], dict[str, set[str]], int]:
    """Pair support counts and context membership (oversized contexts skipped for pairs)."""
    pair: Counter = Counter()
    member_of: dict[str, set[str]] = defaultdict(set)
    member_of_all: dict[str, set[str]] = defaultdict(set)
    skipped = 0
    for ctx, members in contexts.items():
        for e in members:
            member_of_all[e].add(ctx)
        if len(members) > max_context_size:
            skipped += 1
            continue
        ordered = sorted(members)
        for e in ordered:
            member_of[e].add(ctx)
        for a, b in combinations(ordered, 2):
            pair[(a, b)] += 1
    return pair, member_of, member_of_all, skipped


def check_open_context_triangles(pair: Counter, member_of: dict[str, set[str]], kg: KGView,
                                 onto: Ontology, *, min_support: int = 2,
                                 max_triangles: int = 500_000, per_entity: int = 5
                                 ) -> tuple[list[Issue], dict]:
    """Entity triples that share contexts pairwise but never all three (missing 2-simplices).

    The pairwise flag complex fills such triangles; the context (Dowker) complex
    does not, so they are exactly the triples studied in pairs but not jointly.
    """
    adj: dict[str, set[str]] = defaultdict(set)
    for (a, b), n in pair.items():
        if n >= min_support:
            adj[a].add(b)
            adj[b].add(a)
    primary = primary_types(kg, onto)
    candidates = []
    examined = 0
    truncated = False
    for u in sorted(adj):
        if truncated:
            break
        for v in sorted(x for x in adj[u] if x > u):
            if truncated:
                break
            for w in sorted(x for x in adj[u] & adj[v] if x > v):
                examined += 1
                if examined > max_triangles:
                    truncated = True
                    break
                if member_of[u] & member_of[v] & member_of[w]:
                    continue
                supports = (pair[(u, v)], pair[(v, w)], pair[(u, w)])
                weakest = min(supports)
                severity = round(min(0.85, 0.35 + 0.1 * math.log2(weakest / min_support + 1)), 3)
                classes = sorted({_label(onto, primary[e]) for e in (u, v, w) if e in primary})
                candidates.append((severity, (u, v, w), Issue(
                    "gap", "open_context_triangle", severity, subject=f"{u}, {v}, {w}",
                    obj=", ".join(classes),
                    evidence=f"shared contexts: {u}-{v} {supports[0]}, {v}-{w} {supports[1]}, "
                             f"{u}-{w} {supports[2]}; no context contains all three",
                    question=f"'{u}', '{v}' and '{w}' appear together in pairs but never all "
                             "three at once. Is there a joint interaction the sources do not "
                             "cover, or are they unrelated?",
                )))
    stats = {"triangles_examined": min(examined, max_triangles),
             "triangles_truncated": truncated}
    return _cap_per_entity(candidates, per_entity), stats


def check_context_holes(pair: Counter, kg: KGView, onto: Ontology, *, min_support: int = 2,
                        max_degree: int = 100, max_wedges: int = 2_000_000,
                        per_entity: int = 5) -> tuple[list[Issue], dict]:
    """Persistent 1-cycles of the shared-context graph that typed relations do not fill.

    At support level k, a chordless 4-cycle a-b-c-d (each ring pair shares
    >= k contexts, both diagonals fewer) is a 1-dimensional hole of the flag
    complex. It is born at the weakest ring pair and dies once the stronger
    diagonal reaches the level, so ``birth - death`` is its persistence in
    shared-context counts. A typed relation across a diagonal fills the hole
    (relative homology), so such cycles are not reported.
    """
    def support(u: str, v: str) -> int:
        return pair.get((u, v) if u < v else (v, u), 0)

    adj: dict[str, set[str]] = defaultdict(set)
    for (a, b), n in pair.items():
        if n >= min_support:
            adj[a].add(b)
            adj[b].add(a)
    typed = {frozenset((s, o)) for s, _, o, _ in kg.edges if s != o}

    # Wedges a-b-c with a, c not adjacent at this level, grouped by diagonal (a, c).
    middles: dict[tuple[str, str], list[str]] = defaultdict(list)
    wedges = 0
    truncated = False
    for b in sorted(adj):
        if len(adj[b]) > max_degree:
            continue
        for a, c in combinations(sorted(adj[b]), 2):
            if c in adj[a]:
                continue
            wedges += 1
            if wedges > max_wedges:
                truncated = True
                break
            middles[(a, c)].append(b)
        if truncated:
            break

    primary = primary_types(kg, onto)
    seen: set[frozenset] = set()
    candidates = []
    filled = 0
    max_persistence = 0
    for (a, c), mids in sorted(middles.items()):
        for b, d in combinations(mids, 2):
            if d in adj[b]:
                continue
            key = frozenset((frozenset((a, c)), frozenset((b, d))))
            if key in seen:
                continue
            seen.add(key)
            if frozenset((a, c)) in typed or frozenset((b, d)) in typed:
                filled += 1
                continue
            ring = [support(a, b), support(b, c), support(c, d), support(d, a)]
            diag = (support(a, c), support(b, d))
            birth, death = min(ring), max(diag)
            persistence = birth - death
            max_persistence = max(max_persistence, persistence)
            typed_ring = sum(frozenset(p) in typed for p in ((a, b), (b, c), (c, d), (d, a)))
            severity = round(min(0.8, 0.3 + 0.1 * math.log2(persistence + 1)), 3)
            classes = sorted({_label(onto, primary[e]) for e in (a, b, c, d) if e in primary})
            verdicts = "; ".join(
                f"{x}-{y}: {_schema_verdict(onto, primary.get(x), primary.get(y))}"
                for x, y in ((a, c), (b, d)))
            candidates.append((severity, (a, b, c, d), Issue(
                "gap", "context_hole", severity, subject=f"{a}, {b}, {c}, {d}",
                obj=", ".join(classes),
                evidence=f"ring {a}-{b}-{c}-{d}-{a} shares {ring} contexts "
                         f"({typed_ring}/4 typed); diagonals {a}-{c} {diag[0]}, "
                         f"{b}-{d} {diag[1]}; persists for support levels {death + 1}-{birth}; "
                         f"{verdicts}",
                question=f"'{a}', '{b}', '{c}' and '{d}' are studied in a ring of pairs, but "
                         f"'{a}'/'{c}' and '{b}'/'{d}' rarely together. Is there a direct link "
                         "across the ring, or are these separate lines of work?",
            )))
    stats = {"holes": len(candidates), "holes_filled_by_typed_relations": filled,
             "max_persistence": max_persistence,
             "wedges_examined": min(wedges, max_wedges), "wedges_truncated": truncated}
    return _cap_per_entity(candidates, per_entity), stats


def check_unlinked_context_pairs(pair: Counter, kg: KGView, onto: Ontology,
                                 same_as: list[tuple[str, str]], *, min_support: int = 2,
                                 per_entity: int = 5) -> list[Issue]:
    """Entity pairs that repeatedly share contexts but have no typed relation."""
    linked = {frozenset((s, o)) for s, _, o, _ in kg.edges}
    linked |= {frozenset(p) for p in same_as}
    primary = primary_types(kg, onto)
    candidates = []
    for (a, b), n in pair.items():
        if n < min_support or frozenset((a, b)) in linked:
            continue
        severity = round(min(0.75, 0.3 + 0.1 * math.log2(n / min_support + 1)), 3)
        candidates.append((severity, (a, b), Issue(
            "gap", "unlinked_context_pair", severity, subject=a, obj=b,
            evidence=f"{n} shared contexts, no typed relation; "
                     f"{_schema_verdict(onto, primary.get(a), primary.get(b))}",
            question=f"How are '{a}' and '{b}' related, if at all?",
        )))
    return _cap_per_entity(candidates, per_entity)


def check_unsupported_relations(kg: KGView, member_of_all: dict[str, set[str]]) -> list[Issue]:
    """Typed statements whose endpoints occur in contexts but never in the same one."""
    issues = []
    for s, rel, o, _ in sorted(set(kg.edges)):
        if s == o or s not in member_of_all or o not in member_of_all:
            continue
        if member_of_all[s] & member_of_all[o]:
            continue
        issues.append(Issue(
            "fallacy", "unsupported_relation", 0.4, subject=s, relation=rel, obj=o,
            evidence=f"'{s}' occurs in {len(member_of_all[s])} context(s) and '{o}' in "
                     f"{len(member_of_all[o])}, but never in the same one",
            question="Which source supports this statement? If none, is it an extraction error?",
        ))
    return issues


def class_cooccurrence(pair: Counter, kg: KGView) -> dict[frozenset[str], float]:
    out: Counter = Counter()
    for (a, b), n in pair.items():
        for ta in kg.entity_types.get(a, ()):
            for tb in kg.entity_types.get(b, ()):
                out[frozenset((ta, tb))] += n
    return dict(out)


# ── Orchestration ─────────────────────────────────────────────────────────────

@dataclass
class Settings:
    graded: tuple[str, ...] = ()
    acyclic: tuple[str, ...] = ()
    min_pair_support: int = 2
    max_context_size: int = 50
    closure_min_support: int = 20
    closure_min_rate: float = 0.5
    max_degree: int = 100
    max_hints_per_entity: int = 5
    max_per_kind: int = 200


def run_checks(inputs: Inputs, settings: Settings) -> tuple[list[Issue], dict]:
    onto, kg, term = inputs.onto, inputs.kg, inputs.term
    issues = check_ontology_structure(onto, show_iris=True)
    issues += _named_class_checks(inputs.ontology_graph, onto, inputs.kg_graph, term_id=term)
    checked = _without_complex_signatures(onto)

    for cid, n in sorted(inputs.undeclared_types.items()):
        issues.append(Issue(
            "ontology", "undeclared_class", 0.6, subject=cid,
            evidence=f"{n} entities are typed with it, but the ontology does not declare it",
            question=f"Declare '{cid}' (with a superclass) or retype its entities with an "
                     "existing class.",
        ))
    for pid, n in sorted(inputs.undeclared_predicates.items()):
        issues.append(Issue(
            "ontology", "undeclared_property", 0.6, relation=pid,
            evidence=f"used in {n} triples, but the ontology does not declare it",
            question=f"Declare '{pid}' with a domain and range, or map it to an existing "
                     "property.",
        ))
    for pid, n in sorted(inputs.undeclared_literal_predicates.items()):
        issues.append(Issue(
            "ontology", "undeclared_property", 0.5, relation=pid,
            evidence=f"used with literal values in {n} triples, but the ontology does not "
                     "declare it",
            question=f"Declare '{pid}' as a datatype property (with domain and datatype) or "
                     "an annotation property, or map it to an existing property.",
        ))

    issues += check_class_usage(checked, kg, set())
    issues += check_domain_range(kg, checked)
    issues += check_property_logic(kg, property_semantics(checked, settings.acyclic),
                                   inputs.same_as)
    issues += check_literal_values(inputs, checked)
    issues += check_types_sdtype(kg, checked)
    issues += check_triple_plausibility(kg, checked)
    issues += check_relative_completeness(kg, checked)
    issues += check_uninstantiated_properties(kg, checked)

    triads, triad_stats = check_triadic_closure(
        kg, checked, min_support=settings.closure_min_support,
        min_rate=settings.closure_min_rate, max_degree=settings.max_degree,
        per_entity=settings.max_hints_per_entity)
    issues += triads
    graded_issues, graded_summary = check_graded_relations(kg, settings.graded)
    issues += graded_issues
    topology: dict = {"triadic_closure": triad_stats, "graded": graded_summary}

    if inputs.contexts:
        pair, member_of, member_of_all, skipped = context_support(
            inputs.contexts, settings.max_context_size)
        triangles, tri_stats = check_open_context_triangles(
            pair, member_of, kg, checked, min_support=settings.min_pair_support,
            per_entity=settings.max_hints_per_entity)
        issues += triangles
        holes, hole_stats = check_context_holes(
            pair, kg, checked, min_support=settings.min_pair_support,
            max_degree=settings.max_degree, per_entity=settings.max_hints_per_entity)
        issues += holes
        issues += check_unlinked_context_pairs(
            pair, kg, checked, inputs.same_as, min_support=settings.min_pair_support,
            per_entity=settings.max_hints_per_entity)
        issues += check_unsupported_relations(kg, member_of_all)
        kg.class_cooccurrence = class_cooccurrence(pair, kg)
        issues += check_class_pair_gaps(kg, checked)
        topology["contexts"] = {
            "contexts": len(inputs.contexts), "oversized_contexts_skipped": skipped,
            "entity_pairs": len(pair), **tri_stats, **hole_stats,
        }

    summary = summary_measures(kg, onto, issues)
    summary["kg"].update({
        "entities": len({e for s, _, o, _ in kg.edges for e in (s, o)} | set(kg.entity_types)
                        | {s for s, _, _ in inputs.literal_triples}),
        "predicates": len({r for _, r, _, _ in kg.edges}),
        "literal_triples": len(inputs.literal_triples),
        "same_as_links": len(inputs.same_as),
    })
    summary["ontology"]["datatype_properties"] = len(inputs.datatype_properties)
    summary["ontology"]["complex_signatures_unchecked"] = inputs.complex_signatures
    summary["topology"] = topology
    return issues, summary


def _hint(issue: Issue, known: set[str], labels: dict[str, str]) -> dict:
    key = "|".join((issue.kind, issue.subject, issue.relation, issue.obj))
    members = []
    for text in (issue.subject, issue.obj):
        for token in re.split(r", | -> ", text):
            if token in known and token not in members:
                members.append(token)
    return {
        "id": hashlib.sha256(key.encode("utf-8")).hexdigest()[:16],
        "family": issue.family, "kind": issue.kind, "severity": issue.severity,
        "level": issue.level, "subject": issue.subject, "relation": issue.relation,
        "object": issue.obj, "members": members,
        "labels": {m: labels[m] for m in members if m in labels},
        "evidence": issue.evidence, "question": issue.question,
        "decisions": DECISIONS.get(issue.family, ["accept_as_intended"]),
    }


def build_hints(issues: list[Issue], inputs: Inputs, max_per_kind: int) -> tuple[list[dict], dict]:
    known = set(inputs.kg.entity_types) | {e for s, _, o, _ in inputs.kg.edges for e in (s, o)}
    known |= {s for s, _, _ in inputs.literal_triples}
    known |= set(inputs.onto.labels) | {m for ms in inputs.contexts.values() for m in ms}
    ordered = sorted(issues, key=lambda i: (-i.severity, i.kind, i.subject, i.relation, i.obj))
    seen: set[str] = set()
    per_kind: Counter = Counter()
    truncated: Counter = Counter()
    hints = []
    for issue in ordered:
        hint = _hint(issue, known, inputs.entity_labels)
        if hint["id"] in seen:
            continue
        seen.add(hint["id"])
        if issue.level != "error" and per_kind[issue.kind] >= max_per_kind:
            truncated[issue.kind] += 1
            continue
        per_kind[issue.kind] += 1
        hints.append(hint)
    return hints, dict(truncated)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(hints: list[dict], summary: dict, inputs_meta: dict, config: dict,
                 output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "review_hints.json"
    csv_path = output_dir / "review_hints.csv"
    json_path.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot": inputs_meta, "config": config, "summary": summary, "hints": hints,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = ["id", "family", "kind", "severity", "level", "subject", "relation", "object",
            "evidence", "question", "decisions"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for h in hints:
            w.writerow([h["id"], h["family"], h["kind"], h["severity"], h["level"],
                        *(_spreadsheet_text(h[k]) for k in
                          ("subject", "relation", "object", "evidence", "question")),
                        ";".join(h["decisions"])])
    return {"json": json_path, "csv": csv_path}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ontology-aware gap and fallacy review hints "
                                            "for any RDF knowledge graph.")
    p.add_argument("--ontology", required=True, type=Path,
                   help="OWL/RDFS ontology (.ttl, .nt, .rdf, .owl)")
    p.add_argument("--kg", required=True, type=Path,
                   help="instance data (.ttl, .nt, .rdf, .owl, or .trig/.nq for named graphs)")
    ctx = p.add_argument_group("contexts (optional)")
    ctx.add_argument("--context-predicate", action="append", default=[],
                     help="P in 'entity P context' (e.g. ex:mentionedIn); repeatable")
    ctx.add_argument("--member-predicate", action="append", default=[],
                     help="P in 'context P entity' (e.g. ex:hasParticipant); repeatable")
    ctx.add_argument("--named-graph-contexts", action="store_true",
                     help="treat each named graph of a .trig/.nq file as a context")
    ctx.add_argument("--min-pair-support", type=int, default=2,
                     help="shared contexts needed for a pair to count (default 2)")
    ctx.add_argument("--max-context-size", type=int, default=50,
                     help="skip larger contexts when counting pairs (default 50)")
    rel = p.add_argument_group("relation semantics (optional)")
    rel.add_argument("--graded", action="append", default=[],
                     help="comparison property where 's P o' means s ranks above o; repeatable")
    rel.add_argument("--acyclic", action="append", default=[],
                     help="property that must form a strict order; repeatable")
    tune = p.add_argument_group("tuning")
    tune.add_argument("--closure-min-support", type=int, default=20)
    tune.add_argument("--closure-min-rate", type=float, default=0.5)
    tune.add_argument("--max-degree", type=int, default=100,
                      help="skip hub entities with more neighbours in triad analysis")
    tune.add_argument("--max-hints-per-entity", type=int, default=5)
    tune.add_argument("--max-per-kind", type=int, default=200)
    p.add_argument("--output-dir", type=Path, default=Path("output") / "review_hints")
    p.add_argument("--fail-on", choices=("error", "warning", "never"), default="never")
    args = p.parse_args(argv)
    if args.min_pair_support < 1 or args.max_context_size < 2:
        p.error("--min-pair-support must be >= 1 and --max-context-size >= 2")
    if not 0 < args.closure_min_rate <= 1:
        p.error("--closure-min-rate must be in (0, 1]")

    # rdflib logs every ill-typed literal while parsing; they are reported as hints instead.
    logging.getLogger("rdflib.term").setLevel(logging.ERROR)
    try:
        inputs = load_inputs(args.ontology, args.kg,
                             context_predicates=tuple(args.context_predicate),
                             member_predicates=tuple(args.member_predicate),
                             named_graph_contexts=args.named_graph_contexts)
        graphs = (inputs.ontology_graph, inputs.kg_graph)
        settings = Settings(
            graded=tuple(inputs.term(resolve_term(v, *graphs)) for v in args.graded),
            acyclic=tuple(inputs.term(resolve_term(v, *graphs)) for v in args.acyclic),
            min_pair_support=args.min_pair_support, max_context_size=args.max_context_size,
            closure_min_support=args.closure_min_support,
            closure_min_rate=args.closure_min_rate, max_degree=args.max_degree,
            max_hints_per_entity=args.max_hints_per_entity, max_per_kind=args.max_per_kind,
        )
        issues, summary = run_checks(inputs, settings)
        hints, truncated = build_hints(issues, inputs, settings.max_per_kind)
        summary["hints_by_kind"] = dict(Counter(h["kind"] for h in hints))
        summary["hints_truncated"] = truncated
        meta = {name: {"path": str(path.resolve()), "sha256": _sha256(path)}
                for name, path in (("ontology", args.ontology), ("kg", args.kg))}
        config = {k: (list(v) if isinstance(v, tuple) else v)
                  for k, v in vars(settings).items()}
        config["contexts"] = {"context_predicates": args.context_predicate,
                              "member_predicates": args.member_predicate,
                              "named_graphs": args.named_graph_contexts}
        paths = write_report(hints, summary, meta, config, args.output_dir)
    except (ImportError, OSError, SyntaxError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    levels = Counter(h["level"] for h in hints)
    print(f"Review hints: {len(hints)} ({levels['error']} errors). "
          f"Reports: {paths['json']}, {paths['csv']}")
    return int(args.fail_on != "never" and (
        levels["error"] > 0 or (args.fail_on == "warning" and levels["warning"] > 0)
    ))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
