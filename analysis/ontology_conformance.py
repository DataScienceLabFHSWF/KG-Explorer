"""
Ontology-KG Conformance, Gap and Fallacy Detection
==================================================

Checks the knowledge graph *against its ontology* (and the ontology against
the data) and emits a single, severity-ranked review queue in which every
item carries a concrete question for a human curator.

The structural modules (TDA, spectral, curvature, link prediction) look only at
graph shape. This module adds the schema-aware layer that the knowledge-graph
refinement literature (Paulheim 2017) separates into *completion* (gaps) and
*error detection* (fallacies).

Check families
--------------
ontology  - pitfalls in the ontology itself (OOPS!-style; Poveda-Villalon 2014)
    * vacuous_signature      property with top-class domain/range -> no
                             violation is ever detectable
    * missing_disjointness   no disjointness axioms -> a reasoner can never
                             derive a contradiction
    * suggested_disjointness sibling classes that never share an instance
                             (data-driven disjointness; Volker et al. 2007)
    * near_duplicate_class   label-normalised duplicates ("Plasma property" /
                             "Plasma Property")
    * flat_taxonomy          almost all classes hang directly under the root
    * subclass_cycle         cyclic rdfs:subClassOf
    * unmapped_category      KG category without an ontology class
    * empty_class            ontology class without KG instances

fallacy   - statements that are likely wrong
    * domain_violation / range_violation  (RDFUnit / SHACL style;
                             Kontokostas 2014) with subclass closure
    * disjoint_violation     entity typed with two declared-disjoint classes
    * self_loop              irreflexive relation with s == o
    * asymmetry_violation    a r b and b r a for an asymmetric relation
    * relation_cycle         strongly connected component in a relation that
                             should be a partial order (IS_TYPE_OF, CONTAINS)
    * taxonomic_incoherence  a IS_TYPE_OF b but a and b share no class
    * possible_mistyping     SDType disagrees with the asserted type
                             (Paulheim & Bizer, ISWC 2013)
    * implausible_triple     SDValidate-style: subject/object type is rare for
                             the relation (Paulheim & Bizer 2014)

gap       - knowledge that is probably missing
    * missing_type           untyped entity, SDType-predicted class attached
    * relative_incompleteness peers of the same class have a relation the
                             entity lacks (Recoin; Balaraman et al. 2018)
    * unexplained_class_pair two classes co-occur far above chance but no
                             typed relation links their instances
    * uninstantiated_property ontology property never used in the KG
    * topological_cavity     a persistent H1/H2 feature (void_extraction.py)
                             re-read through the ontology: does the ontology
                             even allow the missing links? (Sizemore et al.
                             2018 read cavities as knowledge gaps)

Relation semantics
------------------
The typed-IE taxonomy (``typed_relation_ie.RELATIONS``) is not yet axiomatised
in the ontology, so :data:`RELATION_SEMANTICS` holds the *intended*
characteristics. Characteristics declared in the ontology take precedence.

Outputs
-------
- ``output/ontology_review_queue.csv``  - all issues, highest severity first
- ``output/ontology_conformance.json``  - aggregate measures + top issues

Usage
-----
    python -m analysis.ontology_conformance                 # ontology + Neo4j KG
    python -m analysis.ontology_conformance --no-neo4j      # ontology-only checks
    python -m analysis.ontology_conformance --ontology path/to/onto.ttl
    python run_analysis.py --only conformance

References
----------
See ``docs/GAP_AND_FALLACY_MEASURES.md`` for the literature map.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import networkx as nx

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output")
DEFAULT_ONTOLOGY = OUTPUT_DIR / "fusion_ontology.ttl"
DEFAULT_TOPOLOGY = OUTPUT_DIR / "knowledge_gaps.json"

TYPED_RELATIONS = (
    "USES", "ACHIEVES", "CONTAINS", "REQUIRES",
    "PRODUCES", "IMPROVES", "COMPARES_TO", "IS_TYPE_OF",
)

# Intended characteristics of the typed-IE relations (to be confirmed by a
# domain expert and ideally promoted to OWL property axioms).
RELATION_SEMANTICS: dict[str, set[str]] = {
    "IS_TYPE_OF": {"irreflexive", "asymmetric", "acyclic"},
    "CONTAINS": {"irreflexive", "asymmetric", "acyclic"},
    "REQUIRES": {"irreflexive", "acyclic"},
    "ACHIEVES": {"irreflexive", "asymmetric"},
    "PRODUCES": {"irreflexive"},
    "IMPROVES": {"irreflexive"},
    "USES": {"irreflexive"},
    "COMPARES_TO": {"irreflexive", "symmetric"},
}

_QUESTION_VERB = {
    "USES": "use", "ACHIEVES": "achieve", "CONTAINS": "contain",
    "REQUIRES": "require", "PRODUCES": "produce", "IMPROVES": "improve",
    "COMPARES_TO": "get compared to", "IS_TYPE_OF": "belong to as a subtype",
}

_OWL_CHARACTERISTICS = {
    "SymmetricProperty": "symmetric",
    "AsymmetricProperty": "asymmetric",
    "TransitiveProperty": "transitive",
    "FunctionalProperty": "functional",
    "InverseFunctionalProperty": "inverse_functional",
    "IrreflexiveProperty": "irreflexive",
    "ReflexiveProperty": "reflexive",
}


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class Issue:
    family: str          # "ontology" | "fallacy" | "gap"
    kind: str
    severity: float      # 0..1, used to rank the review queue
    subject: str = ""
    relation: str = ""
    obj: str = ""
    evidence: str = ""
    question: str = ""
    level: str = "warning"


@dataclass
class PropertySpec:
    name: str
    domain: str | None = None
    range: str | None = None
    characteristics: set[str] = field(default_factory=set)


@dataclass
class Ontology:
    labels: dict[str, str]                 # class id -> label
    parents: dict[str, set[str]]           # class id -> direct superclasses
    properties: dict[str, PropertySpec]
    disjoint: set[frozenset[str]] = field(default_factory=set)
    top: str | None = None

    def ancestors(self, cls: str) -> set[str]:
        """Reflexive-transitive superclasses of ``cls``."""
        seen, stack = {cls}, [cls]
        while stack:
            for p in self.parents.get(stack.pop(), ()):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return seen

    def is_top(self, cls: str | None) -> bool:
        return cls is None or cls == self.top or cls == "Thing"

    def property_for_relation(self, rel: str) -> PropertySpec | None:
        index = self.__dict__.get("_property_index")
        if index is None or index[0] != len(self.properties):
            mapping: dict[str, PropertySpec] = {}
            for name, spec in self.properties.items():
                mapping.setdefault(_norm(name), spec)
            index = (len(self.properties), mapping)
            self.__dict__["_property_index"] = index
        return index[1].get(_norm(rel))


@dataclass
class KGView:
    """Minimal, backend-independent view of the KG used by all checks."""
    entity_types: dict[str, set[str]]                       # entity -> class ids
    edges: list[tuple[str, str, str, float]]                # (s, rel, o, confidence)
    class_cooccurrence: dict[frozenset[str], float] = field(default_factory=dict)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _local(uri) -> str:
    s = str(uri)
    return re.split(r"[#/]", s)[-1]


def _display_name(term: str) -> str:
    """Readable fallback label for a local name, IRI, or CURIE."""
    return re.split(r"[#/:]", term.strip("<>"))[-1] or term


def _is_semantic_property(spec: PropertySpec, onto: Ontology) -> bool:
    """True for properties that constrain types (not auto co-occurrence links)."""
    if spec.name.startswith("coOccurs") or spec.name == "typedRelation":
        return False
    return not (onto.is_top(spec.domain) and onto.is_top(spec.range))


def _types_satisfy(types: set[str], required: str, onto: Ontology) -> bool:
    return any(required in onto.ancestors(t) for t in types)


def _label(onto: Ontology | None, cls: str) -> str:
    return onto.labels.get(cls, cls) if onto else cls


# ── Loading ───────────────────────────────────────────────────────────────────

def load_ontology(path: Path | str) -> Ontology:
    """Parse an OWL/RDFS ontology (any rdflib-supported serialisation)."""
    from rdflib import Graph

    return project_ontology(Graph().parse(str(path)))


def project_ontology(graph, *, use_iris: bool = False,
                     term_id: Callable[[object], str] | None = None) -> Ontology:
    """Project named axioms, keyed by local names, full IRIs, or a custom ``term_id``."""
    from rdflib import URIRef
    from rdflib.collection import Collection
    from rdflib.namespace import OWL, RDF, RDFS

    g = graph
    generic = use_iris or term_id is not None
    term_id = term_id or (str if use_iris else _local)
    top = term_id(OWL.Thing) if generic else "Entity"

    classes: set[str] = set()
    for t in (OWL.Class, RDFS.Class):
        classes.update(term_id(c) for c in g.subjects(RDF.type, t) if isinstance(c, URIRef))

    parents: dict[str, set[str]] = defaultdict(set)
    for c, p in g.subject_objects(RDFS.subClassOf):
        if isinstance(c, URIRef) and isinstance(p, URIRef):
            parents[term_id(c)].add(term_id(p))
            classes.update((term_id(c), term_id(p)))

    found_labels: dict[str, str] = {}
    for uri, lbl in sorted(g.subject_objects(RDFS.label),
                           key=lambda pair: (str(pair[0]), getattr(pair[1], "language", None)
                                             or "", str(pair[1]))):
        if isinstance(uri, URIRef):
            found_labels.setdefault(term_id(uri), str(lbl))
    labels = {c: found_labels.get(c, _display_name(c).replace("_", " ")) for c in classes}

    properties: dict[str, PropertySpec] = {}
    for p in g.subjects(RDF.type, OWL.ObjectProperty):
        if not isinstance(p, URIRef):
            continue
        if generic:
            # Structural review only needs to know whether a constraint exists.
            dom, rng = (
                min((v for v in g.objects(p, role) if v != OWL.Thing), default=None)
                for role in (RDFS.domain, RDFS.range)
            )
        else:
            dom, rng = g.value(p, RDFS.domain), g.value(p, RDFS.range)
        chars = {
            _OWL_CHARACTERISTICS[_local(t)]
            for t in g.objects(p, RDF.type) if _local(t) in _OWL_CHARACTERISTICS
        }
        properties[term_id(p)] = PropertySpec(
            name=term_id(p),
            domain=term_id(dom) if dom is not None and (generic or isinstance(dom, URIRef)) else None,
            range=term_id(rng) if rng is not None and (generic or isinstance(rng, URIRef)) else None,
            characteristics=chars,
        )

    disjoint: set[frozenset[str]] = set()
    for a, b in g.subject_objects(OWL.disjointWith):
        if isinstance(a, URIRef) and isinstance(b, URIRef):
            disjoint.add(frozenset((term_id(a), term_id(b))))
    for node in g.subjects(RDF.type, OWL.AllDisjointClasses):
        members_list = g.value(node, OWL.members)
        if members_list is None:
            continue
        members = [term_id(m) for m in Collection(g, members_list) if isinstance(m, URIRef)]
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                disjoint.add(frozenset((a, b)))

    if not generic and top not in classes:
        top = None
    return Ontology(labels=labels, parents=dict(parents), properties=properties,
                    disjoint=disjoint, top=top)


def map_categories(categories: Iterable[str], onto: Ontology) -> dict[str, str | None]:
    """Map raw KG category names to ontology class ids by normalised label/id."""
    index: dict[str, str] = {}
    for cid, lbl in onto.labels.items():
        index.setdefault(_norm(lbl), cid)
        index.setdefault(_norm(cid), cid)
    return {c: index.get(_norm(c)) for c in categories}


def load_kg_from_neo4j(driver, onto: Ontology, database: str | None = None
                       ) -> tuple[KGView, set[str]]:
    """Build a :class:`KGView` from Neo4j. Returns the view and unmapped categories."""
    from analysis.neo4j_utils import fetch_entity_categories, get_database

    db = database or get_database()
    raw_types, all_cats = fetch_entity_categories(driver, database=db)
    mapping = map_categories(all_cats, onto)
    unmapped = {c for c, m in mapping.items() if m is None}

    def to_cls(cat: str) -> str:
        return mapping.get(cat) or cat

    entity_types = {e: {to_cls(c) for c in cats} for e, cats in raw_types.items()}

    q_edges = """
    MATCH (a:Entity)-[r]->(b:Entity)
    WHERE type(r) IN $rels
    RETURN a.name_norm AS s, type(r) AS rel, b.name_norm AS o,
           coalesce(r.confidence, 1.0) AS conf
    """
    q_cooc = """
    MATCH (a:Entity)-[r:CO_OCCURS_WITH]-(b:Entity)
    WHERE elementId(a) < elementId(b)
    MATCH (a)-[:IN_CATEGORY]->(ca:Category)
    MATCH (b)-[:IN_CATEGORY]->(cb:Category)
    RETURN ca.name AS ca, cb.name AS cb, sum(r.weight) AS w
    """
    edges: list[tuple[str, str, str, float]] = []
    cooc: dict[frozenset[str], float] = defaultdict(float)
    with driver.session(database=db) as session:
        for r in session.run(q_edges, rels=list(TYPED_RELATIONS)):
            if r["s"] and r["o"]:
                edges.append((r["s"], r["rel"], r["o"], float(r["conf"] or 1.0)))
        for r in session.run(q_cooc):
            cooc[frozenset((to_cls(r["ca"]), to_cls(r["cb"])))] += float(r["w"] or 0)

    return KGView(entity_types=entity_types, edges=edges, class_cooccurrence=dict(cooc)), unmapped


# ── Ontology checks ───────────────────────────────────────────────────────────

def check_ontology_structure(onto: Ontology, dup_ratio: float = 0.88, *,
                             show_iris: bool = False) -> list[Issue]:
    issues: list[Issue] = []

    for spec in onto.properties.values():
        if spec.name.startswith("coOccurs") or spec.name == "typedRelation":
            continue
        if onto.is_top(spec.domain) and onto.is_top(spec.range):
            issues.append(Issue(
                "ontology", "vacuous_signature", 0.45, relation=spec.name,
                evidence=f"domain={spec.domain or '-'}, range={spec.range or '-'}",
                question=f"Which classes may be subject and object of '{spec.name}'? "
                         "Add rdfs:domain/rdfs:range so violations become detectable.",
            ))

    if not onto.disjoint and len(onto.labels) > 2:
        issues.append(Issue(
            "ontology", "missing_disjointness", 0.6,
            evidence=f"{len(onto.labels)} classes, 0 disjointness axioms",
            question="Are there classes that must not share an instance? "
                     "Only assert disjointness where it follows from the intended model.",
        ))

    ids = sorted(onto.labels)
    for i, a in enumerate(ids):
        na = _norm(onto.labels[a])
        for b in ids[i + 1:]:
            nb = _norm(onto.labels[b])
            if not na or not nb:
                continue
            if na == nb:
                sev, ratio = 0.9, 1.0
            else:
                ratio = difflib.SequenceMatcher(None, na, nb).ratio()
                if ratio < dup_ratio:
                    continue
                sev = 0.6
            issues.append(Issue(
                "ontology", "near_duplicate_class", sev,
                subject=a if show_iris else onto.labels[a], obj=b if show_iris else onto.labels[b],
                evidence=f"normalised-label similarity {ratio:.2f}",
                question=f"Are '{onto.labels[a]}' and '{onto.labels[b]}' the same class? "
                         "Merge (owl:equivalentClass) or document the difference.",
            ))

    if onto.top:
        non_top = [c for c in onto.labels if c != onto.top]
        direct = [c for c in non_top if onto.parents.get(c, set()) <= {onto.top}]
        if len(non_top) > 10 and len(direct) / len(non_top) > 0.8:
            issues.append(Issue(
                "ontology", "flat_taxonomy", 0.5, subject=onto.top,
                evidence=f"{len(direct)}/{len(non_top)} classes are direct children of {onto.top}",
                question="Group classes into intermediate superclasses so that subclass "
                         "reasoning and class-level gap statistics become meaningful.",
            ))

    sub_graph = nx.DiGraph(sorted((c, p) for c, ps in onto.parents.items() for p in ps))
    for comp in nx.strongly_connected_components(sub_graph):
        if len(comp) < 2:
            continue
        cycle = nx.find_cycle(sub_graph.subgraph(comp), source=min(comp))
        members = [cycle[0][0]] + [v for _, v in cycle]
        path = " -> ".join(members if show_iris else [_label(onto, c) for c in members])
        issues.append(Issue(
            "ontology", "subclass_cycle", 1.0, subject=path,
            evidence=f"{len(comp)} classes are mutually subClassOf each other and "
                     f"therefore logically equivalent: "
                     f"{sorted(_label(onto, c) for c in comp)[:10]}",
            question="Is the equivalence intentional? If not, which subclass axiom should change?",
        ))
    return issues


def check_class_usage(onto: Ontology, kg: KGView, unmapped: set[str],
                      min_instances: int = 20) -> list[Issue]:
    issues: list[Issue] = []
    counts: Counter[str] = Counter()
    for types in kg.entity_types.values():
        for t in types:
            for a in onto.ancestors(t):
                counts[a] += 1

    for cat in sorted(unmapped):
        issues.append(Issue(
            "ontology", "unmapped_category", 0.7, subject=cat,
            evidence=f"{counts.get(cat, 0)} KG entities use this category",
            question=f"Map category '{cat}' to an existing class or add it to the ontology.",
        ))

    for cid, lbl in onto.labels.items():
        if cid != onto.top and counts.get(cid, 0) == 0:
            issues.append(Issue(
                "ontology", "empty_class", 0.25, subject=lbl,
                evidence="no KG entity is typed with this class or a subclass",
                question=f"Is '{lbl}' still needed, or is the extractor missing its instances?",
            ))

    # Data-driven disjointness candidates (siblings that never co-type).
    co_typed: Counter[frozenset[str]] = Counter()
    for types in kg.entity_types.values():
        ts = sorted(types)
        for i, a in enumerate(ts):
            for b in ts[i + 1:]:
                co_typed[frozenset((a, b))] += 1
    siblings: dict[str, list[str]] = defaultdict(list)
    for c, ps in onto.parents.items():
        for p in ps:
            siblings[p].append(c)
    for kids in siblings.values():
        kids = sorted(k for k in kids if counts.get(k, 0) >= min_instances)
        for i, a in enumerate(kids):
            for b in kids[i + 1:]:
                pair = frozenset((a, b))
                if pair in onto.disjoint or co_typed.get(pair, 0) > 0:
                    continue
                support = min(counts[a], counts[b])
                issues.append(Issue(
                    "ontology", "suggested_disjointness",
                    round(min(0.55, 0.2 + 0.05 * math.log1p(support)), 3),
                    subject=_label(onto, a), obj=_label(onto, b),
                    evidence=f"{counts[a]} and {counts[b]} instances, none shared",
                    question=f"Can something be both '{_label(onto, a)}' and "
                             f"'{_label(onto, b)}'? If not, add owl:disjointWith.",
                ))
    return issues


# ── Conformance / fallacy checks ──────────────────────────────────────────────

def check_domain_range(kg: KGView, onto: Ontology) -> list[Issue]:
    issues: list[Issue] = []
    for s, rel, o, _ in kg.edges:
        spec = onto.property_for_relation(rel)
        if spec is None:
            continue
        for role, ent, req in (("domain", s, spec.domain), ("range", o, spec.range)):
            if onto.is_top(req):
                continue
            types = kg.entity_types.get(ent, set())
            if types and not _types_satisfy(types, req, onto):
                issues.append(Issue(
                    "fallacy", f"{role}_violation", 0.8, subject=s, relation=rel, obj=o,
                    evidence=f"{ent} is {sorted(_label(onto, t) for t in types)}; "
                             f"{role} requires {_label(onto, req)}",
                    question=f"Is the triple wrong, is '{ent}' mistyped, or is the "
                             f"{role} of '{spec.name}' too narrow?",
                ))
    return issues


def check_disjointness(kg: KGView, onto: Ontology) -> list[Issue]:
    issues: list[Issue] = []
    if not onto.disjoint:
        return issues
    for ent, types in kg.entity_types.items():
        closure = {a for t in types for a in onto.ancestors(t)}
        for pair in onto.disjoint:
            if pair <= closure:
                a, b = sorted(pair)
                issues.append(Issue(
                    "fallacy", "disjoint_violation", 0.95, subject=ent,
                    evidence=f"typed as both {_label(onto, a)} and {_label(onto, b)}",
                    question=f"Which type of '{ent}' is wrong (or are these two "
                             "different entities with the same name)?",
                ))
    return issues


def _effective_semantics(onto: Ontology | None) -> dict[str, set[str]]:
    sem = {r: set(v) for r, v in RELATION_SEMANTICS.items()}
    if onto is None:
        return sem
    for rel in TYPED_RELATIONS:
        spec = onto.property_for_relation(rel)
        if spec and spec.characteristics:
            declared = set(spec.characteristics)
            if "symmetric" in declared:
                sem.setdefault(rel, set()).discard("asymmetric")
                sem[rel].discard("acyclic")
            sem.setdefault(rel, set()).update(declared)
    return sem


def check_relation_logic(kg: KGView, onto: Ontology | None = None,
                         max_cycles: int = 50) -> list[Issue]:
    issues: list[Issue] = []
    sem = _effective_semantics(onto)
    by_rel: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for s, rel, o, conf in kg.edges:
        by_rel[rel].append((s, o, conf))

    for rel, triples in by_rel.items():
        props = sem.get(rel, set())
        pairs = {(s, o) for s, o, _ in triples}

        if "irreflexive" in props:
            for s, o, _ in triples:
                if s == o:
                    issues.append(Issue(
                        "fallacy", "self_loop", 0.9, subject=s, relation=rel, obj=o,
                        evidence=f"{rel} is intended to be irreflexive",
                        question=f"Does '{s}' really {_QUESTION_VERB.get(rel, rel)} itself? "
                                 "Likely an entity-linking or extraction error.",
                    ))

        if "asymmetric" in props:
            for s, o in sorted(pairs):
                if s < o and (o, s) in pairs:
                    issues.append(Issue(
                        "fallacy", "asymmetry_violation", 0.85, subject=s, relation=rel, obj=o,
                        evidence=f"both '{s} {rel} {o}' and '{o} {rel} {s}' are asserted",
                        question=f"Which direction of {rel} between '{s}' and '{o}' is correct?",
                    ))

        if "acyclic" in props:
            g = nx.DiGraph()
            for s, o, conf in triples:
                if s != o:
                    g.add_edge(s, o, conf=conf)
            sccs = [c for c in nx.strongly_connected_components(g) if len(c) > 2
                    or (len(c) == 2 and "asymmetric" not in props)]
            sccs.sort(key=len, reverse=True)
            for comp in sccs[:max_cycles]:
                sub = g.subgraph(comp)
                cycle = nx.find_cycle(sub, source=next(iter(comp)))
                weakest = min(sub.edges(data=True), key=lambda e: e[2]["conf"])
                path = " -> ".join([cycle[0][0]] + [v for _, v in cycle])
                issues.append(Issue(
                    "fallacy", "relation_cycle",
                    0.8 if "asymmetric" in props else 0.5,
                    subject=path, relation=rel,
                    evidence=f"{len(comp)} entities in a cycle; weakest edge "
                             f"{weakest[0]} -> {weakest[1]} (conf {weakest[2]['conf']:.2f})",
                    question=f"{rel} should form a hierarchy. Which edge in this cycle "
                             "is wrong (start with the weakest)?",
                ))

    if onto is not None:
        for s, o, _ in by_rel.get("IS_TYPE_OF", []):
            ts, to = kg.entity_types.get(s), kg.entity_types.get(o)
            if not ts or not to or s == o:
                continue
            anc_s = {a for t in ts for a in onto.ancestors(t)} - {onto.top}
            anc_o = {a for t in to for a in onto.ancestors(t)} - {onto.top}
            if not anc_s & anc_o:
                issues.append(Issue(
                    "fallacy", "taxonomic_incoherence", 0.5, subject=s, relation="IS_TYPE_OF", obj=o,
                    evidence=f"{s}: {sorted(_label(onto, t) for t in ts)}; "
                             f"{o}: {sorted(_label(onto, t) for t in to)}",
                    question=f"If '{s}' is a kind of '{o}', should they not share a class? "
                             "Fix the relation or one of the types.",
                ))
    return issues


def _type_profiles(kg: KGView):
    """P(type | relation, position) and the prior P(type), fractional for multi-typed entities."""
    cond: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    prior: Counter[str] = Counter()
    for types in kg.entity_types.values():
        for t in types:
            prior[t] += 1.0 / len(types)
    for s, rel, o, _ in kg.edges:
        for pos, ent in (("s", s), ("o", o)):
            types = kg.entity_types.get(ent)
            if types:
                for t in types:
                    cond[(rel, pos)][t] += 1.0 / len(types)
    total = sum(prior.values()) or 1.0
    p_prior = {t: c / total for t, c in prior.items()}
    p_cond = {k: {t: c / sum(v.values()) for t, c in v.items()} for k, v in cond.items()}
    support = {k: sum(v.values()) for k, v in cond.items()}
    return p_cond, p_prior, support


def check_types_sdtype(kg: KGView, onto: Ontology | None = None, threshold: float = 0.6,
                       min_edges_typed: int = 3, min_support: float = 5) -> list[Issue]:
    """SDType (Paulheim & Bizer 2013): infer an entity's type from the relations it takes part in."""
    p_cond, p_prior, support = _type_profiles(kg)
    weight = {
        k: sum((p_prior.get(t, 0.0) - dist.get(t, 0.0)) ** 2 for t in set(p_prior) | set(dist))
        for k, dist in p_cond.items() if support[k] >= min_support
    }
    incidences: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for s, rel, o, _ in kg.edges:
        incidences[s].append((rel, "s"))
        incidences[o].append((rel, "o"))

    issues: list[Issue] = []
    for ent, inc in incidences.items():
        keys = [k for k in inc if k in weight]
        wsum = sum(weight[k] for k in keys)
        if not keys or wsum <= 0:
            continue
        scores: Counter[str] = Counter()
        for k in keys:
            for t, p in p_cond[k].items():
                scores[t] += weight[k] * p / wsum
        best, score = scores.most_common(1)[0]
        if score < threshold:
            continue
        asserted = kg.entity_types.get(ent, set())
        if not asserted:
            issues.append(Issue(
                "gap", "missing_type", round(score, 3), subject=ent, obj=_label(onto, best),
                evidence=f"SDType score {score:.2f} from {len(keys)} relation incidences",
                question=f"'{ent}' has no class. Is it a '{_label(onto, best)}'?",
            ))
        elif len(inc) >= min_edges_typed:
            related = set()
            for t in asserted:
                related |= onto.ancestors(t) if onto else {t}
            if onto:
                related |= {c for c in onto.labels if asserted & onto.ancestors(c)}
            if best not in related:
                issues.append(Issue(
                    "fallacy", "possible_mistyping", round(0.8 * score, 3), subject=ent,
                    obj=_label(onto, best),
                    evidence=f"asserted {sorted(_label(onto, t) for t in asserted)}, "
                             f"relations suggest {_label(onto, best)} ({score:.2f})",
                    question=f"Is '{ent}' really {sorted(_label(onto, t) for t in asserted)}, "
                             f"or a '{_label(onto, best)}'?",
                ))
    return issues


def check_triple_plausibility(kg: KGView, onto: Ontology | None = None,
                              threshold: float = 0.05, min_support: float = 20) -> list[Issue]:
    """SDValidate-style: flag triples whose endpoint types are rare for the relation."""
    p_cond, _, support = _type_profiles(kg)
    issues: list[Issue] = []
    for s, rel, o, conf in kg.edges:
        ts, to = kg.entity_types.get(s), kg.entity_types.get(o)
        if not ts or not to:
            continue
        if support.get((rel, "s"), 0) < min_support or support.get((rel, "o"), 0) < min_support:
            continue
        ps = max(p_cond[(rel, "s")].get(t, 0.0) for t in ts)
        po = max(p_cond[(rel, "o")].get(t, 0.0) for t in to)
        plaus = min(ps, po)
        if plaus < threshold:
            issues.append(Issue(
                "fallacy", "implausible_triple",
                round(0.4 + 0.4 * (1 - plaus / threshold) * (1.5 - min(conf, 1.0)) / 1.5, 3),
                subject=s, relation=rel, obj=o,
                evidence=f"P(subject type|{rel})={ps:.3f}, P(object type|{rel})={po:.3f}, "
                         f"extractor confidence {conf:.2f}",
                question=f"Does '{s}' really {_QUESTION_VERB.get(rel, rel)} '{o}'? "
                         "This type combination is rare for this relation.",
            ))
    return issues


# ── Gap checks ────────────────────────────────────────────────────────────────

def check_relative_completeness(kg: KGView, onto: Ontology | None = None,
                                min_peers: int = 8, min_ratio: float = 0.5,
                                max_per_class: int = 20) -> list[Issue]:
    """Recoin-style: entity lacks a (relation, direction) that most of its class peers have.

    Peers are entities of the same class that already carry at least one typed
    relation, so partial IE coverage does not inflate the gap counts.
    """
    has: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for s, rel, o, _ in kg.edges:
        has[s].add((rel, "out"))
        has[o].add((rel, "in"))

    members: dict[str, list[str]] = defaultdict(list)
    for ent in has:
        for t in kg.entity_types.get(ent, ()):
            members[t].append(ent)

    issues: list[Issue] = []
    for cls, ents in members.items():
        if len(ents) < min_peers:
            continue
        freq = Counter(k for e in ents for k in has[e])
        cls_issues = []
        for (rel, direction), n in freq.items():
            ratio = n / len(ents)
            if ratio < min_ratio:
                continue
            for e in ents:
                if (rel, direction) in has[e]:
                    continue
                prominence = min(1.0, len(has[e]) / 4)
                verb = _QUESTION_VERB.get(rel, rel.lower())
                q = (f"What does '{e}' {verb}?" if direction == "out"
                     else f"What does {verb} '{e}'?")
                cls_issues.append(Issue(
                    "gap", "relative_incompleteness",
                    round(ratio * (0.5 + 0.5 * prominence), 3),
                    subject=e, relation=f"{rel} ({direction})", obj=_label(onto, cls),
                    evidence=f"{n}/{len(ents)} ({ratio:.0%}) typed '{_label(onto, cls)}' "
                             f"entities have {direction}going {rel}; '{e}' has none",
                    question=q,
                ))
        cls_issues.sort(key=lambda i: i.severity, reverse=True)
        issues.extend(cls_issues[:max_per_class])
    return issues


def check_class_pair_gaps(kg: KGView, onto: Ontology | None = None,
                          min_lift: float = 1.5, min_weight: float = 20,
                          top_k: int = 50) -> list[Issue]:
    """Class pairs that co-occur far above chance but have no typed relation between instances."""
    if not kg.class_cooccurrence:
        return []
    marg: Counter[str] = Counter()
    for pair, w in kg.class_cooccurrence.items():
        a, b = (tuple(pair) * 2)[:2]
        marg[a] += w
        marg[b] += w
    total = sum(kg.class_cooccurrence.values()) or 1.0

    typed: Counter[frozenset[str]] = Counter()
    for s, _, o, _ in kg.edges:
        for ta in kg.entity_types.get(s, ()):
            for tb in kg.entity_types.get(o, ()):
                typed[frozenset((ta, tb))] += 1

    issues: list[Issue] = []
    for pair, w in kg.class_cooccurrence.items():
        if w < min_weight or typed.get(pair, 0) > 0:
            continue
        a, b = (tuple(pair) * 2)[:2]
        expected = marg[a] * marg[b] / (2 * total) if a != b else marg[a] ** 2 / (4 * total)
        lift = w / expected if expected else 0.0
        if lift < min_lift:
            continue
        allowed = _ontology_properties_between(onto, a, b) if onto else []
        note = (f"ontology allows {allowed}" if allowed
                else "ontology has no specific property for this pair")
        issues.append(Issue(
            "gap", "unexplained_class_pair",
            round(min(0.85, 0.3 + 0.1 * math.log(lift) + 0.05 * math.log10(w)), 3),
            subject=_label(onto, a), obj=_label(onto, b),
            evidence=f"co-occurrence weight {w:.0f}, lift {lift:.1f}, 0 typed relations; {note}",
            question=f"How do '{_label(onto, a)}' entities relate to "
                     f"'{_label(onto, b)}' entities? Extract or model this relation.",
        ))
    issues.sort(key=lambda i: i.severity, reverse=True)
    return issues[:top_k]


def _ontology_properties_between(onto: Ontology, a: str, b: str) -> list[str]:
    found = []
    anc_a, anc_b = onto.ancestors(a), onto.ancestors(b)
    for spec in onto.properties.values():
        if not _is_semantic_property(spec, onto):
            continue
        dom_ok_ab = onto.is_top(spec.domain) or spec.domain in anc_a
        rng_ok_ab = onto.is_top(spec.range) or spec.range in anc_b
        dom_ok_ba = onto.is_top(spec.domain) or spec.domain in anc_b
        rng_ok_ba = onto.is_top(spec.range) or spec.range in anc_a
        if (dom_ok_ab and rng_ok_ab) or (dom_ok_ba and rng_ok_ba):
            found.append(spec.name)
    return found


def check_uninstantiated_properties(kg: KGView, onto: Ontology) -> list[Issue]:
    used = {_norm(rel) for _, rel, _, _ in kg.edges}
    issues = []
    for spec in onto.properties.values():
        name = _display_name(spec.name)
        if name.startswith("coOccurs") or name in ("typedRelation", "coOccursWith"):
            continue
        if _norm(spec.name) not in used:
            issues.append(Issue(
                "gap", "uninstantiated_property", 0.35, relation=spec.name,
                evidence=f"domain={_label(onto, spec.domain) if spec.domain else '-'}, "
                         f"range={_label(onto, spec.range) if spec.range else '-'}; 0 KG triples",
                question=f"The ontology defines '{spec.name}' but the KG never uses it. "
                         "Add it to the extractor's relation set or drop it.",
            ))
    return issues


def annotate_topological_gaps(features: list[dict], kg: KGView, onto: Ontology | None = None,
                              min_size: int = 3) -> list[Issue]:
    """Re-read persistent H1/H2 features through the ontology.

    For each cavity: which classes are on its boundary, how many typed relations
    already connect its members, and whether the ontology allows the missing
    links. Cavities with no typed edges are unexplained co-discussion; if the
    ontology lacks a property for the involved classes, the gap is in the schema.
    """
    pair_typed: set[frozenset[str]] = {frozenset((s, o)) for s, _, o, _ in kg.edges}
    issues: list[Issue] = []
    for feat in features:
        members = [e for e in feat.get("entities", []) if e]
        if len(members) < min_size:
            continue
        n_pairs = len(members) * (len(members) - 1) / 2
        typed = sum(1 for i, a in enumerate(members) for b in members[i + 1:]
                    if frozenset((a, b)) in pair_typed)
        density = typed / n_pairs if n_pairs else 0.0
        cls_counts = Counter(t for e in members for t in kg.entity_types.get(e, ()))
        n_cls = len(cls_counts)
        tot = sum(cls_counts.values()) or 1
        entropy = -sum(c / tot * math.log(c / tot) for c in cls_counts.values())
        diversity = entropy / math.log(n_cls) if n_cls > 1 else 0.0
        untyped = [e for e in members if not kg.entity_types.get(e)]

        classes = list(cls_counts)
        allowed = set()
        if onto:
            for i, a in enumerate(classes):
                for b in classes[i:]:
                    allowed.update(_ontology_properties_between(onto, a, b))
        if not classes:
            verdict = "members are untyped - type them first"
        elif allowed:
            verdict = f"KG gap: ontology allows {sorted(allowed)[:5]} but links are missing"
        else:
            verdict = "schema gap: ontology has no property connecting these classes"

        persistence = float(feat.get("persistence") or 0.0)
        severity = round(min(1.0, persistence) * (1 - density) * (0.5 + 0.5 * diversity), 3)
        dim = 2 if feat.get("type") == "void" else 1
        issues.append(Issue(
            "gap", "topological_cavity", severity,
            subject=", ".join(members[:12]) + (" ..." if len(members) > 12 else ""),
            obj=", ".join(sorted(_label(onto, c) for c in classes)[:6]),
            evidence=f"H{dim}, persistence {persistence:.2f}, {len(members)} entities, "
                     f"typed-edge density {density:.2f}, class diversity {diversity:.2f}, "
                     f"{len(untyped)} untyped; {verdict}",
            question="These concepts are discussed together but never linked across the hole. "
                     "Which mechanism or relation connects them, or is the cavity an artefact "
                     "of duplicate entities?",
        ))
    return issues


def load_topological_features(path: Path = DEFAULT_TOPOLOGY) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    feats = []
    for key, kind in (("h1_loops", "loop"), ("h2_voids", "void")):
        for f in data.get(key, []):
            feats.append({**f, "type": f.get("type", kind)})
    return feats


# ── Aggregate measures and orchestration ─────────────────────────────────────

def summary_measures(kg: KGView | None, onto: Ontology, issues: list[Issue]) -> dict:
    by_kind = Counter(i.kind for i in issues)
    out = {
        "ontology": {
            "classes": len(onto.labels),
            "object_properties": len(onto.properties),
            "semantic_properties": sum(_is_semantic_property(p, onto)
                                       for p in onto.properties.values()),
            "disjointness_axioms": len(onto.disjoint),
            "max_taxonomy_depth": max((len(onto.ancestors(c)) - 1 for c in onto.labels), default=0),
        },
        "issues_by_kind": dict(by_kind.most_common()),
        "issues_by_family": dict(Counter(i.family for i in issues)),
    }
    if kg is not None:
        endpoints = [e for s, _, o, _ in kg.edges for e in (s, o)]
        typed_endpoints = sum(1 for e in endpoints if kg.entity_types.get(e))
        n_edges = len(kg.edges) or 1
        logic = sum(by_kind.get(k, 0) for k in ("self_loop", "asymmetry_violation"))
        dr = by_kind.get("domain_violation", 0) + by_kind.get("range_violation", 0)
        out["kg"] = {
            "typed_entities": len(kg.entity_types),
            "typed_relation_edges": len(kg.edges),
            "endpoint_type_coverage": round(typed_endpoints / (len(endpoints) or 1), 4),
            "domain_range_violation_rate": round(dr / n_edges, 4),
            "logic_violation_rate": round(logic / n_edges, 4),
            "relation_cycles": by_kind.get("relation_cycle", 0),
        }
    return out


def run_checks(onto: Ontology, kg: KGView | None = None, unmapped: set[str] | None = None,
               topo_features: list[dict] | None = None) -> list[Issue]:
    issues = check_ontology_structure(onto)
    if kg is not None:
        issues += check_class_usage(onto, kg, unmapped or set())
        issues += check_domain_range(kg, onto)
        issues += check_disjointness(kg, onto)
        issues += check_relation_logic(kg, onto)
        issues += check_types_sdtype(kg, onto)
        issues += check_triple_plausibility(kg, onto)
        issues += check_relative_completeness(kg, onto)
        issues += check_class_pair_gaps(kg, onto)
        issues += check_uninstantiated_properties(kg, onto)
        if topo_features:
            issues += annotate_topological_gaps(topo_features, kg, onto)
    issues.sort(key=lambda i: i.severity, reverse=True)
    return issues


def _spreadsheet_text(value: str) -> str:
    """Stop spreadsheet applications from evaluating report text as formulas."""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) or (
        value.startswith(("\t", "\r", "\n"))
    ) else value


def write_outputs(issues: list[Issue], summary: dict, output_dir: Path = OUTPUT_DIR,
                  top_n: int | None = 100) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "ontology_review_queue.csv"
    json_path = output_dir / "ontology_conformance.json"
    cols = ["family", "kind", "severity", "subject", "relation", "object", "evidence", "question",
            "level"]

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in issues:
            w.writerow([i.family, i.kind, i.severity, *(_spreadsheet_text(v) for v in
                       (i.subject, i.relation, i.obj, i.evidence, i.question)), i.level])
    json_path.write_text(json.dumps(
        {"summary": summary, "top_issues": [asdict(i) for i in issues[:top_n]]},
        indent=2, ensure_ascii=False), encoding="utf-8")
    return {"csv": csv_path, "json": json_path}


def run(driver=None, year: int | None = None, ontology_path: Path | str = DEFAULT_ONTOLOGY,
        topology_path: Path = DEFAULT_TOPOLOGY, **kwargs) -> dict:
    if year is not None:
        logger.info("ontology_conformance ignores --year (typed relations are not time-sliced)")
    onto = load_ontology(ontology_path)
    kg, unmapped = (None, set())
    if driver is not None:
        kg, unmapped = load_kg_from_neo4j(driver, onto)
    issues = run_checks(onto, kg, unmapped, load_topological_features(topology_path))
    summary = summary_measures(kg, onto, issues)
    paths = write_outputs(issues, summary)

    print(f"  Ontology: {summary['ontology']}")
    if "kg" in summary:
        print(f"  KG      : {summary['kg']}")
    print("  Issues  : " + ", ".join(f"{k}={v}" for k, v in summary["issues_by_kind"].items()))
    for i in issues[:10]:
        print(f"   [{i.severity:.2f}] {i.kind}: {i.subject} {i.relation} {i.obj}".rstrip())
    print(f"  Saved: {paths['csv']}\n  Saved: {paths['json']}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Ontology-KG conformance, gap and fallacy checks.")
    p.add_argument("--ontology", default=str(DEFAULT_ONTOLOGY))
    p.add_argument("--topology", default=str(DEFAULT_TOPOLOGY),
                   help="knowledge_gaps.json from void_extraction (optional)")
    p.add_argument("--no-neo4j", action="store_true", help="run ontology-only checks")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)

    driver = None
    if not args.no_neo4j:
        from analysis.neo4j_utils import get_driver
        driver = get_driver()
    try:
        run(driver, ontology_path=args.ontology, topology_path=Path(args.topology))
    finally:
        if driver is not None:
            driver.close()


if __name__ == "__main__":
    main()
