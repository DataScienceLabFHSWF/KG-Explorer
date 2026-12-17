"""Export the Neo4j fusion KG as RDF and run the generic review hints on it.

The export uses the IRIs of the generated ontology (``output/fusion_ontology.ttl``):
entities become ``fusionkb:`` individuals typed with the ontology class of their
category, typed relations use the ontology property whose
``fusionkg:neo4jRelType`` matches, and each paper is a context linked to the
entities it mentions via ``fusionkg:mentions``.

Usage
-----
    python -m analysis.export_kg_rdf                      # export + review hints
    python -m analysis.export_kg_rdf --no-review          # export only
    python -m analysis.export_kg_rdf --out output/fusion_kg.ttl --ontology output/fusion_ontology.ttl
"""
from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS

from analysis.ontology_conformance import RELATION_SEMANTICS, _local, _norm
from analysis.ontology_generator import FUSIONKB, FUSIONKG, _safe_local

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output")
DEFAULT_ONTOLOGY = OUTPUT_DIR / "fusion_ontology.ttl"
DEFAULT_KG = OUTPUT_DIR / "fusion_kg.ttl"
MENTIONS = FUSIONKG["mentions"]
PAPER = Namespace(str(FUSIONKB) + "paper_")

_Q_TYPED = """
MATCH (a:Entity)-[r]->(b:Entity)
WHERE type(r) IN $rels AND a.name_norm IS NOT NULL AND b.name_norm IS NOT NULL
RETURN a.name_norm AS s, type(r) AS rel, b.name_norm AS o
"""
_Q_MENTIONS = """
MATCH (p:Paper)-[:MENTIONS]->(e:Entity)
WHERE p.paper_id IS NOT NULL AND e.name_norm IS NOT NULL
RETURN p.paper_id AS paper, e.name_norm AS entity
"""
_Q_PAPERS = """
MATCH (p:Paper) WHERE p.paper_id IS NOT NULL
RETURN p.paper_id AS paper, p.title AS title, p.year_published AS year
"""


def entity_iri(name: str) -> URIRef:
    return FUSIONKB[_safe_local(name) or "unnamed"]


def ontology_index(onto: Graph) -> tuple[dict[str, URIRef], dict[str, URIRef]]:
    """Category name -> class IRI and Neo4j relationship type -> property IRI."""
    classes: dict[str, URIRef] = {}
    for t in (OWL.Class, RDFS.Class):
        for c in onto.subjects(RDF.type, t):
            if isinstance(c, URIRef):
                classes.setdefault(_norm(_local(c)), c)
                for lbl in onto.objects(c, RDFS.label):
                    classes.setdefault(_norm(str(lbl)), c)
    relations: dict[str, URIRef] = {}
    for p, rel in onto.subject_objects(FUSIONKG["neo4jRelType"]):
        if isinstance(p, URIRef):
            relations[str(rel)] = p
    for p in onto.subjects(RDF.type, OWL.ObjectProperty):
        if isinstance(p, URIRef):
            relations.setdefault(_norm(_local(p)), p)
    return classes, relations


def build_kg_graph(onto: Graph, entity_categories: dict[str, Iterable[str]],
                   typed_edges: Iterable[tuple[str, str, str]],
                   mentions: Iterable[tuple[str, str]],
                   papers: Iterable[tuple[str, str | None, object]] = ()) -> Graph:
    """Build the instance graph. Unknown categories/relations keep a ``fusionkg:`` IRI
    so the review hints report them as undeclared instead of dropping them."""
    classes, relations = ontology_index(onto)
    g = Graph()
    g.bind("fusionkg", FUSIONKG)
    g.bind("fusionkb", FUSIONKB)
    g.bind("dcterms", DCTERMS)

    def add_entity(name: str) -> URIRef:
        iri = entity_iri(name)
        g.add((iri, RDFS.label, Literal(name)))
        return iri

    for name, cats in entity_categories.items():
        iri = add_entity(name)
        for cat in cats:
            g.add((iri, RDF.type, classes.get(_norm(cat)) or FUSIONKG[_safe_local(cat)]))
    for s, rel, o in typed_edges:
        prop = relations.get(rel) or relations.get(_norm(rel)) or FUSIONKG[_safe_local(rel)]
        g.add((add_entity(s), prop, add_entity(o)))
    for paper, entity in mentions:
        g.add((PAPER[_safe_local(str(paper))], MENTIONS, add_entity(entity)))
    for paper, title, year in papers:
        iri = PAPER[_safe_local(str(paper))]
        if title:
            g.add((iri, DCTERMS.title, Literal(str(title))))
        if year:
            g.add((iri, DCTERMS.date, Literal(str(year))))
    return g


def fetch_kg_graph(driver, onto: Graph, database: str | None = None) -> Graph:
    from analysis.neo4j_utils import fetch_entity_categories, get_database

    db = database or get_database()
    entity_categories, _ = fetch_entity_categories(driver, database=db)
    with driver.session(database=db) as session:
        typed = [(r["s"], r["rel"], r["o"])
                 for r in session.run(_Q_TYPED, rels=list(RELATION_SEMANTICS))]
        mentions = [(r["paper"], r["entity"]) for r in session.run(_Q_MENTIONS)]
        papers = [(r["paper"], r["title"], r["year"]) for r in session.run(_Q_PAPERS)]
    return build_kg_graph(onto, entity_categories, typed, mentions, papers)


def review_args(ontology: Path, kg: Path, onto: Graph, output_dir: Path) -> list[str]:
    """kg_review_hints arguments: papers as contexts, intended strict orders as acyclic."""
    _, relations = ontology_index(onto)
    args = ["--ontology", str(ontology), "--kg", str(kg), "--output-dir", str(output_dir),
            "--member-predicate", f"<{MENTIONS}>"]
    for rel, chars in sorted(RELATION_SEMANTICS.items()):
        if "acyclic" in chars and rel in relations:
            args += ["--acyclic", f"<{relations[rel]}>"]
    return args


def export_and_review(driver, ontology: Path = DEFAULT_ONTOLOGY, out: Path = DEFAULT_KG,
                      output_dir: Path = OUTPUT_DIR / "review_hints", database: str | None = None,
                      review: bool = True) -> int:
    if not ontology.is_file():
        raise FileNotFoundError(f"ontology not found: {ontology} "
                                "(run: python run_analysis.py ontology)")
    onto = Graph().parse(ontology)
    graph = fetch_kg_graph(driver, onto, database)
    out.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(out, format="turtle")
    print(f"Exported {len(graph)} triples to {out}")
    if not review:
        return 0

    from analysis import kg_review_hints

    return kg_review_hints.main(review_args(ontology, out, onto, output_dir))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export the Neo4j KG to RDF and run review hints.")
    p.add_argument("--ontology", type=Path, default=DEFAULT_ONTOLOGY)
    p.add_argument("--out", type=Path, default=DEFAULT_KG)
    p.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "review_hints")
    p.add_argument("--database", default=None)
    p.add_argument("--no-review", action="store_true", help="only write the RDF export")
    args = p.parse_args(argv)
    if not args.ontology.is_file():
        p.error(f"ontology not found: {args.ontology} (run: python run_analysis.py ontology)")

    from analysis.neo4j_utils import get_driver

    driver = get_driver()
    try:
        return export_and_review(driver, args.ontology, args.out, args.output_dir,
                                 args.database, review=not args.no_review)
    finally:
        driver.close()


def run(driver=None, year: int | None = None):
    """Entry point for run_analysis.py (the export always covers all years)."""
    if year is not None:
        logger.warning("review_hints ignores --year; the export covers the whole KG")
    if driver is None:
        return main([])
    return export_and_review(driver)


if __name__ == "__main__":
    raise SystemExit(main())
