# Gap and Fallacy Measures for Ontology + KG

This document answers one question: given an ontology and a knowledge graph built against it, which measures should flag gaps (missing knowledge) and fallacies (likely wrong or contradictory knowledge) for a human to resolve?

It surveys work from the main semantic-web, KR, data-management, and ML venues (ISWC, ESWC, WWW, IJCAI, KR, AAAI, ICDE/VLDB, WSDM, NeurIPS, ICLR, AISTATS). It maps each method to what this repository already does and to what [`analysis/ontology_conformance.py`](../analysis/ontology_conformance.py) now adds.

## 1. Two kinds of problems

Paulheim's KG-refinement survey [P17] splits refinement into **completion** (adding missing knowledge) and **error detection** (finding wrong knowledge). Combined with the ontology-evaluation literature [Gan06, PV14], that gives three families of review items:

| Family | Meaning | Typical resolution by a human |
|---|---|---|
| `ontology` | The schema is wrong, missing, or too weak to check anything | Add, merge, or fix axioms |
| `fallacy` | A KG statement contradicts the ontology, the intended relation semantics, or the data's own regularities | Delete the triple, retype the entity, or relax the axiom |
| `gap` | Something is probably true but not stated | Extract, curate, or ingest new sources |

Every item in the review queue includes a concrete `question`. Severity ranks the items so the curator's time goes where it matters most.

## 2. What the repo already had (structure-only)

| Signal | Module | Literature |
|---|---|---|
| Persistent H1/H2 cavities (Vietoris–Rips on co-occurrence distance) | `tda_analysis.py`, `void_extraction.py`, `community_scoped.py` | Carlsson 2009; Bauer 2021; Sizemore et al. 2018 [Siz18] |
| Spectral gaps, Fiedler vector, heat kernel | `spectral_analysis.py` | Chung 1997 |
| Ollivier/Forman curvature bottlenecks, articulation points, bridges | `advanced_gaps.py` | Ni et al. 2019 [Ni19]; Topping et al. ICLR 2022 [Top22] |
| Structural holes (Burt) | `structural_holes.py` | Burt 1992 |
| Missing links (CN/AA/RA, embeddings) | `link_prediction.py`, `graph_embeddings.py` | Liben-Nowell & Kleinberg 2007 |
| Semantic-but-not-structural pairs, diffusion-cold pairs | `semantic_gaps.py`, `diffusion_gaps.py` | Buehler 2025; Kondor & Lafferty ICML 2002 |
| FCA implications between categories | `fca_analysis.py` | Ganter & Wille 1999 |

None of these modules reads the ontology. A cavity or missing link cannot tell you whether the schema permits the missing statement, whether existing statements break the schema, or whether the schema is itself incoherent. Section 3 fills that gap.

## 3. Literature map and measures

Status: **impl.** = implemented in `ontology_conformance.py`; **prop.** = proposed next step.

### 3.1 Ontology logic: consistency, coherence, debugging

| Method / measure | Source | What it gives the human | Status |
|---|---|---|---|
| OWL DL reasoning: inconsistency and unsatisfiable classes | HermiT, Pellet, ELK | Hard contradictions. Requires disjointness, domain/range, and functional axioms to exist. | prop. (needs axioms first) |
| Justifications: minimal axiom sets that entail an error | Kalyanpur et al. ISWC 2007; Horridge, Parsia & Sattler ISWC 2008 (laconic justifications) | *Why* something is contradictory, as a small explanation | prop. (owlready2 + Pellet, or OWL API) |
| MIPS/MUPS axiom pinpointing | Schlobach & Cornet IJCAI 2003 | Smallest set of axioms to repair | prop. |
| Inconsistency **measures** with Shapley blame per axiom | Hunter & Konieczny, AIJ 2010; Thimm 2018 | Ranks axioms and triples by how much they contribute to conflict, which is a natural priority for the review queue | prop. |
| OntoClean meta-properties (rigidity, identity, unity) | Guarino & Welty, CACM 2002 | Taxonomy fallacies, e.g. a role placed as a subclass of a type | prop. (manual tagging) |
| Pitfall catalogue (OOPS!) | Poveda-Villalón et al., IJSWIS 2014 [PV14] | Missing domain/range, missing disjointness, cycles, duplicates | **impl.** `vacuous_signature`, `missing_disjointness`, `subclass_cycle`, `near_duplicate_class`, `flat_taxonomy` |
| Learned disjointness axioms | Völker et al. ESWC 2007 (LeDA) | Candidate `owl:disjointWith` that makes the reasoner useful | **impl.** `suggested_disjointness` (co-typing evidence) |
| Competency-question coverage | Grüninger & Fox 1995; Ren et al. ESWC 2014 | "Can the KG answer CQ *k*?" A failed CQ is a gap | prop. Reuse `kgbuilder/data/fusion_competency_questions.txt` together with `answer_gap_report.py` |

### 3.2 Shape and constraint validation

| Method / measure | Source | Status |
|---|---|---|
| SHACL shapes and violation reports | W3C SHACL Rec. 2017 (pySHACL) | prop. Generate shapes from `PropertySpec` domain/range |
| Test-driven quality (RDFUnit): domain/range/cardinality test patterns | Kontokostas et al. WWW 2014 | **impl.** `domain_violation`, `range_violation`, `disjoint_violation`, with subclass closure |
| Mining shapes with support and confidence from large KGs (QSE) | Rabbani, Lissandrini & Hose, PVLDB 2023 | prop. Low-confidence shapes mark the triples a human should inspect |
| Linked-data quality dimensions (completeness, consistency, conciseness…) | Zaveri et al. SWJ 2016 | Used as the overall framework for `summary_measures` |

### 3.3 Statistical and rule-based error and gap detection (ontology-light)

These methods work even when the ontology is weak, which is the situation here (Section 5).

| Method / measure | Source | Status |
|---|---|---|
| **SDType**: type from weighted relation–type distributions | Paulheim & Bizer ISWC 2013 | **impl.** `missing_type`, `possible_mistyping` |
| **SDValidate**: triples whose type combination is rare for the relation | Paulheim & Bizer IJSWIS 2014 | **impl.** `implausible_triple`, also weighted by extractor confidence |
| Relative completeness against peers (Recoin) | Balaraman, Razniewski & Nutt, WWW 2018 Companion | **impl.** `relative_incompleteness`, with a curator question such as "What does *X* use?" |
| Horn-rule mining with PCA confidence (AMIE/AMIE+) | Galárraga et al. WWW 2013; VLDBJ 2015 | prop. Rule body satisfied but head missing → gap; high-confidence rule violated → fallacy |
| Positive **and negative** rules (RuDiK) | Ortona, Meduri & Papotti, ICDE 2018 | prop. Negative rules detect contradictions without OWL axioms |
| Predicting completeness of an entity/relation | Galárraga et al. WSDM 2017; Darari et al. ISWC 2013 (completeness statements) | prop. Separates "unknown" from "known to be absent" |
| Negative knowledge and the open-world assumption | Arnaout et al. JWS 2021; Razniewski et al. ACM CSUR 2024 (survey) | Guides question phrasing: a gap is a question, not a negative fact |

### 3.4 Embedding-based plausibility

| Method / measure | Source | Status |
|---|---|---|
| Confidence-aware KG embeddings (CKRL) | Xie et al. AAAI 2018 | prop. Low triple score = suspicious |
| Triple trustworthiness (KGTtm) | Jia et al. WWW 2019 | prop. |
| Ontology embeddings: OWL2Vec\*, EL embeddings, Box2EL | Chen et al. Machine Learning 2021; Kulmanov et al. IJCAI 2019; Jackermeier et al. WWW 2024 | prop. Predict missing **subsumptions**, i.e. ontology gaps |
| LM-based subsumption prediction (BERTSubs) | Chen et al. WWW Journal 2023 | prop. Pairs naturally with `near_duplicate_class` |

### 3.5 Topological and geometric methods

| Method / measure | Source | Use here | Status |
|---|---|---|---|
| Persistent homology cavities as knowledge gaps | Sizemore et al., *Nature Human Behaviour* 2018 [Siz18]; Christianson et al., Proc. R. Soc. A 2020 | Already computed. **New:** each cavity is re-read through the ontology. A cavity whose classes the ontology can link is a **KG gap** (extract the missing links). One it cannot link is a **schema gap** (add a property). A cavity full of untyped or duplicate entities is an **artefact**. | **impl.** `topological_cavity` |
| Simplicial complexes of co-authorship and co-mention | Patania, Petri & Vaccarino, EPJ Data Sci. 2017; Petri et al. 2014 (homological scaffolds) | Higher-order (k-way) co-mention instead of pairwise. Cavities in the k-way complex are stricter gaps. | prop. |
| **Zigzag persistence** over time slices | Carlsson & de Silva, FoCM 2010 | Tracks when a cavity is born and filled across `--year` slices. A long-lived hole that is never filled is a strong research gap; one filled recently shows the field moving. | prop. |
| **Hodge decomposition** of edge flows (HodgeRank) | Jiang, Lim, Yao & Ye, Math. Prog. 2011; Schaub et al., SIAM Rev. 2020 | For **graded/comparative** claims (A outperforms B by x; τ_E ratios) the curl and harmonic share of the flow measures global inconsistency, and harmonic flow ≅ H1. **Caveat:** on unit-weight partial orders a transitive shortcut a→b→c, a→c already has non-zero curl, so for IS_TYPE_OF/CONTAINS use SCCs instead (as implemented). | prop. (once numeric comparative relations are extracted) |
| **Knowledge sheaves**: sheaf Laplacian energy as consistency | Gebhart, Hansen & Schrater, AISTATS 2023; Hansen & Ghrist, JACT 2019; Bodnar et al. NeurIPS 2022 | Relation types become restriction maps between entity "stalks". The per-edge energy ‖F_u x_u − F_v x_v‖² is a local inconsistency score that respects relation types. This is the most principled typed-topological fallacy measure in the literature. | prop. (train with ontology types as stalk constraints) |
| Ricci curvature and over-squashing bottlenecks | Ni et al. Sci. Rep. 2019; Topping et al. ICLR 2022 | Already used for bridges. **New idea:** compute curvature per ontology class-pair to find class interfaces that are thin. | partly impl. (`advanced_gaps.py`) |
| Mapper graph of entity embeddings coloured by ontology class | Singh, Mémoli & Carlsson 2007 | Mapper nodes that mix incompatible classes reveal type confusion; flares reveal under-connected sub-topics | prop. |

## Validating a curated ontology

Use the [offline checker](../analysis/ontology_validation.py) for authored
ontologies. Use the existing Neo4j `conformance` command for fusion-specific KG
gap discovery and topology. The offline checker uses the supplied named
classes and axioms, not the extraction pipeline's relation defaults.

```powershell
python -m analysis.ontology_validation --ontology .\curated.ttl --output-dir .\output\curated-review
python -m analysis.ontology_validation --ontology .\curated.ttl --data .\snapshot.ttl --shapes .\policy.ttl
```

- **Ontology review:** flags near-duplicate labels, subclass cycles, and weak
  property signatures for human review. A subclass cycle implies equivalence;
  that may be intended. The checker uses full IRIs, so terms from different
  namespaces are not merged.
- **Named-class logic:** reports classes forced empty by named subclass,
  equivalence, disjointness, or `owl:Nothing` axioms. It separately reports
  individuals whose explicit types (including inherited types) contradict those
  axioms. An empty class is not, on its own, a globally inconsistent ontology.
  This is not an OWL DL reasoner: it does not reason over anonymous class
  expressions, property entailments, cardinality, or individual equality.
- **SHACL policy:** pass a trusted shapes file to check the RDF snapshot or,
  without `--data`, the ontology graph itself. Use `--data` alone to check its
  asserted types against the named-class axioms. SHACL Core shapes must declare
  standard targets. Use `--inference rdfs` when policy should validate inferred
  types; the default `none` does not materialise domain/range types. Keep
  completeness requirements (e.g. minimum count) in curated shapes rather
  than interpreting OWL domain/range as closed-world constraints.

Accepted inputs are Turtle (`.ttl`), N-Triples (`.nt`), and RDF/XML (`.rdf` or
`.owl`). The checker does not fetch OWL imports; merge the required modules into
one local file and remove the import declarations. Use these commands with
trusted files. For a full OWL DL consistency check, use a DL reasoner separately.

The command writes `ontology_conformance.json` and `ontology_review_queue.csv`
under `output/ontology_validation/` or the specified `--output-dir`. JSON
includes input paths, counts by kind and level, optional SHACL conformance
status and all findings in `top_issues`. CSV includes the affected terms,
evidence, and a review question. Exit codes: `0` passes the selected gate;
`1` writes findings and fails the gate; `2` means validation could not run.
The default `--fail-on error` blocks named-class errors and SHACL violations,
but not advisory lint or SHACL warnings/info. `--fail-on warning` is stricter;
`--fail-on never` still returns `2` if validation cannot run. In CI, use a
fresh output directory to avoid confusing old reports with a failed run.

**KG Workbench comparison:** its [hierarchy guard](https://github.com/cedricdcc/kg-workbench/blob/990a78207b725cd17178cc9a43d489cdfd43992c/src/features/ontology/utils/hierarchy-validation.ts)
checks proposed parent edits. Its [reasoner service](https://github.com/cedricdcc/kg-workbench/tree/990a78207b725cd17178cc9a43d489cdfd43992c/services/reasoner)
combines pySHACL with RDFS/OWL 2 RL materialisation for background jobs.
This checker uses pySHACL too, but takes files directly and reports findings
without requiring the Workbench UI, job queue, or RDF store.

## Review hints for any KG

[`analysis/kg_review_hints.py`](../analysis/kg_review_hints.py) applies the
measures in this document to any OWL/RDFS ontology and RDF instance graph,
within the axiom subset listed under "What the ontology may declare" below.
It does not depend on Neo4j, the paper graph, or the fusion relation defaults.
Relation semantics come only from the ontology (property characteristics,
domain/range, disjointness) and from explicit CLI flags.

```powershell
# Typed relations only
python -m analysis.kg_review_hints --ontology .\onto.ttl --kg .\kg.ttl
# With contexts: entity ex:mentionedIn doc (or doc ex:hasMember entity)
python -m analysis.kg_review_hints --ontology .\onto.ttl --kg .\kg.ttl --context-predicate ex:mentionedIn
# Each named graph is a context (provenance per source)
python -m analysis.kg_review_hints --ontology .\onto.ttl --kg .\kg.trig --named-graph-contexts
# Comparison relations ("s P o" = s ranks above o) and extra strict orders
python -m analysis.kg_review_hints --ontology .\onto.ttl --kg .\kg.ttl --graded ex:outperforms --acyclic ex:derivedFrom
```

A **context** is anything that states entities together: a document, source,
dataset, event, or named graph. The fusion paper graph is one example
(`entity mentionedIn paper`). Contexts are optional; without them, only the
typed-relation analyses run. Property arguments accept full IRIs, `<IRI>`, or
CURIEs with prefixes declared in the inputs. Hints identify terms by CURIE
where a prefix is bound, otherwise by `<IRI>`.

**What the ontology may declare.** Named classes (`owl:Class`, `rdfs:Class`)
with `rdfs:subClassOf` and disjointness; `owl:ObjectProperty` and
`owl:DatatypeProperty` with domain, range, and OWL property characteristics; and
plain `rdf:Property`, which counts as literal-valued when its range is a
datatype and as a relation otherwise. Annotation properties are ignored.
Undeclared literal-valued SKOS, DC, and DCTERMS predicates are treated as
annotations rather than reported as undeclared.

| Kind | Family | Signal | Needs |
|---|---|---|---|
| ontology lint, `unsatisfiable_named_class`, `inconsistent_asserted_types` | ontology / fallacy | As in [Validating a curated ontology](#validating-a-curated-ontology) | ontology (+ KG types) |
| `undeclared_class`, `undeclared_property`, `empty_class`, `suggested_disjointness` | ontology | KG uses terms the ontology does not declare; declared classes without instances; class pairs that never share instances | — |
| `domain_violation`, `range_violation`, `missing_type`, `possible_mistyping`, `implausible_triple`, `relative_incompleteness`, `uninstantiated_property` | fallacy / gap | §3.3 measures (SDType, SDValidate, relative completeness) on the RDF data | — |
| `self_loop`, `asymmetry_violation`, `relation_cycle` | fallacy | From `owl:IrreflexiveProperty`/`AsymmetricProperty`; a property that is transitive and asymmetric or irreflexive (or passed via `--acyclic`) is a strict order, so any cycle is an error candidate | — |
| `functional_conflict`, `inverse_functional_conflict` | fallacy | Several values for a (inverse-)functional property, unless linked by `owl:sameAs` | — |
| `ill_typed_literal`, `datatype_mismatch`, `domain_violation`, `functional_conflict` (literals) | fallacy | **Datatype properties**: invalid lexical form (`"soon"^^xsd:date`, error); datatype outside the declared range, honouring built-in derivation (`xsd:int` satisfies `xsd:decimal`; `"x"@en` is `rdf:langString`, not `xsd:string`); subject outside the domain; several distinct *values* of a functional datatype property (`5` and `"5.0"^^xsd:decimal` are one value) | — |
| `property_kind_mismatch` | fallacy | A literal on an object property, or an entity on a datatype property | — |
| `open_triad` | gap | **Triadic closure in the typed-relation flag complex.** Wedge a–b–c whose class pattern is closed by a direct a–c relation in ≥ 50 % of ≥ 20 instances, but not here | — |
| `comparison_cycle` | fallacy | **HodgeRank** on `--graded` properties: least-squares global ranking; the residual (curl + harmonic) share is the inconsistency ratio, and strongly connected components of the net-preference graph are reported with their cyclic triads | `--graded` |
| `open_context_triangle` | gap | **Missing 2-simplex.** Three entities pairwise share ≥ k contexts, but no context contains all three: the pairwise (flag) complex has a filled triangle that the context (Dowker) complex lacks | contexts |
| `context_hole` | gap | **Persistent 1-cycle not filled by typed relations (relative H1).** A chordless ring a–b–c–d in which each ring pair shares ≥ k contexts but the diagonals a–c and b–d share fewer. It is born at the weakest ring pair and dies when the stronger diagonal reaches the level; the evidence gives that range of support levels. A typed relation across a diagonal fills the hole, so such rings are counted (`holes_filled_by_typed_relations`) but not reported | contexts |
| `unlinked_context_pair` | gap | Pair shares ≥ k contexts but has no typed relation. Evidence says **KG gap** (ontology already has a fitting property) or **schema gap** (no property with a specific domain/range fits) | contexts |
| `unsupported_relation` | fallacy | Typed statement whose endpoints occur in contexts but never in the same one: no source states it | contexts |
| `unexplained_class_pair` | gap | Class pairs that co-occur in contexts much more than they are typed-linked | contexts |

**Topology without a metric.** General KGs rarely have a meaningful distance, so
this tool does not run Vietoris–Rips persistent homology (as `tda_analysis.py`
does on co-occurrence weights). The shared-context count is the filtration
parameter instead: `--min-pair-support` chooses the level at which the flag and
context complexes are compared. For `context_hole`, the persistence range over
all levels comes from a single run. For open triangles, repeat the run at
several levels to see which ones persist. Chordless rings longer than four are
not enumerated.

**Output contract** (`schema_version: kg-review-hints/1`), intended for UIs such
as the KG Workbench:

- `snapshot`: paths and SHA-256 of both inputs. Hints are only valid for that
  snapshot.
- `config`: thresholds and context/relation settings used.
- `summary`: ontology/KG counts, violation rates, topology statistics, and
  per-kind truncation counts.
- `hints[]`: `id` (stable hash of kind, subject, relation, object), `family`,
  `kind`, `severity` (0–1, ranks the queue), `level`, `subject`, `relation`,
  `object`, `members` (entity/class ids for highlighting), `labels`,
  `evidence`, `question`, and `decisions`. Decisions are
  `change_ontology`/`accept_as_intended` for ontology findings;
  `fix_kg`/`change_ontology`/`accept_as_intended` for fallacies; and
  `fix_kg`/`collect_evidence`/`change_ontology`/`no_relation_intended` for gaps.
  A UI can store decisions by `id` and hide them on the next run.

**Scaling and limits.**
- Contexts larger than `--max-context-size` (default 50) are not used for pair
  counts. Entities with more than `--max-degree` neighbours are not used as
  wedge centres. At most `--max-hints-per-entity` gap hints mention one entity,
  and each kind is capped by `--max-per-kind`; errors are never capped.
  Truncation is reported in `summary`.
- A synthetic KG with 130k triples (20k entities, 50k relations, 20k literal
  values, 5k contexts) runs in about 20 s.
- All hints are review leads, not proofs. Domain/range is read as a
  closed-world expectation for review, not as OWL entailment. No OWL DL
  reasoner runs; use `ontology_validation.py` with SHACL for stricter checks.
- Domains/ranges given as class expressions (`owl:unionOf`, …) and
  user-defined datatypes (`rdfs:Datatype` with facets) are not checked; they
  are listed in `summary.ontology.complex_signatures_unchecked`. Cardinality and
  value restrictions (`owl:Restriction`) are not evaluated. OWL imports are not
  fetched.

### Running it on the fusion KG

[`analysis/export_kg_rdf.py`](../analysis/export_kg_rdf.py) exports the Neo4j
KG to `output/fusion_kg.ttl` using the IRIs of the generated ontology, then runs
the review hints into `output/review_hints/`:

```powershell
python run_analysis.py --only ontology review_hints   # regenerate the ontology, then export + hints
python -m analysis.export_kg_rdf --no-review          # export only
```

- Entities become `fusionkb:` individuals (same local names as the ontology
  generator), typed with the ontology class whose label matches their category.
  Unmatched categories keep a `fusionkg:` IRI and appear as `undeclared_class`.
- Typed Neo4j relations map to the property whose `fusionkg:neo4jRelType`
  matches.
- Papers are the contexts (`paper fusionkg:mentions entity`, passed as
  `--member-predicate`), so open triangles and context holes are paper-level
  gaps.
- Relations marked `acyclic` in `RELATION_SEMANTICS` (`IS_TYPE_OF`,
  `CONTAINS`, `REQUIRES`) are passed as `--acyclic` until the ontology declares
  them as strict orders.
- `CO_OCCURS_WITH` edges are not exported, because the paper contexts already
  determine them.

## 4. Measures computed by `ontology_conformance.py`

Run it:

```powershell
python -m analysis.ontology_conformance              # ontology + Neo4j KG (+ knowledge_gaps.json if present)
python -m analysis.ontology_conformance --no-neo4j   # ontology-only checks
python run_analysis.py --only voids conformance      # refresh cavities first, then annotate them
```

Outputs:

- `output/ontology_review_queue.csv`: one row per issue with `family, kind, severity, subject, relation, object, evidence, question`, sorted by severity. Import it into a spreadsheet or annotation tool for curation.
- `output/ontology_conformance.json`: aggregate measures and the top 100 issues.

Aggregate measures (`summary_measures`):

| Measure | Definition |
|---|---|
| `semantic_properties` | Object properties with a non-trivial domain or range, excluding auto-generated `coOccurs_*` and `typedRelation` properties (they describe observed co-occurrence, not typed KG edges). When this is 0, no domain/range violation on typed relations can be detected. |
| `disjointness_axioms` | Number of named disjoint class pairs. At zero, these pairs cannot expose contradictions; other OWL axioms still can. |
| `max_taxonomy_depth` | Depth of the subclass closure. Very large values combined with cycles indicate auto-generated axioms. |
| `endpoint_type_coverage` | Share of typed-relation endpoints that have a class |
| `domain_range_violation_rate` | Domain/range violations ÷ typed edges |
| `logic_violation_rate` | (Self-loops + asymmetry violations) ÷ typed edges |
| `relation_cycles` | Strongly connected components in relations that should be partial orders |

Scoring formulas, defined so they can be cited in the paper:

- **SDType:** `score(e,t) = Σ_k w_k · P(t | k) / Σ_k w_k`, where `k = (relation, position)` and `w_k = Σ_t (P(t) − P(t|k))²`. The weight favours discriminative relations.
- **SDValidate-style plausibility:** `min(max_t∈T(s) P(t|r,subj), max_t∈T(o) P(t|r,obj))`. The triple is flagged below 0.05, and only when the relation has at least 20 typed incidences.
- **Relative incompleteness:** `ratio · (0.5 + 0.5 · min(1, deg_typed(e)/4))`. Here `ratio` is the share of class peers (with ≥1 typed relation) that have the relation in the same direction. Restricting peers this way means partial IE coverage does not inflate the gaps.
- **Class-pair gap lift:** `w_AB / (m_A m_B / 2W)` (configuration-model expectation on the class-level co-occurrence graph). A pair is flagged when lift ≥ 1.5 and there are 0 typed relations between its instances.
- **Topological cavity severity:** `persistence · (1 − typed_density) · (0.5 + 0.5 · normalised class entropy)`

### Intended relation semantics (assumptions to confirm)

The typed-IE relations are not yet axiomatised, so the module assumes the following (`RELATION_SEMANTICS`). Characteristics declared in the ontology override these.

| Relation | Irreflexive | Asymmetric | Acyclic | Symmetric |
|---|---|---|---|---|
| IS_TYPE_OF, CONTAINS | ✓ | ✓ | ✓ | |
| REQUIRES | ✓ | | ✓ (low severity) | |
| ACHIEVES | ✓ | ✓ | | |
| PRODUCES, IMPROVES, USES | ✓ | | | |
| COMPARES_TO | ✓ | | | ✓ |

When a domain expert confirms a row, encode it as an OWL property axiom (`owl:AsymmetricProperty`, `owl:IrreflexiveProperty`). It then becomes checkable by a reasoner too.

## 5. First results on the current ontology (`output/fusion_ontology.ttl`)

Running `--no-neo4j` on the generated ontology already surfaces fundamental problems:

1. **`subclass_cycle`, 26 classes in one strongly connected `rdfs:subClassOf` component.** Under OWL semantics `Concept`, `Heating Method`, `Chemical Element or Compound`, `Detection and Monitoring Systems`, … are all *equivalent classes*. The cause is [`ontology_generator.py`](../analysis/ontology_generator.py): it turns FCA implications (mined on a 200-entity sample) into `subClassOf` axioms, so mutual implications become cycles. Only acyclic implications with sufficient support should be emitted, and they should be emitted as candidate axioms for review rather than asserted.
2. **`near_duplicate_class` (14):** raw category spellings survive as separate classes (`Plasma property`/`Plasma Property`/`Plasma propertyy`, `Nuclear FusionSystemComponent`/…). `scripts/create_fusion_ontology.py` already has a `CANONICAL` map that should be applied in the generator too.
3. **`vacuous_signature` (8) and `semantic_properties = 0`:** the ontology has 40 object properties. The 30 auto-generated `coOccurs_*` properties do have specific domains and ranges (e.g. `coOccurs_Chemical_Element_or_Compound_Particle`: `Chemical_Element_or_Compound` → `Particle`), but they only restate which class pairs co-occurred, and the conformance check doesn't apply them to typed edges. All 8 typed relations the KG actually uses (`uses`, `contains`, `isTypeOf`, …) have domain and range `Entity`, so no domain/range violation on typed edges can be detected. The hand-written properties in `create_fusion_ontology.py` (`isComponentOf`, `measuredBy`, … with real domain/range) are not used by the KG, and the typed-IE vocabulary is not aligned with them.
4. **`missing_disjointness`:** with 0 disjointness axioms, overlapping class memberships cannot be caught by that rule. A reasoner can still find contradictions from other axioms.

Recommended order: fix 1 and 2, then align the typed-IE relations to properties with real signatures (3). After that, accept `suggested_disjointness` items from a KG run (4) and only then add a reasoner/justification pass.

## 6. Human-in-the-loop workflow

1. Run `conformance` after each KG build. Sort the queue by severity and filter by `family`.
2. The curator answers each `question` with one of: *fix KG* (delete/retype/merge), *fix ontology* (add/relax axiom), *new extraction target* (send to `daq.from_gap_report`), or *not an issue* (record as accepted).
3. Write accepted answers back as axioms or SHACL shapes. Each resolved item makes later checks stricter. Refinement works as a loop, not a one-off report [P17].
4. Track the aggregate measures over time (like `graph_evaluation.py` does for structure) to show that conformance improves.

## 7. Next steps, by expected value

1. Fix the ontology generator (cycles, duplicates) and give the typed relations real domain/range.
2. AMIE-style rule mining on typed relations, which yields both gaps (unsatisfied heads) and fallacies (violated high-confidence rules).
3. A reasoner plus justification pass (owlready2 + Pellet), with Shapley inconsistency values used to rank the axioms to fix.
4. Zigzag persistence over `--year` slices to separate persistent gaps from transient ones.
5. Knowledge-sheaf embeddings (typed restriction maps) for a typed, topological per-edge inconsistency score.
6. Hodge decomposition once comparative/quantitative relations are extracted.

## References

- [Gan06] Gangemi, A. et al. (2006). Modelling ontology evaluation and validation. ESWC.
- [P17] Paulheim, H. (2017). Knowledge graph refinement: A survey of approaches and evaluation methods. *Semantic Web* 8(3).
- [PV14] Poveda-Villalón, M., Gómez-Pérez, A., Suárez-Figueroa, M.C. (2014). OOPS! (OntOlogy Pitfall Scanner!). *IJSWIS* 10(2).
- [Siz18] Sizemore, A.E., Karuza, E.A., Giusti, C., Bassett, D.S. (2018). Knowledge gaps in the early growth of semantic feature networks. *Nature Human Behaviour* 2.
- [Ni19] Ni, C.-C., Lin, Y.-Y., Luo, F., Gao, J. (2019). Community detection on networks with Ricci flow. *Scientific Reports* 9.
- [Top22] Topping, J. et al. (2022). Understanding over-squashing and bottlenecks on graphs via curvature. ICLR.
- Arnaout, H., Razniewski, S., Weikum, G., Pan, J.Z. (2021). Negative statements considered useful. *J. Web Semantics* 71.
- Baader, F., Ganter, B., Sertkaya, B., Sattler, U. (2007). Completing description logic knowledge bases using formal concept analysis. IJCAI.
- Balaraman, V., Razniewski, S., Nutt, W. (2018). Recoin: Relative completeness in Wikidata. WWW Companion.
- Bodnar, C. et al. (2022). Neural sheaf diffusion. NeurIPS.
- Carlsson, G., de Silva, V. (2010). Zigzag persistence. *Found. Comput. Math.* 10.
- Chen, J. et al. (2021). OWL2Vec\*: Embedding of OWL ontologies. *Machine Learning* 110.
- Chen, J. et al. (2023). Contextual semantic embeddings for ontology subsumption prediction. *World Wide Web* 26.
- Darari, F., Nutt, W., Pirrò, G., Razniewski, S. (2013). Completeness statements about RDF data sources and their use for query answering. ISWC.
- Galárraga, L. et al. (2013). AMIE: Association rule mining under incomplete evidence in ontological knowledge bases. WWW.
- Galárraga, L., Razniewski, S., Amarilli, A., Suchanek, F. (2017). Predicting completeness in knowledge bases. WSDM.
- Gebhart, T., Hansen, J., Schrater, P. (2023). Knowledge sheaves: A sheaf-theoretic framework for knowledge graph embedding. AISTATS.
- Guarino, N., Welty, C. (2002). Evaluating ontological decisions with OntoClean. *CACM* 45(2).
- Hansen, J., Ghrist, R. (2019). Toward a spectral theory of cellular sheaves. *J. Appl. Comput. Topology* 3.
- Horridge, M., Parsia, B., Sattler, U. (2008). Laconic and precise justifications in OWL. ISWC.
- Hunter, A., Konieczny, S. (2010). On the measure of conflicts: Shapley inconsistency values. *Artificial Intelligence* 174.
- Jackermeier, M., Chen, J., Horrocks, I. (2024). Dual box embeddings for the description logic EL++. WWW.
- Jia, S. et al. (2019). Triple trustworthiness measurement for knowledge graph. WWW.
- Jiang, X., Lim, L.-H., Yao, Y., Ye, Y. (2011). Statistical ranking and combinatorial Hodge theory. *Math. Programming* 127.
- Kalyanpur, A., Parsia, B., Horridge, M., Sirin, E. (2007). Finding all justifications of OWL DL entailments. ISWC.
- Kontokostas, D. et al. (2014). Test-driven evaluation of linked data quality. WWW.
- Kulmanov, M. et al. (2019). EL embeddings: Geometric construction of models for the description logic EL++. IJCAI.
- Ortona, S., Meduri, V.V., Papotti, P. (2018). Robust discovery of positive and negative rules in knowledge bases. ICDE.
- Patania, A., Petri, G., Vaccarino, F. (2017). The shape of collaborations. *EPJ Data Science* 6.
- Paulheim, H., Bizer, C. (2013). Type inference on noisy RDF data. ISWC.
- Paulheim, H., Bizer, C. (2014). Improving the quality of linked data using statistical distributions. *IJSWIS* 10(2).
- Rabbani, K., Lissandrini, M., Hose, K. (2023). Extraction of validating shapes from very large knowledge graphs. *PVLDB* 16(5).
- Razniewski, S., Arnaout, H., Ghosh, S., Suchanek, F. (2024). Completeness, recall, and negation in open-world knowledge bases: A survey. *ACM Computing Surveys*.
- Ren, Y. et al. (2014). Towards competency question-driven ontology authoring. ESWC.
- Schaub, M.T. et al. (2020). Random walks on simplicial complexes and the normalized Hodge 1-Laplacian. *SIAM Review* 62(2).
- Schlobach, S., Cornet, R. (2003). Non-standard reasoning services for the debugging of description logic terminologies. IJCAI.
- Singh, G., Mémoli, F., Carlsson, G. (2007). Topological methods for the analysis of high dimensional data sets and 3D object recognition. SPBG.
- Völker, J., Vrandečić, D., Sure, Y., Hotho, A. (2007). Learning disjointness. ESWC.
- Xie, R., Liu, Z., Lin, F., Lin, L. (2018). Does William Shakespeare REALLY write Hamlet? Knowledge representation learning with confidence. AAAI.
- Zaveri, A. et al. (2016). Quality assessment for linked data: A survey. *Semantic Web* 7(1).
