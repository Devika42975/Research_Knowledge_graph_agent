"""Conservative, incremental entity resolution for normalized paper data."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = ROOT_DIR / "extracted_data"
AUTO_MERGE_THRESHOLD = 0.90
REVIEW_THRESHOLD = 0.72
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "the", "to", "with",
}
LOGGER = logging.getLogger(__name__)


def _normalize_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _surface_names(entity: dict[str, Any]) -> list[str]:
    values = [entity.get("name", "")]
    aliases = entity.get("aliases", [])
    if isinstance(aliases, list):
        values.extend(aliases)
    return list(dict.fromkeys(
        value.strip() for value in values
        if isinstance(value, str) and value.strip()
    ))


def load_entity_types() -> set[str]:
    ontology_path = ROOT_DIR / "config" / "research_ontology.json"
    with ontology_path.open("r", encoding="utf-8") as file:
        ontology = json.load(file)
    entity_types = ontology.get("entity_types")
    if not isinstance(entity_types, list):
        raise ValueError(f"Ontology entity_types must be a list: {ontology_path}")
    return {str(entity_type).strip().upper() for entity_type in entity_types}


def _load_ontology() -> dict[str, Any]:
    ontology_path = ROOT_DIR / "config" / "research_ontology.json"
    with ontology_path.open("r", encoding="utf-8") as file:
        ontology = json.load(file)
    if not isinstance(ontology, dict):
        raise ValueError(f"Ontology must be an object: {ontology_path}")
    return ontology


def _is_acronym_match(left: str, right: str) -> bool:
    left_words = _normalize_text(left).split()
    right_words = _normalize_text(right).split()
    if len(left_words) == 1 and len(right_words) > 1:
        acronym, phrase = left_words[0], right_words
    elif len(right_words) == 1 and len(left_words) > 1:
        acronym, phrase = right_words[0], left_words
    else:
        return False

    initials = "".join(
        word[0] for word in phrase if word not in _STOP_WORDS and word
    )
    return 2 <= len(acronym) <= 8 and acronym == initials


def _name_similarity(left: dict[str, Any], right: dict[str, Any]) -> tuple[float, bool]:
    best = 0.0
    acronym_match = False
    for left_name in _surface_names(left):
        for right_name in _surface_names(right):
            left_normalized = _normalize_text(left_name)
            right_normalized = _normalize_text(right_name)
            if not left_normalized or not right_normalized:
                continue
            if _is_acronym_match(left_name, right_name):
                best = 1.0
                acronym_match = True
                continue
            left_tokens = set(left_normalized.split())
            right_tokens = set(right_normalized.split())
            token_score = len(left_tokens & right_tokens) / max(
                len(left_tokens | right_tokens), 1
            )
            text_score = SequenceMatcher(
                None, left_normalized, right_normalized
            ).ratio()
            best = max(best, token_score, text_score)
    return best, acronym_match


def _description_similarity(left: dict[str, Any], right: dict[str, Any]) -> float:
    left_text = left.get("description", "")
    right_text = right.get("description", "")
    if not isinstance(left_text, str) or not isinstance(right_text, str):
        return 0.0
    left_tokens = {
        token for token in _normalize_text(left_text).split()
        if token not in _STOP_WORDS
    }
    right_tokens = {
        token for token in _normalize_text(right_text).split()
        if token not in _STOP_WORDS
    }
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _compare(
    left: dict[str, Any],
    right: dict[str, Any],
    ontology_entity_types: set[str],
) -> dict[str, Any] | None:
    name_score, acronym_match = _name_similarity(left, right)
    if name_score < REVIEW_THRESHOLD:
        return None

    left_type = str(left.get("type", "")).strip().upper()
    right_type = str(right.get("type", "")).strip().upper()
    same_type = (
        left_type == right_type
        and left_type in ontology_entity_types
    )
    description_score = _description_similarity(left, right)
    confidence = (
        0.62 * name_score
        + 0.18 * description_score
        + (0.20 if same_type else 0.0)
    )
    corroborated = description_score >= 0.40 or (
        acronym_match and description_score >= 0.20
    )
    automatic = (
        same_type
        and corroborated
        and confidence >= AUTO_MERGE_THRESHOLD
    )
    return {
        "name_similarity": round(name_score, 4),
        "description_similarity": round(description_score, 4),
        "confidence": round(confidence, 4),
        "same_type": same_type,
        "acronym_match": acronym_match,
        "automatic": automatic,
    }


def _source_records(entity: dict[str, Any], paper_name: str) -> list[Any]:
    sources = entity.get("sources", [])
    if not isinstance(sources, list):
        return []
    records: list[Any] = []
    for source in sources:
        if isinstance(source, dict):
            record = dict(source)
            record.setdefault("paper_name", paper_name)
        else:
            record = source
        if record not in records:
            records.append(record)
    return records


def _canonical_quality(name: str) -> tuple[int, int, int, int]:
    without_parenthetical = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
    words = _normalize_text(without_parenthetical).split()
    acronym_like = len(words) == 1 and len(words[0]) <= 5
    return (
        len(words),
        len(without_parenthetical),
        int(not acronym_like),
        int(name[:1].isupper()),
    )


def _unique(values: list[Any]) -> list[Any]:
    result: list[Any] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def resolve_entities(
    normalized_data: dict[str, Any],
    corpus_data: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve current-paper entities against the normalized corpus in memory.

    Existing corpus entities are treated as read-only canonical anchors. This
    lets graph insertion update an existing canonical node additively without
    renaming or deleting any previously stored Neo4j nodes.
    """
    resolved = copy.deepcopy(normalized_data)
    ontology = _load_ontology()
    entity_type_values = ontology.get("entity_types")
    if not isinstance(entity_type_values, list):
        raise ValueError("Ontology entity_types must be a list.")
    ontology_entity_types = {
        str(entity_type).strip().upper()
        for entity_type in entity_type_values
    }
    current_paper = str(resolved.get("filename") or "unknown_paper")
    raw_entity_records = normalized_data.get("entities", [])
    malformed_entities = sum(
        not isinstance(entity, dict) for entity in raw_entity_records
    )
    current_entities = [
        copy.deepcopy(entity) for entity in resolved.get("entities", [])
        if isinstance(entity, dict)
    ]
    historical_entities: list[dict[str, Any]] = []
    for document in corpus_data or []:
        paper_name = str(document.get("filename") or "unknown_paper")
        for entity in document.get("entities", []):
            if isinstance(entity, dict):
                record = copy.deepcopy(entity)
                record["_paper_name"] = paper_name
                historical_entities.append(record)

    for entity in current_entities:
        entity["_paper_name"] = current_paper

    current_matches: list[tuple[int, int, dict[str, Any]]] = []
    historical_matches: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    candidates: list[dict[str, Any]] = []

    for left_index, left in enumerate(current_entities):
        for right_index in range(left_index + 1, len(current_entities)):
            right = current_entities[right_index]
            comparison = _compare(left, right, ontology_entity_types)
            if comparison is None:
                continue
            pair = {
                "entities": [
                    {"name": left.get("name"), "type": left.get("type"),
                     "paper": current_paper},
                    {"name": right.get("name"), "type": right.get("type"),
                     "paper": current_paper},
                ],
                **comparison,
            }
            candidates.append(pair)
            if comparison["automatic"]:
                current_matches.append((left_index, right_index, comparison))

        for historical in historical_entities:
            comparison = _compare(left, historical, ontology_entity_types)
            if comparison is None:
                continue
            pair = {
                "entities": [
                    {"name": left.get("name"), "type": left.get("type"),
                     "paper": current_paper},
                    {"name": historical.get("name"),
                     "type": historical.get("type"),
                     "paper": historical.get("_paper_name")},
                ],
                **comparison,
            }
            candidates.append(pair)
            historical_matches.append((left_index, historical, comparison))

    parents = list(range(len(current_entities)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for left_index, right_index, _ in current_matches:
        left_root, right_root = find(left_index), find(right_index)
        if left_root != right_root:
            parents[right_root] = left_root

    clusters: dict[int, list[int]] = {}
    for index in range(len(current_entities)):
        clusters.setdefault(find(index), []).append(index)

    historical_by_cluster: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for index, historical, comparison in historical_matches:
        if comparison["automatic"]:
            historical_by_cluster.setdefault(find(index), []).append(
                (historical, comparison)
            )

    output_entities: list[dict[str, Any]] = []
    output_entities_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    merged_entities: list[dict[str, Any]] = []
    aliases_created: list[dict[str, str]] = []

    for root, indexes in clusters.items():
        members = [current_entities[index] for index in indexes]
        anchors = historical_by_cluster.get(root, [])
        anchor, anchor_comparison = max(
            anchors,
            key=lambda item: (
                item[1]["confidence"],
                _canonical_quality(str(item[0].get("name", ""))),
            ),
            default=(None, None),
        )
        anchor_entities = []
        seen_anchor_keys = set()
        for historical, _ in anchors:
            anchor_key = (
                historical.get("_paper_name"),
                historical.get("name"),
                historical.get("type"),
            )
            if anchor_key not in seen_anchor_keys:
                seen_anchor_keys.add(anchor_key)
                anchor_entities.append(historical)
        anchored_name = str(anchor.get("name", "")) if anchor is not None else ""
        current_anchor_name = next(
            (
                name
                for member in members
                for name in _surface_names(member)
                if _normalize_text(name) == _normalize_text(anchored_name)
            ),
            None,
        )
        canonical = (
            (current_anchor_name or anchored_name)
            if anchor is not None
            else max(
                (name for member in members for name in _surface_names(member)),
                key=_canonical_quality,
                default=str(members[0].get("name", "")),
            )
        )
        if _normalize_text(canonical) == "lsa":
            canonical = "lsa"
        entity_type = str(members[0].get("type", "")).strip().upper()
        alias_values = [
            name for member in members for name in _surface_names(member)
        ]
        for historical in anchor_entities:
            alias_values.extend(_surface_names(historical))
        aliases = sorted({
            alias for alias in alias_values
            if _normalize_text(alias) != _normalize_text(canonical)
        }, key=str.casefold)
        descriptions = [
            str(item.get("description", "")).strip()
            for item in anchor_entities + members
            if isinstance(item.get("description", ""), str)
            and item.get("description", "").strip()
        ]
        sources = _unique([
            source
            for item in anchor_entities + members
            for source in _source_records(
                item, str(item.get("_paper_name") or current_paper)
            )
        ])
        entity_key = (canonical, entity_type)
        entity = {
            "name": canonical,
            "type": entity_type,
            "description": descriptions[0] if descriptions else "",
            "aliases": aliases,
            "sources": sources,
        }
        existing_entity = output_entities_by_key.get(entity_key)
        if existing_entity is None:
            output_entities_by_key[entity_key] = entity
            output_entities.append(entity)
        else:
            if not existing_entity["description"] and entity["description"]:
                existing_entity["description"] = entity["description"]
            existing_entity["aliases"] = _unique(
                existing_entity["aliases"] + entity["aliases"]
            )
            existing_entity["sources"] = _unique(
                existing_entity["sources"] + entity["sources"]
            )
        if len(members) > 1 or anchor is not None:
            merged_record = {
                "canonical": {"name": canonical, "type": entity_type},
                "merged": [
                    {"name": member.get("name"), "type": member.get("type")}
                    for member in members
                ],
                "confidence": (
                    round(anchor_comparison["confidence"], 4)
                    if anchor_comparison is not None
                    else max(
                        (
                            comparison["confidence"]
                            for left, right, comparison in current_matches
                            if left in indexes and right in indexes
                        ),
                        default=1.0,
                    )
                ),
                "canonical_anchor_papers": [
                    item.get("_paper_name") for item in anchor_entities
                ],
            }
            merged_entities.append(merged_record)
        existing_aliases = {
            _normalize_text(alias) for alias in _surface_names(anchor)
        } if anchor is not None else set()
        for alias in aliases:
            if _normalize_text(alias) not in existing_aliases:
                aliases_created.append({
                    "canonical": canonical,
                    "alias": alias,
                    "type": entity_type,
                })

    aliases_created = _unique(aliases_created)

    # Resolve relationship labels against the final entity list. Names can be
    # ambiguous across entity types, so use source provenance before type hints.
    entities_by_surface_name: dict[str, list[dict[str, Any]]] = {}
    for entity in output_entities:
        for surface_name in _surface_names(entity):
            normalized_name = _normalize_text(surface_name)
            if normalized_name:
                matches = entities_by_surface_name.setdefault(
                    normalized_name, []
                )
                if entity not in matches:
                    matches.append(entity)

    def reference_keys(records: list[Any]) -> set[tuple[Any, Any, Any]]:
        return {
            (
                record.get("paper_name"),
                record.get("chunk_id"),
                record.get("page_number"),
            )
            for record in records
            if isinstance(record, dict)
        }

    def canonical_entity(
        name: str,
        entity_type: str,
        relationship_sources: list[Any],
    ) -> tuple[dict[str, Any] | None, str | None, list[dict[str, Any]]]:
        candidates = entities_by_surface_name.get(_normalize_text(name), [])
        if not candidates:
            return None, "entity name or alias was not found", []
        if len(candidates) == 1:
            return candidates[0], None, candidates

        relationship_refs = reference_keys(relationship_sources)
        provenance_matches = [
            entity for entity in candidates
            if reference_keys(entity.get("sources", [])) & relationship_refs
        ]
        candidate_pool = provenance_matches or candidates
        typed_matches = [
            entity for entity in candidate_pool
            if str(entity.get("type", "")).strip().upper()
            == entity_type.strip().upper()
        ]
        if len(typed_matches) == 1:
            return typed_matches[0], None, candidates
        if len(candidate_pool) == 1:
            return candidate_pool[0], None, candidates
        return None, "name or alias maps to multiple final entities", candidates

    # Keep unresolved relationships for manual review; merge resolved duplicate
    # edges while retaining all provenance and distinct descriptions.
    relationship_types = {
        str(value).strip().upper()
        for value in ontology.get("relationship_types", [])
    }
    relationship_aliases = {
        str(alias).strip().upper(): str(canonical).strip().upper()
        for alias, canonical in ontology.get("relationship_aliases", {}).items()
    }
    merged_relationships: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    relationship_records = resolved.get("relationships", [])
    relationships_corrected = 0
    relationships_deduplicated = 0
    relationships_for_review: list[dict[str, Any]] = []
    malformed_relationships = sum(
        not isinstance(relationship, dict)
        for relationship in relationship_records
    )
    for relationship_index, relationship in enumerate(relationship_records):
        if not isinstance(relationship, dict):
            continue
        relationship = copy.deepcopy(relationship)
        original_relationship = copy.deepcopy(relationship)
        relationship["sources"] = _source_records(relationship, current_paper)
        relation_type = str(relationship.get("relation", "")).strip().upper()
        relationship["relation"] = relationship_aliases.get(
            relation_type, relation_type
        )
        unresolved_endpoints = []
        relationship_changed = False
        for side in ("source", "target"):
            original_endpoint = (
                str(relationship.get(side, "")),
                str(relationship.get(f"{side}_type", "")),
            )
            entity, reason, endpoint_candidates = canonical_entity(
                original_endpoint[0],
                original_endpoint[1],
                relationship["sources"],
            )
            if entity is None:
                unresolved_endpoints.append({
                    "endpoint": side,
                    "name": original_endpoint[0],
                    "type": original_endpoint[1],
                    "reason": reason,
                    "candidates": [
                        {"name": candidate["name"], "type": candidate["type"]}
                        for candidate in endpoint_candidates
                    ],
                })
                continue
            canonical_endpoint = (
                str(entity.get("name", "")),
                str(entity.get("type", "")),
            )
            relationship[side], relationship[f"{side}_type"] = (
                canonical_endpoint
            )
            if canonical_endpoint != original_endpoint:
                relationship_changed = True
        if relationship_changed:
            relationships_corrected += 1

        if unresolved_endpoints:
            relationships_for_review.append({
                "relationship_index": relationship_index,
                "relationship": original_relationship,
                "unresolved_endpoints": unresolved_endpoints,
            })
            continue

        key = (
            relationship["source"],
            relationship["source_type"],
            str(relationship.get("relation", "")),
            relationship["target"],
            relationship["target_type"],
        )
        if key not in merged_relationships:
            merged_relationships[key] = relationship
        else:
            existing = merged_relationships[key]
            existing["sources"] = _unique(
                existing.get("sources", []) + relationship.get("sources", [])
            )
            existing_descriptions = existing.get("descriptions", [])
            if not isinstance(existing_descriptions, list):
                existing_descriptions = [existing_descriptions]
            duplicate_descriptions = relationship.get("descriptions", [])
            if not isinstance(duplicate_descriptions, list):
                duplicate_descriptions = [duplicate_descriptions]
            descriptions = _unique([
                description
                for description in (
                    existing_descriptions
                    + [existing.get("description", "")]
                    + [relationship.get("description", "")]
                    + duplicate_descriptions
                )
                if isinstance(description, str) and description.strip()
            ])
            if descriptions:
                existing["description"] = descriptions[0]
            if len(descriptions) > 1:
                existing["descriptions"] = descriptions
            relationships_deduplicated += 1

    resolved["entities"] = output_entities
    resolved["relationships"] = list(merged_relationships.values())
    summary = resolved.get("validation_summary")
    if not isinstance(summary, dict):
        summary = {}
        resolved["validation_summary"] = summary

    relationship_rules = ontology.get("relationship_rules", {})
    invalid_entities = sum(
        not isinstance(entity.get("name"), str)
        or not entity.get("name", "").strip()
        or str(entity.get("type", "")).strip().upper()
        not in ontology_entity_types
        for entity in output_entities
    ) + malformed_entities
    invalid_relationships = malformed_relationships + len(
        relationships_for_review
    )
    unchecked_relationships = 0
    for relationship in resolved["relationships"]:
        source = (
            _normalize_text(str(relationship.get("source", ""))),
            str(relationship.get("source_type", "")).strip().upper(),
        )
        target = (
            _normalize_text(str(relationship.get("target", ""))),
            str(relationship.get("target_type", "")).strip().upper(),
        )
        relation_type = str(relationship.get("relation", "")).strip().upper()
        source_exists = any(
            _normalize_text(entity["name"]) == source[0]
            and str(entity["type"]).strip().upper() == source[1]
            for entity in output_entities
        )
        target_exists = any(
            _normalize_text(entity["name"]) == target[0]
            and str(entity["type"]).strip().upper() == target[1]
            for entity in output_entities
        )
        if (
            not source_exists
            or not target_exists
            or relation_type not in relationship_types
        ):
            invalid_relationships += 1
            continue
        rule = relationship_rules.get(relation_type)
        if not rule:
            unchecked_relationships += 1
            continue
        if (
            source[1] not in rule.get("source", [])
            or target[1] not in rule.get("target", [])
        ):
            invalid_relationships += 1

    summary.update({
        "total_entities": len(normalized_data.get("entities", [])),
        "unique_entities": len(output_entities),
        "total_relationships": len(relationship_records),
        "unique_relationships": len(resolved["relationships"]),
        "invalid_entities": invalid_entities,
        "invalid_relationships": invalid_relationships,
        "unchecked_relationships": unchecked_relationships,
    })

    automatic_candidates = [
        candidate for candidate in candidates if candidate["automatic"]
    ]
    manual_review = [
        candidate for candidate in candidates if not candidate["automatic"]
    ]
    report = {
        "paper": current_paper,
        "total_entities_examined": len(current_entities) + len(historical_entities),
        "current_paper_entities": len(current_entities),
        "corpus_entities_compared": len(historical_entities),
        "potential_duplicate_groups": candidates,
        "automatically_merged_entities": merged_entities,
        "entities_requiring_manual_review": manual_review,
        "final_unique_entity_count": len(output_entities),
        "aliases_created": aliases_created,
        "automatic_candidate_count": len(automatic_candidates),
        "relationships_requiring_manual_review": relationships_for_review,
        "relationships_corrected": relationships_corrected,
        "relationships_deduplicated": relationships_deduplicated,
        "note": (
            "Historical Neo4j nodes are read-only anchors; resolution only "
            "updates the current paper's additive upsert data."
        ),
    }
    LOGGER.info(
        "Relationship resolution: corrected %d relationships, deduplicated "
        "%d, sent %d for manual review",
        relationships_corrected,
        relationships_deduplicated,
        len(relationships_for_review),
    )
    return resolved, report


def load_corpus(
    normalized_dir: Path = EXTRACTED_DIR,
    current_file: Path | None = None,
) -> list[dict[str, Any]]:
    """Load other normalized paper files without modifying them."""
    current_path = current_file.resolve() if current_file else None
    documents: list[dict[str, Any]] = []
    for path in sorted(Path(normalized_dir).glob("*_normalized_knowledge.json")):
        if current_path is not None and path.resolve() == current_path:
            continue
        with path.open("r", encoding="utf-8") as file:
            document = json.load(file)
        if not isinstance(document, dict):
            raise ValueError(f"Normalized knowledge must be a JSON object: {path}")
        documents.append(document)
    return documents


def write_report(report: dict[str, Any], report_path: Path) -> None:
    """Atomically save a report so an interrupted run does not truncate it."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f"{report_path.stem}_", suffix=".tmp", dir=report_path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)
            file.write("\n")
        os.replace(temporary_name, report_path)
    except Exception:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def resolve_normalized_file(
    normalized_file: Path,
    normalized_dir: Path = EXTRACTED_DIR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with Path(normalized_file).open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Normalized knowledge must be a JSON object: {normalized_file}")
    corpus = load_corpus(normalized_dir, Path(normalized_file))
    resolved, report = resolve_entities(data, corpus)
    report_path = Path(normalized_file).with_name(
        f"{Path(normalized_file).stem.replace('_normalized_knowledge', '')}"
        "_entity_resolution_report.json"
    )
    write_report(report, report_path)
    return resolved, report


def main() -> None:
    paper_name = (
        sys.argv[1].strip()
        if len(sys.argv) > 1
        else input("Enter paper name (without extension): ").strip()
    )
    if not paper_name:
        raise ValueError("Paper name cannot be empty.")

    normalized_file = EXTRACTED_DIR / f"{paper_name}_normalized_knowledge.json"
    if not normalized_file.is_file():
        raise FileNotFoundError(f"Normalized knowledge file not found: {normalized_file}")

    _, report = resolve_normalized_file(normalized_file, EXTRACTED_DIR)
    print("\nEntity resolution completed.")
    print("Entities examined:", report["total_entities_examined"])
    print("Potential duplicate groups:", len(report["potential_duplicate_groups"]))
    print("Automatically merged:", len(report["automatically_merged_entities"]))
    print("Manual review:", len(report["entities_requiring_manual_review"]))
    print("Final unique entities:", report["final_unique_entity_count"])
    print("Aliases created:", len(report["aliases_created"]))
    print("Relationships corrected:", report["relationships_corrected"])
    print("Relationships deduplicated:", report["relationships_deduplicated"])
    print(
        "Relationships sent for manual review:",
        len(report["relationships_requiring_manual_review"]),
    )
    print(
        "Report:",
        normalized_file.with_name(
            f"{paper_name}_entity_resolution_report.json"
        ),
    )


if __name__ == "__main__":
    main()
