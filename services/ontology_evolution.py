"""AI-assisted, safe evolution of the research ontology.

The service is deliberately fail-safe: a Gemini outage or malformed response
never changes the ontology.  The caller can then validate the input with the
previous ontology and keep unsupported records out of Neo4j.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import copy
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
ONTOLOGY_FILE = ROOT_DIR / "config" / "research_ontology.json"


def _token(value: Any) -> str:
    """Convert a model-provided concept name to a deterministic ontology key."""
    if not isinstance(value, str):
        return ""
    value = re.sub(r"[^A-Za-z0-9]+", "_", value.strip().upper())
    return re.sub(r"_+", "_", value).strip("_")


def _confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _unknown_concepts(data: dict[str, Any], ontology: dict[str, Any]) -> tuple[list[str], list[str]]:
    known_entities = {str(x).upper() for x in ontology.get("entity_types", [])}
    known_relations = {str(x).upper() for x in ontology.get("relationship_types", [])}
    aliases = {str(x).upper() for x in ontology.get("relationship_aliases", {})}
    entity_types: set[str] = set()
    relation_types: set[str] = set()
    for chunk in data.get("processed_chunks", []):
        for entity in chunk.get("entities", []):
            if isinstance(entity, dict) and isinstance(entity.get("type"), str):
                value = _token(entity["type"])
                if value and value not in known_entities:
                    entity_types.add(value)
        for relation in chunk.get("relationships", []):
            if isinstance(relation, dict) and isinstance(relation.get("relation"), str):
                value = _token(relation["relation"])
                if value and value not in known_relations and value not in aliases:
                    relation_types.add(value)
    return sorted(entity_types), sorted(relation_types)


def _json_object(text: str) -> dict[str, Any]:
    """Parse JSON even if a model accidentally surrounds it with markdown."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini response must be a JSON object")
    return parsed


class OntologyEvolutionService:
    """Compare unknown concepts with the ontology and safely apply decisions."""

    def __init__(
        self,
        ontology_file: Path = ONTOLOGY_FILE,
        max_retries: int = 3,
        min_confidence: float = 0.75,
    ) -> None:
        self.ontology_file = Path(ontology_file)
        self.max_retries = max(1, max_retries)
        self.min_confidence = min_confidence
        self.provider = os.getenv("ONTOLOGY_EVOLUTION_PROVIDER", "hybrid").lower()

    def evolve(self, data: dict[str, Any], ontology: dict[str, Any]) -> dict[str, Any]:
        unknown_entities, unknown_relations = _unknown_concepts(data, ontology)
        report: dict[str, Any] = {
            "unknown_entity_types": unknown_entities,
            "unknown_relationship_types": unknown_relations,
            "normalized_entities": [],
            "normalized_relationships": [],
            "new_entity_types": [],
            "new_relationship_types": [],
            "rejected_concepts": [],
            "status": "unchanged",
        }
        if not unknown_entities and not unknown_relations:
            return report

        try:
            local_decision, pending_entities, pending_relations = self._local_decisions(
                ontology, unknown_entities, unknown_relations
            )
            decision = local_decision

            if self.provider in {"gemini", "hybrid"} and (pending_entities or pending_relations):
                ai_decision = self._ask_gemini(
                    ontology, pending_entities, pending_relations
                )
                decision = {
                    "entity_decisions": local_decision["entity_decisions"]
                    + ai_decision.get("entity_decisions", []),
                    "relationship_decisions": local_decision["relationship_decisions"]
                    + ai_decision.get("relationship_decisions", []),
                }
            elif pending_entities or pending_relations:
                report["rejected_concepts"].extend(pending_entities + pending_relations)

            candidate = copy.deepcopy(ontology)
            changed = self._apply_decisions(candidate, decision, report)
            if changed:
                self._save_ontology(candidate)
                ontology.clear()
                ontology.update(candidate)
                report["status"] = "updated"
            elif report["rejected_concepts"]:
                report["status"] = "unchanged_rejected"
            self._rewrite_data(data, report)
        except Exception as error:  # fail closed; validation will reject unknown data
            report["status"] = "analysis_failed"
            report["error"] = str(error)
        return report

    @staticmethod
    def _local_decisions(
        ontology: dict[str, Any],
        entity_types: list[str],
        relation_types: list[str],
    ) -> tuple[dict[str, list[dict[str, Any]]], list[str], list[str]]:
        """Resolve only high-confidence lexical matches without an API call."""
        known_entities = [_token(value) for value in ontology.get("entity_types", [])]
        known_relations = [_token(value) for value in ontology.get("relationship_types", [])]
        decisions = {"entity_decisions": [], "relationship_decisions": []}
        pending_entities = []
        pending_relations = []

        def closest(value: str, choices: list[str]) -> tuple[str, float]:
            matches = [(candidate, SequenceMatcher(None, value, candidate).ratio()) for candidate in choices]
            return max(matches, key=lambda pair: pair[1], default=("", 0.0))

        for value in entity_types:
            target, score = closest(value, known_entities)
            if score >= 0.94:
                decisions["entity_decisions"].append({
                    "input_type": value,
                    "decision": "map",
                    "canonical_type": target,
                    "definition": "",
                    "confidence": score,
                })
            else:
                pending_entities.append(value)

        for value in relation_types:
            target, score = closest(value, known_relations)
            if score >= 0.94:
                decisions["relationship_decisions"].append({
                    "input_relation": value,
                    "decision": "map",
                    "canonical_relation": target,
                    "definition": "",
                    "source_types": [],
                    "target_types": [],
                    "confidence": score,
                })
            else:
                pending_relations.append(value)

        return decisions, pending_entities, pending_relations

    @staticmethod
    def _rewrite_data(data: dict[str, Any], report: dict[str, Any]) -> None:
        entity_map = {
            item["from"]: item["to"]
            for item in report["normalized_entities"]
            if item.get("from") and item.get("to")
        }
        relation_map = {
            item["from"]: item["to"]
            for item in report["normalized_relationships"]
            if item.get("from") and item.get("to")
        }
        for chunk in data.get("processed_chunks", []):
            for entity in chunk.get("entities", []):
                if isinstance(entity, dict) and isinstance(entity.get("type"), str):
                    entity["type"] = entity_map.get(_token(entity["type"]), _token(entity["type"]))
            for relation in chunk.get("relationships", []):
                if isinstance(relation, dict) and isinstance(relation.get("relation"), str):
                    value = _token(relation["relation"])
                    relation["relation"] = relation_map.get(value, value)

    def _ask_gemini(
        self, ontology: dict[str, Any], entity_types: list[str], relation_types: list[str]
    ) -> dict[str, Any]:
        from google import genai
        from config.config import settings

        prompt = f"""You are an ontology engineer. Compare unknown research concepts with this ontology.
Return ONLY valid JSON matching the requested schema. Never invent an input concept that is not in the
unknown lists, and return exactly one decision for every unknown input.

Decision policy:
1. Use 'map' only when the meaning is equivalent to an existing canonical concept.
2. Use 'new' when the concept has a genuinely different meaning. Do not reject a concept merely because
   it is unfamiliar. For example, MODEL_COMPONENT, RESEARCHER, HYPERPARAMETER, and RESEARCH_TOPIC can
   be valid new entity types when the paper uses them as distinct categories.
3. Use 'reject' only when the input is malformed, too vague to define, or unsupported by the ontology
   context. Keep confidence at least 0.75 for map/new decisions.
4. For every new relationship, provide valid source_types and target_types from the final entity type
   set. Prefer a new relationship over a broad existing relationship when the direction or meaning is
   materially different.

Examples of potentially distinct relationship meanings are INSTANCE_OF, BACKBONE_OF, CONTRIBUTES_TO,
INTEGRATES, AFFECTS, and INTERESTED_IN. These are examples only; decide from the ontology and context.
MITIGATES is not equivalent to SOLVES: mitigation reduces or lessens an issue without claiming that it
is completely solved. Preserve MITIGATES as its own relationship whenever it appears.

ONTOLOGY:
{json.dumps(ontology, ensure_ascii=False, sort_keys=True)}
UNKNOWN ENTITY TYPES: {json.dumps(entity_types)}
UNKNOWN RELATIONSHIP TYPES: {json.dumps(relation_types)}

Schema:
{{
  "entity_decisions": [{{"input_type":"X","decision":"map|new|reject","canonical_type":"EXISTING_OR_NEW",
    "definition":"...","confidence":0.0}}],
  "relationship_decisions": [{{"input_relation":"X","decision":"map|new|reject","canonical_relation":"EXISTING_OR_NEW",
    "definition":"...","source_types":["METHOD"],"target_types":["METHOD"],"confidence":0.0}}]
}}"""
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = client.models.generate_content(
                    model=settings.GEMINI_MODEL,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                if not getattr(response, "text", None):
                    raise ValueError("Gemini returned an empty response")
                return _json_object(response.text)
            except Exception as error:
                last_error = error
                if attempt + 1 < self.max_retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Gemini ontology analysis failed: {last_error}") from last_error

    def _apply_decisions(
        self, ontology: dict[str, Any], decision: dict[str, Any], report: dict[str, Any]
    ) -> bool:
        changed = False
        entities = {str(x).upper() for x in ontology.setdefault("entity_types", [])}
        relations = {str(x).upper() for x in ontology.setdefault("relationship_types", [])}
        aliases = ontology.setdefault("relationship_aliases", {})
        entity_definitions = ontology.setdefault("entity_definitions", {})
        relation_definitions = ontology.setdefault("relationship_definitions", {})
        rules = ontology.setdefault("relationship_rules", {})

        for item in decision.get("entity_decisions", []):
            if not isinstance(item, dict):
                continue
            source = _token(item.get("input_type"))
            target = _token(item.get("canonical_type"))
            action = str(item.get("decision", "reject")).lower()
            if not source or not target or _confidence(item.get("confidence")) < self.min_confidence:
                report["rejected_concepts"].append(source or str(item.get("input_type", "")))
                continue
            if action == "map" and target in entities:
                if source != target:
                    # Entity aliases are intentionally not added to the entity type list.
                    report["normalized_entities"].append({"from": source, "to": target})
            elif action == "new" and target not in entities:
                entities.add(target)
                ontology["entity_types"].append(target)
                entity_definitions[target] = str(item.get("definition", "")).strip()
                report["normalized_entities"].append({"from": source, "to": target})
                report["new_entity_types"].append(target)
                changed = True
            else:
                report["rejected_concepts"].append(source)

        for item in decision.get("relationship_decisions", []):
            if not isinstance(item, dict):
                continue
            source = _token(item.get("input_relation"))
            target = _token(item.get("canonical_relation"))
            action = str(item.get("decision", "reject")).lower()
            if source == "MITIGATES" and target == "SOLVES":
                target = "MITIGATES"
                action = "map"
            if not source or not target or _confidence(item.get("confidence")) < self.min_confidence:
                report["rejected_concepts"].append(source or str(item.get("input_relation", "")))
                continue
            if action == "map" and target in relations:
                if source != target:
                    aliases[source] = target
                    report["normalized_relationships"].append({"from": source, "to": target})
                    changed = True
            elif action == "new" and target not in relations:
                source_types = sorted({_token(x) for x in item.get("source_types", []) if _token(x) in entities})
                target_types = sorted({_token(x) for x in item.get("target_types", []) if _token(x) in entities})
                if not source_types or not target_types:
                    report["rejected_concepts"].append(source)
                    continue
                relations.add(target)
                ontology["relationship_types"].append(target)
                relation_definitions[target] = str(item.get("definition", "")).strip()
                rules[target] = {"source": source_types, "target": target_types}
                report["normalized_relationships"].append({"from": source, "to": target})
                report["new_relationship_types"].append(target)
                changed = True
            else:
                report["rejected_concepts"].append(source)
        return changed

    def _save_ontology(self, ontology: dict[str, Any]) -> None:
        """Validate, back up, and atomically replace the ontology file."""
        if not isinstance(ontology.get("entity_types"), list) or not isinstance(ontology.get("relationship_types"), list):
            raise ValueError("Ontology lists are malformed")
        if len(ontology["relationship_types"]) != len(set(ontology["relationship_types"])):
            raise ValueError("Duplicate relationship types are not allowed")
        self.ontology_file.parent.mkdir(parents=True, exist_ok=True)
        backup = self.ontology_file.with_suffix(self.ontology_file.suffix + ".bak")
        shutil.copy2(self.ontology_file, backup)
        fd, temp_name = tempfile.mkstemp(prefix="ontology_", suffix=".json", dir=self.ontology_file.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(ontology, file, indent=4, ensure_ascii=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_name, self.ontology_file)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)


def evolve_ontology(data: dict[str, Any], ontology: dict[str, Any]) -> dict[str, Any]:
    """Convenience entry point used by the validator and tests."""
    return OntologyEvolutionService().evolve(data, ontology)
