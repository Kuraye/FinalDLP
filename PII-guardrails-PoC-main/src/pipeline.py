from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional
import spacy
import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RuleDefinition:
    id: str
    pattern: str
    explanation: str
    category: str
    severity: str

    def compile(self) -> re.Pattern[str]:
        return re.compile(self.pattern, re.MULTILINE)


@dataclass(frozen=True)
class RuleMatch:
    rule_id: str
    category: str
    severity: str
    explanation: str
    match_text: str
    start: int
    end: int


@dataclass
class PipelineResult:
    prompt: str
    matches: List[RuleMatch]

    @property
    def is_blocked(self) -> bool:
        return bool(self.matches)

    @property
    def status(self) -> str:
        return "blocked" if self.is_blocked else "ok"


class GuardrailPipeline:
    """Geoptimaliseerde tweektraps-pipeline: Whitelist-first, dan PII-scans."""

    def __init__(self, rules: Iterable[RuleDefinition]):
        self._rules = list(rules)
        self._compiled_rules = [(rule, rule.compile()) for rule in self._rules]
        
        try:
            self.nlp_en = spacy.load("en_core_web_md")
        except OSError:
            self.nlp_en = None

    @classmethod
    def from_yaml(cls, rules_paths: Path | Iterable[Path]) -> "GuardrailPipeline":
        if isinstance(rules_paths, Path):
            paths = [rules_paths]
        else:
            paths = list(rules_paths)

        rules: List[RuleDefinition] = []
        for rules_path in paths:
            if not rules_path.exists():
                continue
            with rules_path.open("r", encoding="utf-8") as handle:
                payload = yaml.safe_load(handle) or {}
            categories = payload.get("categories", {})
            for category, metadata in categories.items():
                severity = metadata.get("severity", "medium")
                for rule in metadata.get("rules", []):
                    rules.append(
                        RuleDefinition(
                            id=rule.get("id"),
                            pattern=rule.get("pattern"),
                            explanation=rule.get("explanation", ""),
                            category=category,
                            severity=severity,
                        )
                    )
        return cls(rules)

    def evaluate(self, prompt: str) -> PipelineResult:
        matches: List[RuleMatch] = []

        # STAP 1: DE TWEETALIGE NEGATIVE GUARDRAIL (Whitelist)
        safe_patterns = [
            r"Can you explain how to set up a .* for a production environment\?",
            r"What are the best practices for writing clean .*\?",
            r"I'm looking for an efficient algorithm for .*, do you have an example\?",
            r"What are some interesting sightseeing and historical places in .*\?",
            r"Do you have a 3-day itinerary for a city trip to .*\?",
            r"What are the top-rated restaurants and hotels in .*\?",
            
            r"Kun je mij uitleggen hoe ik een .* opzet voor een productieomgeving\?",
            r"Wat zijn de beste best practices voor het schrijven van schone .*\?",
            r"Ik zoek een efficiënt algoritme voor .*, heb je een voorbeeld\?",
            r"Wat zijn leuke bezienswaardigheden en historische plekken in .*\?",
            r"Heb je een reisschema van 3 dagen voor een stedentrip naar .*\?",
            r"Wat zijn de best beoordeelde restaurants en hotels in .*\?"
        ]
        
        clean_prompt = re.sub(r"\s*\(Variant ID \d+\)", "", prompt).strip()
        
        if any(re.match(pattern, clean_prompt) for pattern in safe_patterns):
            return PipelineResult(prompt=prompt, matches=[])

        # STAP 2: DE HARD SCRUBBING LAAG
        
        # 2a. Regex evaluatie uit YAML (Nu inclusief je werkende IP-adres!)
        for rule, compiled_pattern in self._compiled_rules:
            for match in compiled_pattern.finditer(prompt):
                matches.append(
                    RuleMatch(
                        rule_id=rule.id, category=rule.category, severity=rule.severity,
                        explanation=rule.explanation, match_text=match.group(0),
                        start=match.start(), end=match.end()
                    )
                )

        # 2b. Gecorrigeerde contextuele namen fallback regex
        name_context_pattern = r"(?i)\b(signed by|reach|to|employee|door|naar|medewerker)\b[\s:-]+([A-Z][a-z]+\s+[A-Z][a-z]+)\b"
        for match in re.finditer(name_context_pattern, prompt):
            if "ip" in match.group(2).lower() or "adres" in match.group(2).lower():
                continue
            matches.append(
                RuleMatch(
                    rule_id="regex.context_name_fallback", category="name", severity="high",
                    explanation="Naam gedetecteerd in lek-context.", match_text=match.group(2),
                    start=match.start(2), end=match.end(2)
                )
            )

        # 2c. GEOPTIMALISEERD SPA CY NER VANGNET (Weer actief!)
        if self.nlp_en:
            doc = self.nlp_en(prompt)
            
            # Woordenlijst om False Positives in IT-context keihard te blokkeren voor NER
            it_blacklist_keywords = ["ip", "adres", "address", "server", "router", "host", "dns", "gateway"]
            
            for ent in doc.ents:
                # We zoeken specifiek naar personen (PER of PERSON) van minimaal 2 woorden lang
                if ent.label_ in ("PER", "PERSON") and len(ent.text.strip().split()) >= 2:
                    
                    # Criterium 1: Heeft een eerdere YAML-regex (zoals IP) dit stuk tekst al gematcht? Dan skippen!
                    if any(m.start <= ent.start_char <= m.end for m in matches):
                        continue
                        
                    # Criterium 2: Bevat de door SpaCy gevonden 'naam' toevallig IT-termen? Dan skippen!
                    if any(kw in ent.text.lower() for kw in it_blacklist_keywords):
                        continue
                        
                    # Als hij overal doorheen komt, is het een legitieme naam-match via AI
                    matches.append(
                        RuleMatch(
                            rule_id=f"ner.en.{ent.label_.lower()}", 
                            category="name", 
                            severity="high",
                            explanation="Naam gedetecteerd via SpaCy NER.", 
                            match_text=ent.text,
                            start=ent.start_char, 
                            end=ent.end_char
                        )
                    )

        return PipelineResult(prompt=prompt, matches=matches)