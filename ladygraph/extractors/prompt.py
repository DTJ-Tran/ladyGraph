"""The wording of the extraction prompts, as data: the `prompt:` section of ladygraph.yaml.

The prompts used to be written for one deployment ("You index Vietnamese bank policy text", a Vietnamese example). What
changes between deployments is a handful of phrases, so they are config and the prompt itself is fixed code:

    prompt:
      domain: Vietnamese bank policy text        # "You index <domain>."
      concept_hint: something a staff member could search for: a limit, a rule, a unit that approves
      word_language: Vietnamese with diacritics  # how a concept's word is written
      description_language: English              # optional; leave out to let the model choose
      skip:                                      # one bullet each: "Skip <item>."
        - 'article numbers ("Điều 5")'
      example:                                   # optional few-shot; types are ontology types, or @first / @last
        passage: "Điều 9. Mức chi hội thảo tối đa 2 triệu đồng/người, do Phòng Hành chính duyệt."
        candidates:
          - {word: mức chi hội thảo, type: "@first", description: ..., quote: Mức chi hội thảo tối đa 2 triệu đồng/người}
      extra: |                                   # optional free text, added after the rules
      pick: {domain: Vietnamese bank policies, label_language: Vietnamese, label_example: Chi phí tiếp khách}
      contact_note: ...                          # the fixed note added to a concept that holds a contact sentence

With no `prompt:` section the default below is used. It names no domain and no language. docs/prompt.example.yaml is the
finance deployment's version, which reproduces the earlier wording.

Rendering never runs user text through `str.format`, so braces in a domain's wording cannot break the prompt. A typo in a
key is an error (`extra="forbid"`), not a silently ignored setting. The extractor stamps what it makes with
`p<PROMPT_VERSION>` plus a short hash of the config when it differs from the default (`stamp_suffix`), so concepts say
which wording produced them.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger("ladygraph.prompt")

FIRST, LAST = "@first", "@last"      # in an example, the first / last concept type of the ontology

CONTACT_NOTE = "Also gives context on who to contact, with an e-mail address or phone number."
"""Added to the description of a concept that holds a contact sentence as evidence. Measured against a shorter and a
list-style wording and against showing the evidence text itself (docs/PROGRESS.md): this one recovered the most
without making the concept steal answers from other questions."""

RELATION_RULES = ("Relations: add one only when the text states it. source and target are the words of two concepts in "
                  "your own list. quote is the span that states the relation, copied exactly.")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExampleConcept(_Strict):
    word: str
    type: str
    description: str
    quote: str


class ExampleRelation(_Strict):
    source: str
    type: str
    target: str
    quote: str


class PromptExample(_Strict):
    passage: str
    candidates: list[ExampleConcept] = Field(min_length=1)
    relations: list[ExampleRelation] = []


class PickPrompt(_Strict):
    """The prompt that places a concept in the topic tree."""
    domain: str | None = None                      # default: the extraction `domain`
    label_language: str = "the language of the documents"
    label_example: str | None = None


def _default_example() -> PromptExample:
    return PromptExample(
        passage="Section 9. A seminar may cost at most 2 million per person and is approved by the Administration Office.",
        candidates=[
            ExampleConcept(word="seminar cost limit", type=FIRST, quote="A seminar may cost at most 2 million per person",
                           description="Maximum spend per person at a seminar is 2 million."),
            ExampleConcept(word="Administration Office", type=LAST, quote="approved by the Administration Office",
                           description="The office that approves seminar spending.")])


class PromptConfig(_Strict):
    domain: str = "documents"
    concept_hint: str = "something a reader could search for, of one of the concept types below"
    word_language: str = "the document's own language and spelling, keeping diacritics"
    description_language: str | None = None
    skip: list[str] = ["article or section numbers and headings",
                       "anything the passage only mentions without saying something about it"]
    extra: str = ""
    example: PromptExample | None = Field(default_factory=_default_example)
    pick: PickPrompt = Field(default_factory=PickPrompt)
    contact_note: str = CONTACT_NOTE

    # --- stamp ---

    def stamp_suffix(self) -> str:
        """"" for the default wording, else "-" and 8 hex digits of the config: the same config always gives the same suffix."""
        if self == PromptConfig():
            return ""
        return "-" + hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()[:8]

    # --- rendering ---

    def render_system(self, *, brief: str, types: list[str], relations: list[str]) -> str:
        """The system prompt of the extraction call. `brief` is the ontology's own text (its types and relations)."""
        description = "one sentence saying what the concept means in this passage"
        if self.description_language:
            description += f", written in {self.description_language}"
        lines = [
            f"You index {self.domain}. Read the document and list the concepts and relations it states.",
            "",
            'The document is split into passages. Extract only from passages marked "(extract)". Passages marked '
            '"(context only)" are there so you can understand the others.',
            "",
            "Always answer with every key of the JSON object, even when its list is empty. A passage with nothing to "
            "extract gives empty lists.",
            "",
            f"A concept is {self.concept_hint}.",
            f"- word: a short noun phrase from the text, in {self.word_language}. Not an article number, heading or sentence.",
            "- type: one of the concept types below.",
            f"- description: {description}.",
            "- quote: the shortest span that states the concept, copied exactly from the passage. Do not translate or fix it.",
            *[f"- Skip {item}." for item in self.skip],
        ]
        if relations:
            lines.append(RELATION_RULES)
        if brief:
            lines.append(brief)
        if self.extra.strip():
            lines += ["", self.extra.strip()]
        example = self._example(types, relations)
        if example:
            lines += ["", example]
        return "\n".join(lines) + "\n"

    def _example(self, types: list[str], relations: list[str]) -> str:
        """The few-shot example, or "" when there is none or it names a type the ontology does not have: showing the
        model a type it may not use would teach it the wrong thing."""
        ex = self.example
        if ex is None or not types:
            return ""
        resolve = {FIRST: types[0], LAST: types[-1]}
        candidates = []
        for c in ex.candidates:
            type_ = resolve.get(c.type, c.type)
            if type_ not in types:
                log.warning("prompt example skipped: type %r is not in the ontology (%s)", c.type, ", ".join(types))
                return ""
            candidates.append({"word": c.word, "type": type_, "description": c.description, "quote": c.quote})
        shown = [r.model_dump() for r in ex.relations if r.type in relations]
        rel = f', "relations": {json.dumps(shown, ensure_ascii=False)}' if relations else ""
        body = ",\n".join(" " + json.dumps(c, ensure_ascii=False) for c in candidates)
        return f'Example\nPassage: {ex.passage}\nAnswer: {{"candidates": [\n{body}]{rel}}}'

    def render_relations_system(self, *, brief: str, relations: list[str]) -> str:
        """The system prompt of a relations-only call: the concepts are already found, the model says which are related and quotes where the text says so."""
        lines = [f"You index {self.domain}. A tool has already found the concepts of a document. List the relations the text states between them.",
                 "",
                 'The document is split into passages. Use only passages marked "(extract)"; "(context only)" passages help you understand them.',
                 "",
                 "Answer with every key of the JSON object. The `candidates` list must be empty: the concepts are already found.",
                 "",
                 RELATION_RULES, "source and target must be the words from the list of found concepts, exactly as written there.",
                 "The quote must come from the passage in the passage's own language, not from the list."]
        if brief:
            lines.append(brief)
        return "\n".join(lines) + "\n"

    def render_pick_system(self) -> str:
        """The system prompt that places a concept in the topic tree."""
        pick = self.pick
        example = f', for example "{pick.label_example}"' if pick.label_example else ""
        return (f"You place a concept in a topic tree for {pick.domain or self.domain}.\n"
                "Choose the existing topic the concept belongs under, or propose a new topic.\n"
                "- Choose an existing topic only if the concept is a kind of, or part of, that topic.\n"
                f"- A new topic label is a short noun phrase in {pick.label_language} naming an area{example}. "
                "It must not be the concept's own name.\n"
                "- When no topic fits, or none exist yet, set choice to null and give new_label and new_description.")


def load_prompt(path: Path | str) -> PromptConfig:
    """The `prompt:` section of a ladygraph.yaml; the default wording when the file has no such section."""
    with open(path, encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("prompt")
    return PromptConfig.model_validate(section or {})
