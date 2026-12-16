"""parser.py - public entry point of the NLP engine.

Usage (from the project root):
    from modules.NLP.parser import parse_prompt
    scene = parse_prompt("A small brown dog sitting next to a red car.")

CLI:
    python -m modules.NLP.parser "A small brown dog sitting next to a red car."
"""
from __future__ import annotations

import json
import sys

import spacy

from .extractor import SceneExtractor
from .output import SceneGraph, render, validate

_CONTENT_POS = {"NOUN", "PROPN", "ADJ", "VERB", "NUM"}


class SemanticParser:
    """prompt (str) -> scene graph dict (the NLP -> CV contract)."""

    def __init__(self, model: str = "en_core_web_sm"):
        try:
            self.nlp = spacy.load(model)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model}' is missing. Run: python -m spacy download {model}"
            ) from exc

    def parse_graph(self, prompt: str) -> SceneGraph:
        if not prompt.strip():
            raise ValueError("prompt is empty")

        # Each request owns extraction state; the shared spaCy parser is read-only.
        graph = SceneExtractor(self.nlp).extract(prompt)
        graph.refined_prompt = prompt
        graph.validation_errors = validate(graph.to_dict(), prompt)
        if graph.validation_errors:
            graph.needs_clarification = True
            return graph
        if graph.needs_clarification or graph.unverified_requirements:
            return graph

        rendered = render(graph)

        # Never lose user intent: if the controlled rendering drops any content word
        # (e.g. an unsupported verb or adjective), fall back to the user's own text.
        graph.refined_prompt = rendered
        if not rendered or self._missing_content(prompt, rendered) \
                or not self._same_order(graph, rendered):
            if rendered:
                graph.warnings.append(
                    "controlled rendering could drop or reorder details; "
                    "refined_prompt kept as the original text"
                )
            graph.refined_prompt = prompt

        errors = validate(graph.to_dict(), prompt)
        if errors:
            graph.validation_errors = errors
            graph.warnings.extend(f"validation: {e}" for e in errors)
            graph.needs_clarification = True
        return graph

    def parse(self, prompt: str) -> dict:
        return self.parse_graph(prompt).to_dict()

    # ----------------------------------------------------------------- helpers
    def _missing_content(self, original: str, rendered: str) -> set[str]:
        def lemmas(text):
            return {t.lemma_.lower() for t in self.nlp(text) if t.pos_ in _CONTENT_POS and not t.is_stop}
        return lemmas(original) - lemmas(rendered)

    def _same_order(self, graph: SceneGraph, rendered: str) -> bool:
        """Objects must appear in the rendered text in the same order as in the user's prompt."""
        nouns = [t.lemma_.lower() for t in self.nlp(rendered) if t.pos_ in ("NOUN", "PROPN")]
        pos = -1
        for o in graph.objects:
            head = o.name.split()[-1]
            try:
                pos = nouns.index(head, pos + 1)
            except ValueError:
                return False
        return True

    @staticmethod
    def _clean(prompt: str) -> str:
        text = prompt.strip()
        text = text[0].upper() + text[1:]
        return text if text[-1] in ".!?" else text + "."


_default_parser: SemanticParser | None = None


def parse_prompt(prompt: str) -> dict:
    """Convenience function: parse with a lazily created, shared SemanticParser."""
    global _default_parser
    if _default_parser is None:
        _default_parser = SemanticParser()
    return _default_parser.parse(prompt)


def main() -> None:
    text = " ".join(sys.argv[1:]) or "A small brown dog sitting next to a red car."
    print(json.dumps(parse_prompt(text), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
