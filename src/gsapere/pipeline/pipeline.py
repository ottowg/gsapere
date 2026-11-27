"""Pipeline — combines PrunerRunner and HGERERunner for on-demand inference."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import gsaphub as gh
import spacy

from gsapere.pipeline.config import PipelineConfig
from gsapere.pipeline.hgere_runner import HGERERunner
from gsapere.pipeline.pruner_runner import PrunerRunner

logger = logging.getLogger(__name__)


class Pipeline:
    """Two-stage entity and relation extraction pipeline.

    Load once, call process_document() or process_documents() on demand.
    Both models stay resident in memory between calls — suitable for use as
    a service backend.

    Example::

        pipeline = Pipeline.from_yaml("config.yaml")

        # On each incoming request:
        result = pipeline.process_document(doc)
    """

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config
        self._pruner = PrunerRunner(config.pruner, config.label_sets[0])
        self._hgere = HGERERunner(config.hgere, config.label_sets)
        self.nlp = spacy.blank("en")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Pipeline":
        """Initialise the pipeline from a YAML config file.

        Args:
            path: Path to the pipeline YAML configuration file.

        Returns:
            Fully initialised Pipeline with both models loaded.
        """
        config = PipelineConfig.from_yaml(path)
        return cls(config)

    @classmethod
    def from_preset(cls, name: str) -> "Pipeline":
        """Initialise the pipeline from a built-in preset.

        Models are downloaded from HuggingFace Hub on first use and cached
        locally — no local files or config needed.

        Available presets:
            ``"gsap-ere"`` — GSAP-ERE fine-grained ERE on ML papers.

        Args:
            name: Preset name (e.g. ``"gsap-ere"``).

        Returns:
            Fully initialised Pipeline with both models loaded.

        Raises:
            KeyError: If the preset name is not recognised.
        """
        from gsapere.pipeline.presets import PRESETS

        if name not in PRESETS:
            available = ", ".join(sorted(PRESETS))
            raise KeyError(f"Unknown preset {name!r}. Available: {available}")
        return cls(PRESETS[name])

    def process_document(self, doc: dict[str, Any]) -> dict[str, Any]:
        """Process a single document.

        Args:
            doc: Document dict with at least ``doc_key`` and ``sentences``.

        Returns:
            Enriched document with ``ner_candidates_proba``, ``predicted_ner``,
            ``predicted_ner_proba``, ``predicted_rel``, ``predicted_rel_proba``.
        """
        results = self.process_documents([doc])
        return results[0]

    def process_text_units(
        self,
        text_units: list[dict[str, Any]],
        annotator: str = "gsap-ere",
        show_progress: bool = False,
        debug_break_on_first_rel: bool = False,
        debug_log_rel_probs: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Process text units in gsaphub's annotation format.

        Converts ``text_units`` to PLMarker-formatted documents via
        ``gsaphub.load.text_units.plmarker`` (tokenising with ``self.nlp``),
        runs them through :meth:`process_documents`, then converts the
        predictions back to gsap's annotation format (spans/rels) via
        ``gsaphub.extract.annotations.plmarker_doc``.

        Args:
            text_units: Text units, each with ``doc_id``, ``text``, ``begin``,
                ``url_inception``, ``annotations``, and ``relations``.
            annotator: Annotator name attached to the extracted spans/relations.
            show_progress: Show tqdm progress bars.
            debug_break_on_first_rel: Raise after the first predicted relation.
            debug_log_rel_probs: Log top-5 relation probabilities for every span pair.

        Returns:
            ``(spans, rels)`` — flat lists of predicted entities and relations
            across all documents (each entry carries its own ``doc_id``).
            ``plmarker_doc`` is called once per document, so ``span["id"]``
            and ``rel["subject_id"]``/``rel["object_id"]`` are only unique
            *within* a ``doc_id`` (they restart at 0 for each document) —
            resolve a relation's span via ``(doc_id, id)``, not ``id`` alone.
        """
        docs, errors = gh.load.text_units.plmarker(text_units, self.nlp)
        unique_doc_ids = {unit["doc_id"] for unit in text_units}
        assert len(docs) == len(unique_doc_ids), (
            f"gh.load.text_units.plmarker produced {len(docs)} doc(s) but "
            f"text_units contain {len(unique_doc_ids)} unique doc_id(s): "
            f"{sorted(unique_doc_ids)}"
        )
        if errors:
            logger.warning(
                "plmarker: %d text unit(s) failed tokenisation alignment: %s",
                len(errors),
                errors,
            )
        predicted_docs = self.process_documents(
            docs,
            show_progress=show_progress,
            debug_break_on_first_rel=debug_break_on_first_rel,
            debug_log_rel_probs=debug_log_rel_probs,
        )
        all_spans: list[dict[str, Any]] = []
        all_rels: list[dict[str, Any]] = []
        for doc in predicted_docs:
            spans, rels = gh.extract.annotations.plmarker_doc(
                doc, annotator=annotator, mode="predictions_ner"
            )
            all_spans.extend(spans)
            all_rels.extend(rels)
        return all_spans, all_rels

    def process_documents(
        self,
        docs: list[dict[str, Any]],
        show_progress: bool = False,
        debug_break_on_first_rel: bool = False,
        debug_log_rel_probs: bool = False,
    ) -> list[dict[str, Any]]:
        """Process a batch of documents using the first configured label set.

        For single-label-set configs this is the only label set. For
        multi-label-set configs, use :meth:`process_documents_multi` to get
        predictions for all label sets.

        Args:
            docs: List of document dicts.
            show_progress: Show tqdm progress bars.
            debug_break_on_first_rel: Raise after the first predicted relation.

        Returns:
            List of enriched documents in the same order.
        """
        if not docs:
            return []
        docs_with_candidates = self._pruner.run(docs, show_progress=show_progress)
        return self._hgere.run(
            docs_with_candidates,
            show_progress=show_progress,
            debug_break_on_first_rel=debug_break_on_first_rel,
            debug_log_rel_probs=debug_log_rel_probs,
        )

    def process_documents_multi(
        self,
        docs: list[dict[str, Any]],
        show_progress: bool = False,
        debug_break_on_first_rel: bool = False,
        debug_log_rel_probs: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Process documents through all configured label sets.

        The pruner runs once; HGERE runs once per label set, each time
        activating the corresponding head. Returns a dict so callers can write
        separate output files per label set.

        Args:
            docs: List of document dicts.
            show_progress: Show tqdm progress bars.
            debug_break_on_first_rel: Raise after the first predicted relation.

        Returns:
            ``{label_set: enriched_docs}`` — one list per label set, same order
            as input.
        """
        if not docs:
            return {ls: [] for ls in self._config.label_sets}
        docs_with_candidates = self._pruner.run(docs, show_progress=show_progress)
        return self._hgere.run_multi(
            docs_with_candidates,
            show_progress=show_progress,
            debug_break_on_first_rel=debug_break_on_first_rel,
            debug_log_rel_probs=debug_log_rel_probs,
        )
