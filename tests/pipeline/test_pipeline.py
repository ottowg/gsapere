"""Tests for pipeline/pipeline.py — Pipeline orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import spacy

from gsapere.pipeline.pipeline import Pipeline


class TestPipelineFromYaml:
    def test_from_yaml_returns_pipeline(self, minimal_config_yaml: Path) -> None:
        with (
            patch("gsapere.pipeline.pruner_runner.PrunerRunner._load_model"),
            patch("gsapere.pipeline.hgere_runner.HGERERunner._load_model"),
        ):
            pipeline = Pipeline.from_yaml(minimal_config_yaml)
        assert isinstance(pipeline, Pipeline)

    def test_from_yaml_string_path(self, minimal_config_yaml: Path) -> None:
        with (
            patch("gsapere.pipeline.pruner_runner.PrunerRunner._load_model"),
            patch("gsapere.pipeline.hgere_runner.HGERERunner._load_model"),
        ):
            pipeline = Pipeline.from_yaml(str(minimal_config_yaml))
        assert isinstance(pipeline, Pipeline)


class TestPipelineProcessDocument:
    def _make_pipeline(self, minimal_config_yaml: Path) -> Pipeline:
        with (
            patch("gsapere.pipeline.pruner_runner.PrunerRunner._load_model"),
            patch("gsapere.pipeline.hgere_runner.HGERERunner._load_model"),
        ):
            return Pipeline.from_yaml(minimal_config_yaml)

    def test_process_document_calls_pruner_then_hgere(
        self, minimal_config_yaml: Path, tiny_doc: dict
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        call_order: list[str] = []

        def mock_pruner_run(docs: list, **kwargs: Any) -> list:
            call_order.append("pruner")
            return [
                dict(d, predicted_ner=[[]], ner_candidates_proba=[[]]) for d in docs
            ]

        def mock_hgere_run(docs: list, **kwargs: Any) -> list:
            call_order.append("hgere")
            return [dict(d, predicted_ner=[[]], predicted_rel=[[]]) for d in docs]

        pipeline._pruner.run = mock_pruner_run  # type: ignore[assignment]
        pipeline._hgere.run = mock_hgere_run  # type: ignore[assignment]

        pipeline.process_document(tiny_doc)
        assert call_order == ["pruner", "hgere"]

    def test_process_document_returns_dict(
        self, minimal_config_yaml: Path, tiny_doc: dict
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        enriched_doc = dict(tiny_doc, predicted_ner=[[]], predicted_rel=[[]])

        pipeline._pruner.run = lambda docs, **kw: [  # type: ignore[assignment]
            dict(d, predicted_ner=[[]], ner_candidates_proba=[[]]) for d in docs
        ]
        pipeline._hgere.run = lambda docs, **kw: [enriched_doc]  # type: ignore[assignment]

        result = pipeline.process_document(tiny_doc)
        assert isinstance(result, dict)

    def test_process_document_output_has_expected_keys(
        self, minimal_config_yaml: Path, tiny_doc: dict
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)

        def mock_pruner_run(docs: list, **kwargs: Any) -> list:
            return [
                dict(d, predicted_ner=[[]], ner_candidates_proba=[[]]) for d in docs
            ]

        def mock_hgere_run(docs: list, **kwargs: Any) -> list:
            return [
                dict(
                    d,
                    predicted_ner=[[]],
                    predicted_ner_proba=[[]],
                    predicted_rel=[[]],
                    predicted_rel_proba=[[]],
                )
                for d in docs
            ]

        pipeline._pruner.run = mock_pruner_run  # type: ignore[assignment]
        pipeline._hgere.run = mock_hgere_run  # type: ignore[assignment]

        result = pipeline.process_document(tiny_doc)
        assert "ner_candidates_proba" in result
        assert "predicted_ner" in result
        assert "predicted_rel" in result


class TestPipelineProcessDocuments:
    def _make_pipeline(self, minimal_config_yaml: Path) -> Pipeline:
        with (
            patch("gsapere.pipeline.pruner_runner.PrunerRunner._load_model"),
            patch("gsapere.pipeline.hgere_runner.HGERERunner._load_model"),
        ):
            return Pipeline.from_yaml(minimal_config_yaml)

    def test_process_documents_returns_same_count(
        self, minimal_config_yaml: Path, tiny_docs: list
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)

        pipeline._pruner.run = lambda docs, **kw: [  # type: ignore[assignment]
            dict(d, predicted_ner=[[]], ner_candidates_proba=[[]]) for d in docs
        ]
        pipeline._hgere.run = lambda docs, **kw: [  # type: ignore[assignment]
            dict(d, predicted_ner=[[]], predicted_rel=[[]]) for d in docs
        ]

        results = pipeline.process_documents(tiny_docs)
        assert len(results) == len(tiny_docs)

    def test_process_documents_empty_list(self, minimal_config_yaml: Path) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        pipeline._pruner.run = lambda docs, **kw: docs  # type: ignore[assignment]
        pipeline._hgere.run = lambda docs, **kw: docs  # type: ignore[assignment]

        results = pipeline.process_documents([])
        assert results == []

    def test_process_document_delegates_to_process_documents(
        self, minimal_config_yaml: Path, tiny_doc: dict
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        enriched = dict(tiny_doc, predicted_ner=[[]])

        call_args: list[list] = []

        def mock_process_docs(docs: list) -> list:
            call_args.append(docs)
            return [enriched]

        pipeline.process_documents = mock_process_docs  # type: ignore[method-assign]
        result = pipeline.process_document(tiny_doc)

        assert call_args[0] == [tiny_doc]
        assert result == enriched


class TestPipelineProcessTextUnits:
    def _make_pipeline(self, minimal_config_yaml: Path) -> Pipeline:
        with (
            patch("gsapere.pipeline.pruner_runner.PrunerRunner._load_model"),
            patch("gsapere.pipeline.hgere_runner.HGERERunner._load_model"),
        ):
            return Pipeline.from_yaml(minimal_config_yaml)

    def test_nlp_is_blank_english_pipeline(self, minimal_config_yaml: Path) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        assert isinstance(pipeline.nlp, spacy.language.Language)
        assert pipeline.nlp.lang == "en"
        assert pipeline.nlp.pipe_names == []

    def test_converts_processes_and_extracts_in_order(
        self, minimal_config_yaml: Path
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        text_units = [{"doc_id": "doc1", "text": "BERT trains fast.", "begin": 0}]
        plmarker_doc_stub = {
            "doc_id": "doc1",
            "sentences": [["BERT", "trains", "fast", "."]],
        }
        calls: dict[str, Any] = {}

        def fake_plmarker(units: list, nlp: Any) -> tuple[list, list]:
            calls["plmarker_args"] = (units, nlp)
            return [plmarker_doc_stub], []

        def fake_process_documents(docs: list, **kw: Any) -> list:
            calls["process_documents_docs"] = docs
            return [dict(docs[0], predicted_ner=[[]], predicted_rel=[[]])]

        def fake_plmarker_doc(
            doc: dict, annotator: str, mode: str
        ) -> tuple[list, list]:
            calls["plmarker_doc_args"] = (doc, annotator, mode)
            return [{"label": "Method"}], [{"relation_label": "used-for"}]

        with (
            patch(
                "gsapere.pipeline.pipeline.gh.load.text_units.plmarker", fake_plmarker
            ),
            patch(
                "gsapere.pipeline.pipeline.gh.extract.annotations.plmarker_doc",
                fake_plmarker_doc,
            ),
        ):
            pipeline.process_documents = fake_process_documents  # type: ignore[method-assign]
            results = pipeline.process_text_units(text_units)

        assert calls["plmarker_args"] == (text_units, pipeline.nlp)
        assert calls["process_documents_docs"] == [plmarker_doc_stub]
        assert calls["plmarker_doc_args"][1] == "gsap-ere"
        assert calls["plmarker_doc_args"][2] == "predictions_ner"
        assert results == ([{"label": "Method"}], [{"relation_label": "used-for"}])

    def test_flattens_spans_and_rels_across_multiple_docs(
        self, minimal_config_yaml: Path
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        doc1 = {"doc_id": "doc1", "sentences": [["a"]]}
        doc2 = {"doc_id": "doc2", "sentences": [["b"]]}

        def fake_plmarker_doc(
            doc: dict, annotator: str, mode: str
        ) -> tuple[list, list]:
            return (
                [{"doc_id": doc["doc_id"], "id": 0}],
                [{"doc_id": doc["doc_id"], "subject_id": 0, "object_id": 0}],
            )

        with (
            patch(
                "gsapere.pipeline.pipeline.gh.load.text_units.plmarker",
                lambda units, nlp: ([doc1, doc2], []),
            ),
            patch(
                "gsapere.pipeline.pipeline.gh.extract.annotations.plmarker_doc",
                fake_plmarker_doc,
            ),
        ):
            pipeline.process_documents = lambda docs, **kw: docs  # type: ignore[method-assign]
            spans, rels = pipeline.process_text_units(
                [{"doc_id": "doc1"}, {"doc_id": "doc2"}]
            )

        assert spans == [
            {"doc_id": "doc1", "id": 0},
            {"doc_id": "doc2", "id": 0},
        ]
        assert rels == [
            {"doc_id": "doc1", "subject_id": 0, "object_id": 0},
            {"doc_id": "doc2", "subject_id": 0, "object_id": 0},
        ]

    def test_logs_warning_on_alignment_errors(
        self, minimal_config_yaml: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)

        # gsaphub keeps a doc even when some of its text units misalign;
        # the alignment issues are reported separately in ``errors``.
        def fake_plmarker(units: list, nlp: Any) -> tuple[list, list]:
            return (
                [{"doc_id": "doc1", "sentences": [["a"]]}],
                [{"doc_id": "doc1", "error": "misaligned"}],
            )

        with (
            patch(
                "gsapere.pipeline.pipeline.gh.load.text_units.plmarker", fake_plmarker
            ),
            caplog.at_level(logging.WARNING),
        ):
            pipeline.process_documents = lambda docs, **kw: []  # type: ignore[method-assign]
            results = pipeline.process_text_units([{"doc_id": "doc1"}])

        assert results == ([], [])
        assert any("failed tokenisation alignment" in r.message for r in caplog.records)

    def test_custom_annotator_is_forwarded(self, minimal_config_yaml: Path) -> None:
        pipeline = self._make_pipeline(minimal_config_yaml)
        doc = {"doc_id": "doc1", "sentences": [["a"]]}
        annotators_seen: list[str] = []

        def fake_plmarker_doc(
            doc: dict, annotator: str, mode: str
        ) -> tuple[list, list]:
            annotators_seen.append(annotator)
            return [], []

        with (
            patch(
                "gsapere.pipeline.pipeline.gh.load.text_units.plmarker",
                lambda units, nlp: ([doc], []),
            ),
            patch(
                "gsapere.pipeline.pipeline.gh.extract.annotations.plmarker_doc",
                fake_plmarker_doc,
            ),
        ):
            pipeline.process_documents = lambda docs, **kw: docs  # type: ignore[method-assign]
            pipeline.process_text_units([{"doc_id": "doc1"}], annotator="custom-model")

        assert annotators_seen == ["custom-model"]
