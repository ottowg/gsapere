from gsapere.pipeline.config import PrunerConfig
from gsapere.pruner.evaluate import remove_overlapping_spans


def test_keeps_highest_scored_of_overlapping_group():
    spans = [(0, 2, 0.4, "NIL"), (1, 1, 0.9, "NIL"), (4, 5, 0.3, "NIL")]
    assert remove_overlapping_spans(spans) == [
        (1, 1, 0.9, "NIL"),
        (4, 5, 0.3, "NIL"),
    ]


def test_ignores_labels_no_gold_leakage():
    # A gold-labelled span overlapping a higher-scored NIL span must be
    # dropped exactly like an unlabelled one.
    with_gold = [(0, 1, 0.9, "NIL"), (1, 2, 0.5, "Method")]
    without_gold = [(0, 1, 0.9, "NIL"), (1, 2, 0.5, "NIL")]
    assert [s[:3] for s in remove_overlapping_spans(with_gold)] == [
        s[:3] for s in remove_overlapping_spans(without_gold)
    ] == [(0, 1, 0.9)]


def test_adjacent_spans_do_not_overlap():
    spans = [(0, 1, 0.9, "NIL"), (2, 3, 0.8, "NIL")]
    assert remove_overlapping_spans(spans) == spans


def test_nested_spans_removed():
    spans = [(0, 5, 0.9, "NIL"), (2, 3, 0.8, "NIL")]
    assert remove_overlapping_spans(spans) == [(0, 5, 0.9, "NIL")]


def test_pipeline_config_default_keeps_overlaps():
    cfg = PrunerConfig(model_dir="x", base_model_name_or_path="y")
    assert cfg.remove_overlaps is False
    cfg = PrunerConfig(
        model_dir="x", base_model_name_or_path="y", remove_overlaps=True
    )
    assert cfg.remove_overlaps is True
