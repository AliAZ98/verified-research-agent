PAPER = """# nnU-Net

## Abstract

We present a self-configuring method.

## Method

The preprocessing pipeline resamples images and normalises intensities.

Training uses a U-Net with deep supervision.

## Results

Dice scores improve on 23 datasets."""


def test_split_merges_short_paragraphs(target):
    passages = target.split_passages(PAPER, max_chars=120)
    assert all(passages) and all(len(p) <= 160 for p in passages)
    assert "".join(passages).count("Dice") == 1
    assert len(target.split_passages(PAPER, max_chars=10_000)) == 1


def test_best_passages_in_document_order(target):
    found = target.best_passages(PAPER, "preprocessing intensities dice", k=2, max_chars=80)
    assert len(found) == 2 and "preprocessing" in found[0] and "Dice" in found[1]
    assert target.best_passages(PAPER, "zebra") == []


def test_outline(target):
    assert target.outline(PAPER) == [(1, "nnU-Net"), (2, "Abstract"), (2, "Method"), (2, "Results")]
