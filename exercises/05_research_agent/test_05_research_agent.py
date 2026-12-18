import pytest

PAPER = {"authors": ["Isensee F", "Jaeger PF", "Kohl SAA"], "year": 2021, "venue": "Nature Methods",
         "title": "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation",
         "doi": "10.1038/s41592-020-01008-z"}


def test_reference(target):
    ref = target.format_reference(PAPER)
    assert ref.startswith("Isensee F, Jaeger PF, et al. (2021). nnU-Net")
    assert ref.endswith("https://doi.org/10.1038/s41592-020-01008-z")
    assert "doi.org" not in target.format_reference({**PAPER, "doi": None})


def test_reference_never_guesses(target):
    with pytest.raises(ValueError):
        target.format_reference({**PAPER, "year": None})


def test_check_answer(target):
    sources = {"S1": "https://doi.org/10.1038/s41592-020-01008-z", "S2": "https://github.com/MIC-DKFZ/nnUNet"}
    good = target.check_answer("nnU-Net [S1] (10.1038/s41592-020-01008-z) has code [S2].", sources)
    assert good == {"unknown_ids": [], "unsupported_dois": [], "uncited": False}
    bad = target.check_answer("See [S3] and 10.9999/made.up.2024", sources)
    assert bad["unknown_ids"] == ["S3"] and bad["unsupported_dois"] == ["10.9999/made.up.2024"]
    assert target.check_answer("No citations here.", sources)["uncited"]


def test_labels(target):
    kinds = {"S1": "paper", "S2": "repo", "S3": "snippet"}
    assert target.label_claims(["A [S1].", "B [S2].", "C [S3].", "D."], kinds) == [
        "[paper]", "[code]", "[unverified]", "[interp]"]
