import pytest

from huggingface_hub.cli._file_listing import format_size


@pytest.mark.parametrize(
    "size, expected",
    [
        (0, "0 B"),
        (999, "999 B"),
        (1000, "1.0 KB"),
        (999_949, "999.9 KB"),
        (999_950, "1.0 MB"),  # rounds up to the next unit, not "1000.0 KB"
        (999_999_999, "1.0 GB"),  # not "1000.0 MB"
        (10**15, "1.0 PB"),
    ],
)


def test_format_size_human_readable(size: int, expected: str) -> None:
    assert format_size(size, human_readable=True) == expected


def test_format_size_raw() -> None:
    assert format_size(999_950) == "999950"
