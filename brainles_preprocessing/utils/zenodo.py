from pathlib import Path

from auxiliary.zenodo import ZenodoException, fetch_record

__all__ = ["ZenodoException", "fetch_atlases", "fetch_synthstrip"]

ATLASES_FOLDER = Path(__file__).parent.parent / "registration" / "atlases"
ATLASES_RECORD_ID = "15236131"

SYNTHSTRIP_FOLDER = Path(__file__).parent.parent / "brain_extraction" / "weights"
SYNTHSTRIP_RECORD_ID = "16535633"


def fetch_atlases() -> Path:
    """
    Ensure that the required atlases are available locally, downloading them if necessary.

    Returns:
        Path: The path to the folder containing the atlases.

    Raises:
        ZenodoException: If the atlases are not available locally and cannot be downloaded.
    """
    return fetch_record(ATLASES_RECORD_ID, ATLASES_FOLDER, label="atlases")


def fetch_synthstrip() -> Path:
    """
    Ensure that the SynthStrip weights are available locally, downloading them if necessary.

    Returns:
        Path: The path to the folder containing the SynthStrip weights.

    Raises:
        ZenodoException: If the weights are not available locally and cannot be downloaded.
    """
    return fetch_record(
        SYNTHSTRIP_RECORD_ID, SYNTHSTRIP_FOLDER, label="SynthStrip weights"
    )
