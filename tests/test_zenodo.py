"""The download itself is tested in ``auxiliary``; this covers how it is used here."""

from unittest.mock import patch

import auxiliary.zenodo
import pytest

from brainles_preprocessing.utils import zenodo

FETCHERS = [
    (zenodo.fetch_atlases, "15236131", zenodo.ATLASES_FOLDER),
    (zenodo.fetch_synthstrip, "16535633", zenodo.SYNTHSTRIP_FOLDER),
]


@pytest.mark.parametrize("fetch, record_id, folder", FETCHERS)
def test_fetches_record_into_package_folder(fetch, record_id, folder):
    expected = folder / f"{record_id}_v1.0.0"
    with patch.object(zenodo, "fetch_record", return_value=expected) as fetch_record:
        assert fetch() == expected

    fetch_record.assert_called_once()
    assert fetch_record.call_args.args == (record_id, folder)
    # Folders from earlier releases are named "{record_id}_v{version}", which is
    # the default prefix. Another one would orphan them and download again.
    assert "folder_prefix" not in fetch_record.call_args.kwargs


@pytest.mark.parametrize("fetch, record_id, folder", FETCHERS)
def test_download_errors_are_raised(fetch, record_id, folder):
    error = auxiliary.zenodo.ZenodoException("Zenodo is unreachable")
    with patch.object(zenodo, "fetch_record", side_effect=error):
        with pytest.raises(zenodo.ZenodoException, match="unreachable"):
            fetch()
