import nibabel as nb
import numpy as np

from brainles_preprocessing.defacing.quickshear.nipy_quickshear import (
    run_quickshear,
)


def _defaced_rps(mask_rps, buffer):
    """Run run_quickshear on a mask given in RPS orientation.

    An identity affine is RAS, so run_quickshear reorients to RPS by
    flipping axis 1; flipping before and after keeps the test in RPS
    coordinates, where axis 1 is P and axis 2 is S.
    """
    img = nb.Nifti1Image(
        np.ascontiguousarray(mask_rps[:, ::-1, :].astype(np.uint8)),
        affine=np.eye(4),
    )
    defaced = run_quickshear(img, buffer=buffer)
    return np.asarray(defaced)[:, ::-1, :]


def test_cut_reaches_p_positions_beyond_s_axis_length():
    # P axis (40) longer than S axis (20), with the cut line still above
    # zero at P positions >= shape_S. The old code evaluated the line
    # over arange(shape_S), so columns at x >= 20 were never cut.
    mask = np.zeros((3, 40, 20), dtype=np.uint8)
    mask[:, 30:40, 15:20] = 1

    defaced = _defaced_rps(mask, buffer=0)

    # Cut height at x=25 is 19 and at x=39 is 5.
    assert not defaced[:, 25, :19].any()
    assert not defaced[:, 39, :5].any()
    assert defaced[:, 39, 5:].all()
    # No brain voxel is removed.
    assert defaced[mask > 0].all()


def test_rising_cut_line_below_zero_leaves_early_columns_untouched():
    # Rising cut line (slope 1) that is below zero at P=0. The old code
    # zipped the filtered x positions with the unfiltered ys, pairing
    # the first cut column with a negative height and erasing almost
    # the whole column, brain included.
    mask = np.zeros((3, 30, 40), dtype=np.uint8)
    for p in range(20):
        mask[:, p, p + 5 : 38] = 1

    defaced = _defaced_rps(mask, buffer=5)

    # Cut height is 0 at x=0 and x=1, and 9 at x=10.
    assert defaced[:, 0, :].all()
    assert defaced[:, 1, :].all()
    assert not defaced[:, 10, :9].any()
    assert defaced[:, 10, 9:].all()
    # No brain voxel is removed.
    assert defaced[mask > 0].all()
