from pathlib import Path

import numpy as np

import torch_slicepick


def test_imports_with_version():
    assert isinstance(torch_slicepick.__version__, str)


def test_pick_slice_index_from_path(tmp_path: Path):
    vol = np.random.randn(32, 64, 64).astype(np.float32)
    p = tmp_path / "vol.npy"
    np.save(p, vol)
    z = torch_slicepick.pick_slice_index(str(p), device="cpu")
    assert isinstance(z, int)
    assert 0 <= z < vol.shape[0]


def test_picks_informative_slice_cpu_refine_true():
    # Construct a volume where one slice has strong edges (checkerboard).
    D, H, W = 32, 64, 64
    vol = np.zeros((D, H, W), dtype=np.float32)
    z_target = 16
    yy, xx = np.indices((H, W))
    checker = ((yy + xx) % 2).astype(np.float32) * 100.0
    vol[z_target] = checker

    z = torch_slicepick.pick_slice_index_from_volume(vol, device="cpu", thickness=4, refine_within_best=True)
    assert z == z_target
    sl = torch_slicepick.extract_slice_from_volume(vol, device="cpu", thickness=4, refine_within_best=True)
    assert np.array_equal(sl, vol[z_target])


def test_no_refine_returns_center_slice_of_best_slab():
    # Put the "informative" slice off-center within its slab; without refinement
    # we expect the algorithm to return the slab center slice.
    D, H, W = 32, 64, 64
    vol = np.zeros((D, H, W), dtype=np.float32)
    yy, xx = np.indices((H, W))
    vol[17] = ((yy + xx) % 2).astype(np.float32) * 100.0  # slab [16,20)

    z = torch_slicepick.pick_slice_index_from_volume(vol, device="cpu", thickness=4, refine_within_best=False)
    assert z == 18  # center slice of slab [16,20)
    sl = torch_slicepick.extract_slice_from_volume(vol, device="cpu", thickness=4, refine_within_best=False)
    assert np.array_equal(sl, vol[18])


def test_picks_informative_slice_far_from_middle_when_allowed_by_prior():
    # Put a very "informative" slice near the edge of the volume.
    # We relax the middleness prior (center_halfwidth_frac=1.0) to avoid brittle
    # behavior where the prior could hard-suppress edge slices.
    D, H, W = 32, 64, 64
    vol = np.zeros((D, H, W), dtype=np.float32)
    z_target = 2
    yy, xx = np.indices((H, W))
    checker = ((yy + xx) % 2).astype(np.float32) * 10_000.0
    vol[z_target] = checker

    z = torch_slicepick.pick_slice_index_from_volume(
        vol,
        device="cpu",
        thickness=4,
        refine_within_best=True,
        center_halfwidth_frac=1.0,
    )
    assert z == z_target
