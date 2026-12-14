# MAP reconstruction at a target resolution (work in progress)

This folder holds the MAP target-resolution work that was taken out of the
parallelproj 3.0 release because the approach needs more thought. It is not
part of the package, not built into the docs and not run by CI.

The DOI (parallax) sinogram resolution models stay in the package. They are
`parallelproj.resolution.doi_radial_kernel`, `mean_interaction_depth`,
`sinogram_radial_positions` and `parallelproj.pet_lors.SinogramResolutionOperator`.

## Contents

| file | what |
|---|---|
| `map_resolution.py` | The former MAP part of `parallelproj.resolution`. It has `lir_spectra` / `predicted_resolution` (local impulse response via local Fourier analysis), `beta_for_target_resolution`, `post_filter_for_target_resolution`, `gaussian_filter_transfer`, `approximate_fisher_diagonal`, `kappa_for_uniform_resolution`, `axial_weight_for_isotropic_resolution`, `measured_resolution`, `mtf50_fwhm` and `halfmax_fwhm`. |
| `00_map_target_resolution.py` | The former gallery example `07_resolution/00_map_target_resolution.py`. It is a 3D TOF scanner with a shift-variant resolution model, a torso / head phantom, a quadratic prior with kappa, direction-dependent pair weights and an axial weight, a Gaussian post-filter, and a comparison with OSEM. |
| `resolution_utils.py` | Helpers of the example: scanner, phantom, OSEM, preconditioned SVRG MAP solver, probes and figures. |
| `test_map_resolution.py` | The tests of `map_resolution.py`, moved from `tests/test_resolution.py`. |

## How to run

From this folder (the files import `map_resolution` / `resolution_utils` from
the current directory), with parallelproj installed (e.g. in the pixi
environment):

```bash
cd wip/map_resolution
python -m pytest test_map_resolution.py
python 00_map_target_resolution.py   # a few minutes on a GPU, hours on a CPU
```

## Open points before this can come back

- Open review points from issue #233:
  - the convexity bound for alpha;
  - stale ring-difference numbers in the text;
  - the memory requirement (more than 12 GB on the CPU defaults);
  - the epoch rule;
  - the odd number of sides (37) of the torso scanner, which now warns.
- Rethink the method itself: which resolution measure to use (MTF50 vs.
  half-max), whether the kappa / direction-weight design is worth its
  complexity compared with OSEM + post-filter, and a simpler, cheaper example.
- History: #208, #215, #217, #233.
