Real data
---------

Reconstruction of real PET data.  All examples of this section need data
that must be downloaded first and are **not run** when the documentation is
built.

- The data sets of the `PETRIC <https://github.com/SyneRBI/PETRIC>`_
  challenges (2024 and 2025: Siemens mMR and Vision600, GE Discovery MI and
  D690, Mediso AnyScan, Positrigo NeuroLF; non-TOF and TOF), read with
  :mod:`parallelproj.io.interfile` -- STIR is not needed
  (``scripts/download_petric_data.py``; default: ``Siemens_mMR_NEMA_IQ`` of
  PETRIC 1, non-TOF).
- A 2 h acquisition of the NEMA image quality phantom on a GE Discovery MI
  4-ring PET/CT (TOF sinograms, `Zenodo <https://doi.org/10.5281/zenodo.24021775>`_).
