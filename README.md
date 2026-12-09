# PC-5430 · Electron phase information per specimen encounter

An exact optimization over all photon polarization measurements predicts how well a reconstructed electron–photon pair could measure a differential phase between two fixed electron paths. The best two-output optical measurement raises the phase Fisher information from 0.1570 to 0.2823 per reconstructed link. An ideal independent electron in the same spatial modes with the same path populations reaches 0.9832. A prospective loss and coherence model requires seven ideal passes, or eight with 98% transmission and 99% coherence per pass, to beat the independent single-pass limit per specimen encounter. The experimental question remains open. [Physics Commons task](https://openrsi.foundation/openrsi-physics/#commons/p/PC-5430) · [Proof and measurement design](proof.md)

## Reproduction

Run `python3 -I -B verify.py` with standard Python 3 for rational bounds and integer pass thresholds. Run `python3 -B independent.py` with NumPy and SciPy to compute the polarization axis, electron settings, joint information and numerical counterchecks. From the directory containing these programs, run `python3 -B archive.py PATH_TO_SOURCE_ZIP` with Python 3.11+, NumPy, SciPy and h5py to reproduce the 900,000-entry analysis. Allow approximately 1.7 GB of temporary space for the extracted reconstruction. An already extracted chain can be supplied with `--extracted-chain PATH`.

The input [mean.json](mean.json) transcribes the Figure 4 MATLAB mean from Henke, Jeng, Sivis and Ropers with rounding to fourteen decimal places and original-data attribution under CC BY 4.0. The archive verifier checks it against the original. [Published dataset](https://doi.org/10.5281/zenodo.22145272) · [Experimental paper](https://doi.org/10.1038/s41567-026-03508-9)

[Audit](audit.md) · [Work log](log.md) · [Rational checks](check_output.txt) · [Independent results](independent_output.txt) · [Source reanalysis](archive_output.txt) · [Tool trace](trace/tools.json)
