# Primary-source reading notes

Reviewed 2026-11-16. Bibliographic keys are in [sources.bib](sources.bib).
These notes map literature to the project's questions; published performance
figures are not project results or a matched benchmark.

| Key / source | Contribution to the narrative | Limits and inspected material |
| --- | --- | --- |
| `huai2025snail` — [SNAIL dataset](https://snail-radar.github.io/) | Automotive sensor exports, calibration and reference provenance | Official overview/citation and local format/calibration/reference/issues documentation inspected; no new matched literature benchmark |
| `zhang2023ntu` — [NTU4DRadLM](https://arxiv.org/abs/2309.00962v1) | Prospective cross-platform automotive transfer; distinguish car runs from handcart runs | Official abstract and local author README inspected, including raw/enhanced radar topics, raw IMUs and reference provenance; actual sensor recordings absent |
| `girod2024brio` — [BRIO](https://arxiv.org/abs/2408.05764v1) | Direct robust Doppler factors with IMU preintegration; optional barometry and zero-velocity target tracks | Supplied nine-page PDF text, model page rendering, methods/results sections and official metadata inspected. A multicopter fixed-window optimization system, not our loose ESKF |
| `amodeo2026gaussian` — [Gaussian RIO, v5](https://arxiv.org/html/2412.13639v5) | Automotive reference for combining Doppler/inertial estimation with scan matching | Methods/evaluation sections inspected. Excludes NTU `garden`/`loop1` for IMU/radar gaps respectively; this is a published warning, not our audit. More input geometry and different metrics prevent direct ranking |
| `stironja2025delay` — [Temporal-delay RIO](https://arxiv.org/html/2503.02509v1) | Motivation for timing QA and observability before adding calibration states | Architecture and delay-model sections inspected. Uses ego-velocity factors, IMU preintegration and a time-offset state with a local constant-acceleration approximation; not a result for our recordings |
| `sola2017quaternion` — [ESKF rotations](https://arxiv.org/abs/1711.02508v1) | Rotation/perturbation background and a notation reference | Official abstract/metadata checked; a full convention-by-convention derivation against our code was not performed in this communication task |

BRIO's Welsch preference under its tested conditions does not establish that
OLS-initialized framewise Welsch IRLS is always reliable. The January local-
minimum tail in this project is an important counterexample to transferring
that conclusion across formulations. Its zero-velocity **target tracks** also
differ from our detected-vehicle-stop ZUPT/ZARU pseudo-observations. Its barometer
results motivate a conditional extension; installed SNAIL exports contain no
pressure measurements.

The local BRIO paper is [2408.05764v1.pdf](../../2408.05764v1.pdf). Do not copy
paper figures without checking reuse permissions; author a project-specific
schematic for the Doppler/frame explanation.

## Dataset documentation and versions

Local documentation snapshots: SNAIL `39b7f20`, NTU4DRadLM `9f95475`.
Keep those versions distinguishable from live pages checked on the review date.
The bibliography records the source versions inspected; Gaussian RIO was first
submitted in 2024 but the inspected v5 is dated 2026, so avoid citing it as an
unchanged 2024 manuscript.

- [SNAIL formats](https://snail-radar.github.io/docs/format.html) and
  [calibration](https://snail-radar.github.io/docs/calibration.html): local copies
  were inspected alongside `snail.py`, real PCD headers and run manifests.
- [SNAIL reference trajectories](https://snail-radar.github.io/docs/groundtruth.html):
  lidar-origin TLS-map localization, forward/backward consistency indicators,
  distinct PGO/GNSS products, and limited TLS coverage on long routes.
- [SNAIL timing issues](https://snail-radar.github.io/docs/issues.html): released
  corrections are already applied to data/reference products; do not apply twice.
- [NTU author repository](https://github.com/junzhang2016/NTU4DRadLM): sensor
  topics, calibration layout, car/handcart distinction and dataset citation.

Published reference consistency is not an absolute uncertainty guarantee.
Actual acquired-file QA and experiment-specific source/input hashes in the
parent `results/` remain necessary. No additional publications, datasets or
external implementations were downloaded or installed.
