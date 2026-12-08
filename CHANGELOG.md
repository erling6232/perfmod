# Changelog / release notes

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!--next-version-placeholder-->

## [v0.2.0] - 2026-12-08
* Release

## [v0.2.0-dev12] - 2026-11-04
* compute_peak_amp: Correctly return 3 values when peak amp is not found, not 2.
* Modified license specifier to be compatible with todays build tools.

## [v0.2.0-dev10] - 2026-11-03
* Corrected calculation of integrals using actual time.
 
## [v0.2.0-dev9] - 2026-10-19

## [v0.2.0-dev8] - 2026-07-01
### Added
* semiquant.logistic_then_linear().

## [v0.2.0-dev7] - 2026-06-24
### Changed
* semiquant.calculate_washin(): Use inflection time as TTP with logistic curve.

## [v0.2.0-dev6] - 2026-06-23
### Added
* semiquant.find_shoulder().
* semiquant.calculate_auc_maps().

## [v0.2.0-dev0] - 2026-06-18
### Added
* Semiquant methods for washin, ttp and peak amplitude

## [v0.1.2] - 2026-06-12
* fit_curve_voxels: Record chi-square statistic and pvalue in output
* fit_curves: shift parker AIF to match actual data
* Require imagedata >= 3.9.4

## [v0.1.2-dev0] - 2026-04-17
* fit_curves: shift parker AIF to match actual data

## [v0.1.1] - 2026-04-09
* Removed debugging output.

## [v0.1.0] - 2026-04-09
* First beta release.

## [v0.0.7] - 2026-04-09
* Hematocrit aif correction is moved to each model implementation.

## [v0.0.6] - 2026-04-08
* Default optimization method is curve_fit.

## [v0.0.5] - 2026-04-07
* Do not normalize tissue function, only AIF.

## [v0.0.4] - 2026-03-24
* Added Sourbron filtration model.
 
## [v0.0.3] - 2026-03-19
* Let calling party determine timeline units.

## [v0.0.2] - 2026-03-04
* Working release

## [v0.0.1] - 2025-12-18
* Initial release

