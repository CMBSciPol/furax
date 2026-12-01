# Changelog

All notable changes to Furax will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `StokesLandscape.quat2stencil`: the stencil a sample looking along a quaternion reads (#518)
- `SolverConfig.stabilise_every` sets how often the mapmaker recomputes the CG residual, every 50 steps by default instead of 10 (#TBD)
- `furax-so-map` records the state of the run in `status.json`, and writes the mapmaking config and provenance at the start (#402)
- `MapMakingResults.remove` deletes the files that `MapMakingResults.save` writes (#402)
- `CGResult.relative_residual`: the final residual norm over the initial one (#402)
- `cg` and `CGSolver` take `checkpoint_every` and `checkpoint_callback`, to save the iterate every few steps (#403)
- `SolverConfig.checkpoint_every`, when set to a positive value, saves CG checkpoints; `MultiObservationMapMaker.run(resume=True)` can resume from them (#405)
- `furax-so-map --resume` can resume an unfinished solve from a checkpoint (#405)
- `furax-so-map` refuses an output directory in use by a run that is still going (#405)
- `HealpixConfig` accepts `ordering='nest'`; it cannot be combined with bilinear pointing (#431)
- `MapMakingConfig.fft_friendly_sample_count` pads the sample count of the observations up to a length with fast FFTs (#470)
- `furax-so-map` and `furax-so-cache` take the default of `--loglevel` from the `LOGLEVEL` variable (#430)
- `furax-so-map` and `furax-so-cache fill` select observations with an obsdb query (`--query`, `--tag`) and leave out those of `--exclude-obsids-file`; it writes the ids it selects to `obsids.txt` (#562)
- `furax.tree.size`: the number of elements of a pytree (#432)
- `furax.tree.ravel` and `furax.tree.unravel` take `trailing_ndim`, the number of trailing axes kept (#468)
- `ZeroOperator`, the all-zero map: `0 * op` and compositions with one return it, reduced sums drop it (#457)
- The ensemble engine in `furax.core`: `map_reduce` evaluates one computation over the members of an `Ensemble` (`ListEnsemble`, `StackedEnsemble` or `HostEnsemble`) with summed or strided outputs, `'auto'` inferring the output strides; `Policy` and `Policy.from_budget` set the batching and device sharding; `lift` applies a function member-wise over ensembles (#399)
- `AdditionOperator`, `BlockRowOperator`, `BlockColumnOperator` and `BlockDiagonalOperator` accept an `Ensemble` of operators as their container, evaluated through the engine with the ensemble's policy, and the block composition rules combine ensembles member-wise (#400)
- `Ensemble.zip` pairs the members with their slices of a stacked pytree (#444)
- `StackedEnsemble` takes `axes`, the member axis of each leaf, leading by default: the engine slices, batches and shards each leaf along its own axis, without transposition (#452)
- `Ensemble.zip` takes `axes`, the member axis of each leaf of the zipped input (#453)
- `map_reduce` takes `out_axes`, the placement of the member axis of each stacked output (#453)
- `BlockRowOperator`, `BlockColumnOperator` and `BlockDiagonalOperator` take `axes`, the member axis of their stacked inputs and outputs over an ensemble (#454)
- `furax-so-map` and `furax-so-cache` now accept several wafers with `--wafer ws0 ws1`; `furax-so-map` joins them into one observation by default unless `--no-join-wafers` is passed (#449)
- User guide page "Distributing work": pytrees of operators versus ensembles, with an end-to-end example reading observations from disk (#459)
- `LowRankFourierOperator`: a diagonal plus low-rank matrix across channels in each frequency bin, with its inverse from the Woodbury identity (#465)
- `Stencil.voided`: the stencil reading no pixel for the given samples (#425)
- Ensemble members can be grouped in segments of varying length through an `owner` index: `StackedEnsemble` leaves of stride `'segment'` hold one entry per segment, and `map_reduce` keeps outputs per segment with `'segment'` and `'segment_sum'` (#445)
- `GapsConfig.max_flagged_fraction` drops the detectors with more of their samples flagged, counted and marked in the `over_flagged` columns of the observations and detectors tables (#479)
- `GapTreatment.EXPLICIT` models each gap by a B-spline of degree up to 3 on intervals of `ExplicitGapsConfig.resolution` seconds, whose amplitudes are solved for with the map; a detector needing more amplitudes than its bucket's budget is dropped and counted in the `over_gap_budget` columns (#480)
- `furax.math.bspline.cardinal_bspline` evaluates the cardinal B-splines of degree 0 to 3 (#480)
- `ObservationProbe.good_ranges` reports the good ranges of the samples of an observation before it is read, from which the mapmaker sizes the amplitudes of the explicit gaps under `ExplicitGapsConfig.probe`; `LazyPreprocSOTODLibObservation` reads them from the preprocessing metadata (#481)
- `StackedEnsemble.by_segment` views an ensemble grouped in segments as one member per segment (#507)
- `LowRankFourierOperator` takes modes shared by all frequency bins (#528)
- The Furax logo, in the README and on the documentation home page (#542)
- `furax.tree.partition` and `furax.tree.combine` split a pytree by a predicate on its leaves and merge the parts back; `furax.tree.is_array` tests for a JAX or NumPy array (#519)
- `NoiseModel.draw` draws a noise realization, and `draw_stationary` a stationary one from any PSD (#531)
- `NoiseModel.net` and `NoiseModel.std` give the NET and the standard deviation per sample of each channel (#531)
- `WhiteNoiseModel.from_net`, `WhiteNoiseModel.from_std` and `OneOverFNoiseModel.from_net` build a model from its NET or its standard deviation per sample (#531)
- `toeplitz_inverse_covariance` builds the banded Toeplitz inverse covariance of any noise model from its PSD (#531)
- `SymmetricBandToeplitzOperator.banded_inverse` approximates the inverse of the operator with the same band (#531)
- `interpolate_gaps` replaces the flagged samples of a TOD by linear interpolation (#558)
- `fill_gaps_pca` fills the flagged samples of a TOD with the modes common to the detectors (#547)
- `periodogram` estimates the PSD of a time series from consecutive differences, with padding known only at runtime (#533)
- `window_valid_fraction`: the share of the white noise left in a periodogram estimate, assuming gaps were filled without noise (#533)
- `bin_periodogram` averages a periodogram in bins one frequency resolution wide, then 1% wide (#533)
- `NoiseFitConfig.fill` (`'linear'` or `'pca'`) selects how the mapmaker fills the flagged samples before PSD estimation (#533)
- `Ensemble.zip` takes `strides`, to hand a leaf whole to every member, one entry per s members, or one per segment (#524)
- `HostEnsemble.zip` pairs the members read from the host with arrays the devices hold (#524)
- The strides and member axes of an ensemble may be given as a prefix of the pytree they describe, one value for a whole subtree (#524)
- `AssemblyOperator` assembles the members of an ensemble, each acting on its own parts of the vectors, set per leaf by `in_strides` and `out_strides`; `RaggedAssemblyOperator` assembles a list of operators of different shapes (#525)
- `DeferredOperator(build, *members)`, the operator `build(*members)` built when applied: lifted over a `StackedEnsemble`, it keeps the ensemble's arrays at their strides (#499)
- `reduce` fuses `AssemblyOperator`s over the same ensemble into one sweep over the members: composed through vectors of one entry per member, or summed while reading the same input or writing the same output (#529)
- `PointingOperator.with_landscape` reads the same samples from the map of another landscape, through `AbstractSampler.with_landscape` (#505)
- `LowRankNoiseModel`, the noise covariance $D_b + V G_b V^\dagger$ in frequency bins across the detectors of an observation, and `WeightingMode.LOW_RANK`, which weights the mapmaker with it, its modes marginalized over each observation (#TBD)
- `BinnedNoiseModel`, the decoupled term of a `LowRankNoiseModel`; their exact operators `fourier_covariance` and `fourier_inverse_covariance`, and `low_rank_modes` and `modes_core` (#TBD)
- `MapMakingConfig.diagnostics` reports the residual χ² of each detector and observation, per frequency band, and the residual map (#TBD)
- Building blocks of the mapmaker on one observation, in `furax.mapmaking`: `ObservationData.read`, `model_fields`, `noise_fit_input`, `fit_noise`, `observation_tile`, `residual_components` and `observation_statistics`; `MapMakingRun.tile_unknowns` gives what a run solved for, as the tile of an observation reads it (#TBD)
- `LowRankNoiseModel.summary`: the modes and powers of a low-rank noise model in each frequency bin (#TBD)
- `furax.mapmaking.templates.field`: polarization fields over the focal plane; `polarization_field` gives the field of fitted amplitudes (#TBD)
- `T2PConfig.hwpss_4f`: a T2P leakage of each wafer that follows the 4f HWP-synchronous signal of its detectors, from the sotodlib preprocessing record `SotodlibConfig.hwpss_stats` (`ReaderField.HWPSS_4F`) (#TBD)

### Changed

- **Breaking:** the focal-plane field of `T2PConfig` and `CommonModeConfig` is a nested `FieldConfig`, `field`, shared by both; Q and U leakage amplitudes fitted separately (`joint_qu: false`) are now those of the field itself (#TBD)
  - `zernike_order: n` → `field: {kind: zernike, order: n, uniform: true}`
  - `quadrupole_order: n` → `field: {kind: quadrupole, order: n, uniform: true}` (the uniform term is no longer tied to `shifted_axis`)
  - `polynomial_order: n` → `field: {kind: polynomial, order: n, uniform: false}`
  - `decentred` → `field.shifted_axis`
  - `uniform`, `joint_qu`, `zernike_radius`/`radius` → `field.uniform`, `field.joint_qu`, `field.radius`
  - `t2p_field_functions` → `field_functions`, of a `FieldConfig`
  - `winding_couplings`, `polynomial_couplings`, `zernike_couplings` and `winding_fields` are removed: `polarization_field_couplings` of `field_functions` gives the same couplings
  - `polarization_field_couplings` moves to `furax.mapmaking.templates.field` and takes the complex weights wₖ = e²ⁱᵞ Fₖ and the streams; `winding_exponents` is removed
- Furax excludes `jax` 0.12.0 to 0.12.1, whose XLA:CPU runs the batch loops of `PointingOperator` on a single thread (#517)
- `LocalStokesLandscape` maps global pixels to its own in constant time, and is a pytree (#518)
- **Breaking:** `MultiObservationMapMaker` takes only the configuration: `run` and `make_maps` take the observations, and `prepare` returns their `MapMakingRun`, so one mapmaker maps successive datasets (#491)
- `op @ IdentityOperator(...)` returns `op` instead of a composition (#458)
- `StackedEnsemble.shard` places an array that several leaves hold once, and `Policy.from_budget` counts it once (#496)
- `map_reduce`, `size_per_device` and `Policy.from_budget` read the mesh of a laid-out ensemble from the shardings of its leaves, falling back to the ambient mesh (#441)
- `furax-so-map` refuses an output directory that holds the output of an earlier run, unless given `--overwrite`, which deletes that output first (#402)
- `furax-so-map` logs to `furax-so-map.rank<N>.log` in the output directory by default (#402)
- The multi-observation mapmaker logs a warning when the CG solve does not converge (#402)
- `MapMakingConfig` checks the Pomme and template constraints when constructed, instead of `MultiObservationMapMaker` (#402)
- Pomme requires `landscape.stokes='QU'`, instead of mapping Q and U of an IQU landscape (#402)
- `MapMakingResults.provenance` is removed; `MultiObservationMapMaker.run` writes `provenance.json` itself, and `out_dir` is required (#402)
- `provenance.json` no longer holds the start and end times of the run; they are recorded in `status.json` for SO mapmaking runs (#402)
- **Breaking:** `MapMakingConfig.method`, `Methods` and `MapMakingConfig.for_method` are removed; set `MapMakingConfig.pomme_tau` to enable Pomme (#427)
- **Breaking:** the single-observation mapmakers `MapMaker`, `BinnedMapMaker`, `MLMapmaker` and `PommeMapMaker`, the `furax-so-atomic-map` command and `furax.interfaces.sotodlib.mapmaker_multi` are removed; use `MultiObservationMapMaker` or `furax-so-map` (#427)
- **Breaking:** `MultiObservationMapMaker` no longer takes `logger`, `furax.mapmaking.logger` is removed and the library no longer reads `LOGLEVEL`: furax logs through the `furax.*` loggers, which the application configures (#430)
- **Breaking:** `TemplatesConfig.azimuth_synchronous` replaces `scan_synchronous` and `binned_azimuth_synchronous`, with `bins` or the new cubic B-spline `n_knots` and an optional `split_scans`; the Legendre basis is removed (#467)
- `furax-so-map` logs the excluded observations as a warning with their reasons, and adds one line per observation read, the start of each solve and a progress line every 10 CG steps (#432)
- `furax-so-map` shows the messages below WARNING of process 0 only on the console, and its log files also hold the messages logged before they were created (#432)
- The multi-observation mapmaker's pass over the data runs on the ensemble engine: a `HostEnsemble` of each bucket's slots replaces the hand-rolled accumulation loop (#401)
- The multi-observation mapmaker's left-hand side runs on the ensemble engine (#414)
- `LazyPreprocSOTODLibObservation` now caches each preprocessing group in a file of its own, shared by runs that select or join the wafers differently (#450)
- `furax-so-map` and `furax-so-cache` select every wafer by default, instead of `ws0`; `--wafer` selects a subset, and the value `all` is removed (#449)
- Documentation: the navigation is pinned in the left sidebar, and the user-guide URLs use dashes, e.g. `user-guide/getting-started/` (#460)
- The user-guide pages with code are notebooks, executed by the test suite and the documentation build (#461)
- `HostEnsemble.read` returns member i as a pytree with the structure of the template, checked against it, instead of a tuple of its per-member leaves (#462)
- `WindowedBasis` expands its amplitudes one window slot at a time, for a lower peak memory (#466)
- `WindowedBasis` transposes one window slot at a time, for faster conjugate gradient steps (#473)
- **Breaking:** implicit templates need a diagonal weighting: `MapMakingConfig` rejects them with the Toeplitz mode, where the templates must be `explicit` and their Gram is taken under the white weight; `template_gram` loses `bandwidth`, `streams_coupled` and `method` (#472)
- **Breaking:** a pixel index of -1 reads no pixel: `PointingOperator` gathers zero for it and skips it when binning, and a resolved `Stencil` keeps -1 for a neighbour outside the map instead of pixel 0 (#425)
- **Breaking:** `LocalStokesLandscape` maps pixels outside its subset to -1: its maps have `nlocal` pixels, and `sink`, `with_sink` and `drop_sink` are removed (#425)
- **Breaking:** the reader pads boresight and detector quaternions with zero quaternions, which `QuaternionSampler` reads as samples without pointing (#425)
- `MultiObservationMapMaker` splits each observation into tiles of `detector_tile_size` detectors spread over the devices, and buckets the observations by length only (#447)
- **Breaking:** `MapMakingConfig.detector_batch_size` is renamed `detector_tile_size` (#447)
- **Breaking:** `furax.mapmaking.layout` replaces `Bucket`, `SlotLayout`, `SlotPlacement`, `partition_padded`, `padded_volume` and `unpadded_volume` with `TileBucket`, `TileLayout`, `TilePlacement` and `partition_tiles` (#447)
- `LazyPreprocSOTODLibObservation.probe_shape` counts the detectors left by the cuts, from the preprocessing metadata, instead of those before them (#474)
- **Breaking:** `AbstractLazyObservation.probe_shape` is replaced by `probe`, which returns an `ObservationProbe`: the buffer shape and, on request, the sample rate and the good ranges (#481)
- **Breaking:** the nested gap weight applies its inner inverse by Chebyshev iteration, linear at any step count, instead of CG, and never falls back to the inner mask: `NestedConfig` loses `max_flag_fraction`, `rtol` and `atol` (#475)
  - `NestedConfig.precondition` is removed: the solve is preconditioned by the white-noise level
- **Breaking:** `furax.obs.sampling` is merged into `furax.obs.pointing` (#508)
- **Breaking:** `furax.math.coords` is moved to `furax.obs.coords` (#509)
- **Breaking:** the classes `IsoAngles`, `LonLatAngles`, `AzElAngles` and `XiEtaAngles` are replaced by functions; the last angle (`psi` or `gamma`) defaults to zero, and the inverse returns a tuple (#509)
  - `IsoAngles(theta, phi, psi).to_quaternion()` → `iso_to_quat(theta, phi, psi)`, `IsoAngles.from_quaternion(q)` → `quat_to_iso(q)`
  - likewise `lonlat_to_quat` / `quat_to_lonlat`, `azel_to_quat` / `quat_to_azel`, `xieta_to_quat` / `quat_to_xieta`
- **Breaking:** quaternions are named after their frames, `q_<parent>_<child>`: `QuaternionSampler.qbore` is renamed `q_sky_bore`, `ScreenSampler.qbore` `q_hor_bore`, and `qdet` `q_bore_det` in both (#512)
- **Breaking:** the pointing inputs follow the same frame names (#512):
  - `ReaderField.BORESIGHT_QUATERNIONS` (`'boresight_quaternions'`) → `ReaderField.Q_SKY_BORE` (`'q_sky_bore'`), `DETECTOR_QUATERNIONS` (`'detector_quaternions'`) → `Q_BORE_DET` (`'q_bore_det'`)
  - `get_boresight_quaternions()` → `get_q_sky_bore()`, `get_detector_quaternions()` → `get_q_bore_det()` on every observation interface
  - the `boresight_quaternions` / `detector_quaternions` arguments of `PointingOperator.create` and `build_acquisition_operator` → `q_sky_bore` / `q_bore_det`, and of `ScreenSampler.from_wind` → `q_hor_bore` / `q_bore_det`
- `AdditionOperator.as_matrix()` over an `Ensemble` traces the member once, whatever the ensemble size (#502)
- `lift` keeps the arrays `f` passes through, `'segment'` and strided leaves included, also beside arrays it computes, and shares an array computed only from shared leaves, instead of copying them to every member (#500)
- **Breaking:** `GapsConfig.treatment` is `explicit` by default instead of `fill`, and the explicit treatment no longer requires `GapsConfig.max_flagged_fraction` (#550)
- **Breaking:** `GapTreatment.INNER_MASK` (`inner_mask`) is renamed `GapTreatment.MASK` (`mask`) (#550)
- **Breaking:** the noise model API is renamed (#531):
  - `AtmosphericNoiseModel` → `OneOverFNoiseModel`
  - `NoiseModel.inverse_operator` → `toeplitz_inverse_covariance(model, ...)` and `operator` → its `banded_inverse`, or `inverse_covariance` and `covariance` on `WhiteNoiseModel`; all take the `sample_rate` of the TOD
  - `NoiseModel.to_white_noise_model` → `white`
  - `fit_psd_model`, `fit_white_noise_model` and `fit_atmospheric_psd_model` → `WhiteNoiseModel.fit` and `OneOverFNoiseModel.fit`
  - `NoiseModel.to_operator_fourier`, `to_array`, `l2_loss`, `log_psd` and `n_detectors` are removed
  - `apodization_window` moves to `furax.mapmaking.noise.toeplitz`
- **Breaking:** `gap_fill` and `generate_noise_realization` no longer need the sample rate (#552)
- **Breaking:** `gap_fill` is renamed `fill_gaps_constrained` (#558)
- `fill_gaps_constrained` also takes a boolean mask, and by default preconditions its solve with the inverse of the diagonal of the inverse covariance (#558)
- **Breaking:** `OneOverFNoiseModel` takes a positive `alpha` and its PSD model is changed to $\sigma^2 (f^\alpha + f_k^\alpha) / (f^\alpha + f_0^\alpha)$; it also fits `f0`, `alpha` below 6, and `fk` below the Nyquist frequency (#533)
- **Breaking:** the noise fit estimates the PSD with `periodogram` instead of Welch segments: `padding_aware_welch` and `NoiseFitConfig.nperseg` are removed, and `WhiteNoiseModel.fit` and `OneOverFNoiseModel.fit` take the frequencies, PSD and mask of `periodogram` and the `valid_fraction` of its gaps filled without noise (#533)
- `NoiseFitConfig.max_iter` defaults to 1000 instead of 100 (#533)
- The noise fit of the mapmaker leaves out the frequencies above the low-pass cutoff of the TOD, which SO data read from their preprocessing (`AbstractObservation.get_frequency_cutoff`) (#563)
- `NoiseFitConfig.high_freq_nyquist` defaults to `None`: the white band of the noise fit is the top octave of the frequencies it fits, instead of the frequencies above 2% of Nyquist (#563)
- `interpolate_gaps` and `fill_gaps_pca` take the sample rate, and average the valid samples within 0.1 s of each edge of a gap instead of 32 samples (#565)
- `furax.tree.normal_like` and `uniform_like` of a structure with an explicit sharding raise when no mesh is set, instead of ignoring the sharding (#569)
- `WeightOperator.weight` is renamed `ninv`, as in `NestedWeightOperator` (#505)

### Removed

- **Breaking:** the `fill` gap treatment, `GapTreatment.FILL`, with `GapsConfig.fill_options` and `GapFillingConfig`: use `explicit`, the default (#555)

### Fixed

- `LowRankFourierOperator` with `batch_size=1` no longer holds a second copy of its input on jaxlib 0.11 (#517)
- `PointingOperator` splits the samples into batches of equal sizes, instead of computing again most of a last batch that overlapped the one before (#515)
- Pomme with a template that the offsets absorb, such as a constant, no longer gives NaN maps (#422)
- `furax-so-map` logs now include the messages of `furax.mapmaking.noise`, `furax.mapmaking.results` and `furax.interfaces.sotodlib.observation` (#430)
- `furax-so-*` commands no longer initialise MPI by default when mpi4py is installed (#433)
- `StackedEnsemble` keeps its strides through tree transformations that replace the arrays with placeholders, such as `eqx.partition` and `jax.eval_shape` (#443)
- `.I()` accepts an explicit `preconditioner=None` with a lineax solver (#443)
- User-guide examples broken by the single-array `Stokes` containers and other API changes (#461)
- `ListEnsemble` rejects members that differ by a non-array leaf, which it used to take from the first member for all of them, or by the shape or dtype of an array leaf (#463)
- `map_reduce` over a `ListEnsemble` accepts members holding 0-d arrays (#463)
- Padded samples are no longer binned onto one pixel, which serialized the GPU scatter in proportion to the padding (#425)
- `MultiObservationMapMaker` builds the weight of each detector tile once, with its final mask, instead of building it again to gate out padding tiles and failed observations (#477)
- The strides and axes of `StackedEnsemble`, `HostEnsemble` and `Ensemble.zip` can follow a pytree holding `None`, and `lift` accepts functions whose output holds `None` (#486)
- `xieta_to_quat`, formerly `XiEtaAngles.to_quaternion`, has finite derivatives at the boresight (#509)
- `AdditionOperator.as_matrix()` over an `Ensemble` leaves out the padded members, and accepts a sharded ensemble (#502)
- `as_matrix()` of `BlockRowOperator`, `BlockColumnOperator` and `BlockDiagonalOperator` over an `Ensemble` whose members take or return a pytree with several leaves no longer permutes the columns or rows (#495)
- `as_matrix()` of `BlockRowOperator` over an `Ensemble` leaves out the padded members, and the block composites accept a sharded ensemble (#495)
- `lift` accepts a sharded `StackedEnsemble` (#500)
- The gap filling of a demodulated TOD draws independent noise for each stream (#548)
- The noise operators read `sigma` as the square root of the one-sided PSD, as the fits return it, instead of a standard deviation per sample (#531)
- `MaskOperator.from_boolean_mask` broadcasts a mask whose last axis has size 1, instead of masking all but the first sample (#557)
- `furax.linalg.eigvalsh` returns correct eigenvalues for 2×2 and 3×3 matrices with very large or very small entries (#560)
- The last function of `spline_basis`, and the last amplitude of the spline templates, is no longer always zero (#568)

## [0.17.2] - 2026-10-30

### Changed

- `AdditionOperator` with `sequential=True` and `BlockRowOperator` apply operands sharing a static signature through a single traced body, one operand at a time, so compiling a sum of N structurally identical terms no longer scales linearly with N (#315)

### Fixed

- `CGResult.residuals` records the residual after the last step of a solve that runs out of steps, and so does `solver_stats.json` (#404)
- `template_gram` assembles the Gram of common amplitudes under a marginalized weight dense, inverted exactly, up to `max_dense` amplitudes, so that CG no longer stalls on heavily masked observations (#393)
- `factor` preconditions the border of a two-level common block, such as the T2P field next to the common mode, under the marginalized weight (#393)

## [0.17.1] - 2026-10-28

This release brings a cache to facilitate repeated mapping of the same SO observations, through `furax-so-cache`.
It also fixes a packaging bug where `so_mapmaking` wasn't part of the wheel.

### Added

- `LazyPreprocSOTODLibObservation` takes `cache_dir` (`furax-so-map --cache-dir`): an on-disk cache of preprocessed observations, shared by runs with the same preprocessing (#395)
- `furax-so-cache` to manage the observation cache; `LazyPreprocSOTODLibObservation.cache_path` (#396)
- User guide page "Mapping SO Observations" (#396)

### Removed

- **Breaking:** the deprecated `furax-so-prepare` command; use `furax-so-map --cache-dir` (#395)

### Fixed

- The wheel now ships `so_mapmaking` (imported by `furax-so-*` scripts) (#394)
- Importing `furax` no longer starts the JAX backend (#397)
- `furax-so-map` deduplicates observations (#398)
- Configs staged by `furax-so-stage` share the observation cache of their source configs (#396)

## [0.17.0] - 2026-10-26

The normal system of multi-observation map-making is evaluated per observation, a detector batch at a time, which replaces the streaming operators; common templates overlapping implicit ones are preconditioned under the marginalized weight. The per-interval polynomial template gives way to the spline drift, and the T2P and ground templates are always solved for with the map (#385, #389, #391).

### Added

- `furax.tree.ravel` and `unravel`: the leaves of a pytree flattened past their leading batch axes into one vector per batch element, and back (#388)
- `DensePseudoInverseOperator`, the pseudo-inverse of symmetric positive semi-definite dense matrices, or with `clamp` a positive definite approximate inverse (#388)
- `probe_bordered_banded` takes `n_colors`, to spread its probes further apart, and `all_extras`, to return the other outputs of every probe (#388)
- `MarginalizedWeightOperator`, the weight with the amplitudes of some templates marginalized (#389)
- `Basis.block_lengths`: the shortest and longest blocks of a time-local basis, from which the band of its Gram follows, checked against its arrays when built (#389)
- `T2PConfig.quadrupole_order` and `decentred`: the T2P leakage can be fitted as the quadrupolar polarization field of axisymmetric optics, from `winding_couplings` (#385)
- `CommonModeConfig` (`templates.common_mode`): a polarization pattern common to the detectors over the focal plane, with a slow time dependence (#385)
- `polarization_field_couplings`: the Q/U couplings of any polarization field over the focal plane (#385)

### Changed

- **Breaking:** `ArrowheadCholeskyOperator`, `template_gram(coupled=...)` and `BlockGram.cross` are removed: `factor` always inverts the Gram block by block (#389)
- **Breaking:** `BlockGram.combine` is removed (#389)
- **Breaking:** `furax.mapmaking.streaming` (`StreamOperator`, `StreamLayout`) is removed (#391)
- **Breaking:** `Bucket.n_entries`, `Bucket.stream_layout` and `Bucket.sum_detector_batches` are removed, and `SlotLayout.to_observation_order` and `Bucket.merge_detector_batches` take per-batch values as `(slot, batch, ...)` (#391)
- **Breaking:** the per-interval polynomial template is removed: `PolynomialConfig` (`templates.polynomial`), `polynomial_templates` and `scan_polynomial_basis`; use `SplineDriftConfig` (#385)
- **Breaking:** `T2PConfig` and `GroundConfig` no longer have an `explicit` field: their templates are always solved for with the map (#385)
- The amplitudes the detectors have in common are preconditioned by their Gram under the weight with the implicit templates marginalized, so that CG converges when a common template overlaps implicit ones (#391)

## [0.16.0] - 2026-10-25

Templates are rebuilt around a single model: a `Template` is a time basis seen through a coupling, with one set of amplitudes per stream, per detector or per group of detectors, and the Gram of the templates is assembled from the structure of their bases instead of being probed. The [template model](template_model.md) page describes the design (#345, #346, #347, #348, #350).

### Added

- Pomme can be combined with templates in `MultiObservationMapMaker` (#257)
- `OffsetBasis`: one offset per interval of a fixed number of samples, the Pomme template returned by `PommeProjectionOperator.template` (#332)
- `furax-so-map --wafer all` maps all the wafers of an observation in `--band` as one observation, loaded by `SOTODLibObservation.from_preproc_groups` (#340)
- `TOD` and `TODFormat` in `furax.obs`: time-ordered data format conventions (normal/demodulated) in a single place (#342, #354)
- `BorderedBandedMatrix`, `probe_bordered_banded` and `ArrowheadCholeskyOperator` in `furax.linalg`: symmetric matrices with a block-banded core and a dense border, their recovery by probing, and an arrowhead Cholesky solve (#344)
- `Template` in `furax.mapmaking.templates`: a template as a time basis seen through a coupling, with amplitude sets per stream, detector or group of detectors (#345, #347)
- `furax.mapmaking.templates.gram`: `template_gram`, `BlockGram` and `factor`, the Gram of templates assembled by probing or from the structure of the bases, and its inverse (#346, #348)
- `build_templates` and the `*_templates` builders make the templates a `TemplatesConfig` enables, one per group of streams fitted alike (#347)
- `furax.math.zernike`: the Zernike polynomials on the unit disk (#352)
- `furax.math.legendre.legvander`: the pseudo-Vandermonde matrix of the Legendre polynomials (#353)
- `T2PConfig.zernike_order`, `zernike_radius` and `joint_qu`: the T2P leakage can be fitted as a polarization field over the focal plane, from `zernike_couplings`, also with detector batches (#355, #356)
- `TemplateFit`: the weighted least-squares fit of templates to a TOD (#358)
- `MapMakingConfig.injection` (`InjectionConfig`) scans a simulated sky into the data of a run, and `MapMakingResults.injected_map` holds the response of the run to it (#362)
- `MapMakingResults.observations`, `detectors` and `provenance`: what a multi-observation run read, its noise parameters and provenance; `solver_stats` gains the CG residuals (#366, #375)
- Templates can be fitted under a correlated (Toeplitz) weight, with `gaps.treatment=inner_mask` (#369)
- `SlotLayout.to_observation_order` accepts `detector_axis`, along which it first merges the detector batches of each slot (#374)
- `SlotPlacement` in `furax.mapmaking.layout`: the slots of a `SlotLayout` placed on the devices of the job (#377)
- `SplineDriftConfig` (`templates.spline_drift`): a drift template, a cubic B-spline of time over the observation, with a knot every `samples_per_knot` samples (#383)
- `SplineBasis`: a spline of time, one amplitude per knot, with a banded Gram (#386)

### Changed

- **Breaking:** `Basis` and its flavours move from `furax.mapmaking.templates` to `furax.mapmaking.templates.bases` (#334, #343)
- **Breaking:** `Basis.batch_shape` replaces `Basis.per_detector_stack`: a basis can hold a batch of bases of any shape, broadcast against the batch axes of the amplitudes and of the signal (#335)
- **Breaking:** `NoStructuredView` is removed: every basis provides a structured Gram (#337)
- **Breaking:** `ObservationReader` reads demodulated TODs when given `stokes`, and drops its `demodulated` argument (#342)
- **Breaking:** `furax.mapmaking.pomme` moves to `furax.mapmaking.templates.pomme` (#343)
- **Breaking:** `TemplateOperator` sums `Template`s; `StokesTemplateOperator`, `AbstractTemplateOperator`, `StokesLeg`, the `*_basis` builders and `furax.mapmaking.gram` (`gram_inverse`) are removed (#347)
- **Breaking:** `amplitudes.npz` holds one array per template, such as `polynomial` or `polynomial_qu`, with its stream and detector axes in front, instead of one entry per template and Stokes leg (#347)
- **Breaking:** `MapMakingResults.noise_fits` and `noise_fits.npy` are replaced by the noise parameter columns of `MapMakingResults.detectors` (#366)
- **Breaking:** `failed_observations.txt` and `mapped_observations.txt` are no longer written; which observations were mapped, and why the others failed, is in `observations.csv` (#366)
- **Breaking:** renames in `furax.mapmaking.layout` (#373):
  - `Bucket.n_real` → `n_observations`, `Bucket.n_pad` → `n_empty`
  - `Bucket.is_real` → `is_empty`, with the opposite meaning
  - `real_volume` → `unpadded_volume`
  - `Bucket.item_of_slot` is removed: slot `s` holds the `s`-th observation of the bucket
- **Breaking:** `AbstractReader.failed_indices` is removed; read failures are recorded in `AbstractReader.errors` only (#376)
- **Breaking:** `MultiObservationMapMaker.placement` replaces `mesh`, `sharding` and `distribute` (#377)
- T2P templates (`T2PConfig`) assemble their Gram from the basis structure instead of probing it one amplitude at a time, also when decimated (#335, #336)
- Spline HWP-synchronous templates (`SplineHWPSynchronousConfig`) need far less memory to assemble their Gram (#338)
- `SymmetricBandToeplitzOperator` acts on any pytree, block-diagonally over its leaves (#359)
- The `furax-so-*` commands no longer print sotodlib's INFO messages or metadata loader errors unless `--loglevel debug` (#364)

### Fixed

- Template ridge regularization is applied to the normal systems of explicit map-making (#264)
- Banded Cholesky solves with a single off-diagonal block no longer crash on GPU (#331)
- T2P templates with `fit_band` detrend the temperature before band-passing it, so the template no longer rings at the ends of the observation (#341)
- With `--wafer all`, an observation is no longer dropped when one of its wafer-band groups has no preprocessing record (#363)
- The noise fit leaves out the Welch segments that contain a flagged sample (#365)

## [0.15.5] - 2026-10-12

### Added

- `lanczos_eigh` and `lanczos_tr` accept a random `key` to draw the starting vector `v0`, which becomes optional (#321)
- `SotodlibConfig.downsample` downsamples every sotodlib observation after loading (#329)
- `tree.stack`, `tree.unstack` and `tree.stacked_*` functions for pytrees stacked along a leading axis (#325)
- `lanczos_tr` and `lanczos_tridiag` accept a `preconditioner` `M`, to compute eigenpairs of `M A` (#318)
- `SolverConfig.two_level` enables a two-level preconditioner in `MultiObservationMapMaker`; built by `make_two_level_preconditioner` (#319)
- `furax.linalg.cg` and `CGSolver` accept `differentiation`; `'unrolled'` differentiates through the CG iterations, as before (#328)

### Changed

- `lanczos_eigh` and `lanczos_tr` reject a Krylov size `m` larger than the operator size (#317)
- `furax.linalg.cg` differentiates the exact solution $A^{-1} b$ implicitly by default, so reverse mode works with any `loop_kind` (#328)

### Fixed

- `tree.normal_like` and `tree.uniform_like` keep the sharding of their input, like `tree.full_like` (#320)
- `lanczos_eigh` and `lanczos_tr` no longer return spurious zero eigenpairs when the Krylov subspace becomes invariant, e.g. for repeated eigenvalues (#317)
- `lanczos_eigh` and `lanczos_tr` accept vectors sharded over explicit mesh axes (#322)

## [0.15.4] - 2026-10-06

### Added

- `PolynomialConfig.legendre` and `ScanSynchronousConfig.legendre` accept orders per group of Stokes legs of demodulated data; legs left out have no template (#309)
- `furax.linalg.CGSolver`: solve operator inverses (`A.I(solver=...)`, `Config(solver=...)`) with `furax.linalg.cg` instead of lineax (#313)
- `furax.linalg.CGResult.converged`: whether the CG solve met its tolerance (#313)
- `MapMakingConfig.detector_batch_size` splits observations into batches of detectors (16 by default) to reduce peak memory usage (#308)
- `StreamOperator` constructors accept `group_size`, for data shared by consecutive slices; `StreamLayout` builds streams over such data (#308)
- `AbstractObservation.get_tods` and `get_demodulated_tods` accept `out`, an array to write the TOD into (#310)
- `AbstractReader.read_host` and `read_filler_host` read an item on the host, as numpy arrays (#312)

### Changed

- **Breaking:** `PolynomialConfig.legendre_qu` is removed; give `legendre` per Stokes leg instead (#309)
- **Breaking:** `StreamOperator.n_lead` and the `n_lead` argument of its constructors are renamed `slice_count` (#308)
- `TemplatesConfig.gram_batch_size` defaults to 4 instead of 32 (#308)
- `MultiObservationMapMaker` always reads the TOD in float32 (#310)
- `get_tods` and `get_demodulated_tods` return the TOD in its stored precision (#310)
- Stokes I is no longer required in `landscape.stokes` when T2P template is active (only Q and U are) (#314)

## [0.15.3] - 2026-10-02

### Added

- `furax.__version__` (#307)

### Fixed

- Subclasses of `CMBOperator`, `DustOperator` and `SynchrotronOperator` that only override `sed` keep the parent constructor (#306)

## [0.15.2] - 2026-10-02

### Added

- `BroadcastDiagonalOperator` accepts `insert_axes`, to broadcast the input along new axes inserted between existing ones (#302)

### Changed

- `MixingMatrixOperator` is renamed `mixing_matrix`; the old name is deprecated (#305)
- `DenseBlockDiagonalOperator.T` supports any subscripts whose input axes appear in the blocks or the output (#297)
- `PointingOperator` with a beam lowers its default `batch_samples` so that a batch reads at most $2^{25}$ pixels (#299)

### Fixed

- `AbstractSEDOperator` derives from `BroadcastDiagonalOperator` and precomputes its SED again, as before #165 (#303)
- `SynchrotronOperator` applies `running` and `nu_pivot`, which were ignored (#303)
- Docstring rendering of `lanczos_eigh` and `lanczos_tr` in API docs (#295)
- `Stokes` component access (`.i`, `.q`, `.u`, `.v`) raises when the leading axis does not match the Stokes type, instead of returning the wrong component (#298)

## [0.15.1] - 2026-09-30

### Added

- `StokesTemplateOperator` uses groups of legs (e.g. `'qu'`), storing identical bases only once per group (#286)
- `BorderedBandedCholeskyOperator`: inverse of a block-banded matrix with a dense border (#289)
- `DiscretizedBeam.from_directions` builds a beam from node directions in the frame of a beam map, and `DiscretizedBeam.load` reads one from a `.npz` file (#291)
- Python 3.14 support (#293)

### Changed

- Faster `KroneckerBasis` expand and project for bases shared across detectors (#283)
- **Breaking:** `SegmentedBasis.segment` and `WindowedBasis.offset` must be non-decreasing; projection on bases shared across detectors is faster (#285)
- Template Gram inverses are factored per Stokes leg, using a third of the memory for IQU (#287)
- Faster template expansion when several dense templates (`TensorBasis`, `KroneckerBasis`) are enabled (#288)
- Several templates on one stream keep the band structure of their largest time-local template (polynomial, spline) instead of a dense block, and `cross_gram` no longer builds per-sample outer products (#289)
- Faster `banded_cholesky_solve` and `banded_cholesky` on GPU, and for block-diagonal matrices (#290)
- `apischema` replaced by `typedload` for mapmaking config (de)serialization (#294)

### Fixed

- Template and `BandedCholeskyOperator` matmuls use full float32 precision on GPU (#282)
- The Gram inverse of several templates is no longer NaN when some amplitude is seen by no weighted sample (#289)
- `pip install furax` and `uv add furax` work again: `0.14.0` and `0.15.0` required an unreleased `s2fft`

## [0.15.0] - 2026-09-29

The pointing architecture has been overhauled. A `PointingOperator` now holds a _sampler_ (`AbstractSampler`), which owns the entire pointing logic (line-of-sight computation and sampling of the pixels). The sampler's _kernel_ (`SamplingKernel`) handles the actual sampling logic: nearest-neighbour or bilinear, beam, etc. On-the-fly pointing is also faster on HEALPix and CAR maps; on a GPU, bilinear pointing on a CAR map runs about 3 times faster whilst using a fraction of the memory (#274, #277).

### Added

- `PointingOperator.create` takes a `beam`, a `DiscretizedBeam` (#265, #278)
- `PointingOperator.rotated`; `QURotationOperator @ PointingOperator` reduces to a `PointingOperator` (#271)
- `PointingOperator.create(frame='sky')` and the `PolarizationFrame` type (#272)
- Support for NESTED ordering of `HealpixLandscape` (nearest neighbour pointing only) (#276)
- `Stokes.astype` (#279)

### Changed

- **Breaking:** `PointingOperator` holds a sampler instead of its pointing, interpolation and offset fields; `PointingOperator.from_sampler` takes a user-built `AbstractSampler` (#266, #267)
- **Breaking:** `AtmospherePointingOperator` is replaced by `ScreenSampler` (#267)
- **Breaking:** `LocalStokesLandscape.from_sampling` is renamed `from_sampler` and takes an `AbstractSampler`; `interpolate` and `StokesLandscape.get_coverage` are removed (#269)
- **Breaking:** `XSamplingOperator` and `PointingOperator.as_expanded_operator` are replaced by `PointingOperator.precomputed` (#270)
- **Breaking:** `PointingOperator` batches by number of samples, `batch_samples`, instead of detectors, `batch_size`; `PointingConfig.batch_size` and the `pointing_batch_size` argument of `build_acquisition_operator` are renamed likewise (#277)
- **Breaking:** the `to_*_angles` and `from_*_angles` functions of `furax.math.coords` are replaced by the classes `IsoAngles`, `LonLatAngles`, `AzElAngles` and `XiEtaAngles` (#273)
- **Breaking:** `to_gamma_angles` and `to_polarization_angle(_cos_sin)` are renamed `gamma_angle` and `polarization_angle(_cos_sin)` (#273)
- **Breaking:** `SkyPositions` is replaced by `ZSPhi` in `furax.math.coords`, its field `sth` renamed `s` (#273)
- **Breaking:** `spin2_cos_sin` and `spin2_cos_sin_zs` return a `Spin2Rotation` (#273)
- Faster on-the-fly pointing on HEALPix and CAR maps; the transpose holds one map less in memory (#274)
- jax-healpy 0.8 is the minimum version (#274)
- Make internal classes from `furax.obs.pointing` and `furax.mapmaking.streaming` private (#280)
- Generate API reference from the source tree (#280)

### Fixed

- `polarization_angle` and `gamma_angle` take longitude 0 at the poles (#273)
- `transported_scatter` stays adjoint to `transported_gather` when stencil weights differ between Stokes components (#265)

## [0.14.0] - 2026-09-15

Significant changes to the pointing interpolation logic (#204) are summarised below. For more details and backstory, users are invited to read the pull request body as well as the new/updated API pages.

### Added

- `furax.obs.stencil` module: a stencil carries pixel indices and weights for interpolation (#204)
- `furax.obs.spin2` module: parallel transport of Q and U across a stencil (#204)
- `StokesLandscape.world2stencil`, the one interpolation entrypoint; `world2interp` now derives from it (#204)
- `StokesLandscape.has_spin2`, true for a map holding the Q and U pair (#204)
- `StokesLandscape.raveled_structure`, the map structure with its spatial axes raveled into a single pixel axis (#261)
- `CARLandscape.pixel2world`, `AstropyWCSLandscape.pixel2world` and `HorizonLandscape.pixel2world`, inverting their `world2pixel` (#204)
- API reference pages for `furax.obs.spin2` and `furax.obs.stencil` (#204)

### Changed

- **Breaking:** sampling a polarised map now carries each pixel's Q and U into the frame of the direction sampled at, so `PointingOperator` and `XSamplingOperator` return different values on both the nearest-neighbour and the bilinear path. The previous behaviour was source of E-to-B leakage. Intensity-only pointing is unaffected (#204)
- **Breaking:** `StokesLandscape.world2interp` now returns index 0 with weight 0 (instead of index -1 with raw weight) for a neighbour outside the map, with the remaining weights normalised so they add up to one (#204)
- **Breaking:** removed `StokesLandscape.pixel2interp` and `WCSLandscape.pixel2interp`; a landscape defines its interpolation by overriding `world2stencil` (#204)
- **Breaking:** `XSamplingOperator` interpolates bilinearly only; `create` no longer accepts `interpolate` (#261)

### Fixed

- A nearest-neighbour sample that falls outside the map now contributes nothing, instead of reading and writing the last pixel (#204, #261)

## [0.13.0] - 2026-09-11

### Added

- `BlockSelectOperator`: extract one block of a block-structured input, and embed a single-block operator into the whole through its transpose (#237)
- `MapMakingConfig.max_buckets`: largest allowed number of buckets for grouping observation by shape (#236)
- API reference page for `furax.mapmaking.layout` (#236)
- `furax.mapmaking.pomme` module and API reference page (moved from `furax.mapmaking.templates`) (#255)
- Honour `PolynomialConfig.legendre.min_order` in polynomial template (#256)
- `AdditionOperator` now takes a `sequential` flag (disabled by default), which applies the operands one at a time to reduce peak memory (#259)

### Changed

- Group mapmaker observations into buckets of similar buffer shape to reduce padding overhead (#236)
- Migrate quaternion operations to `fastquat` (#247)
- **Breaking:** `Stokes.from_stokes` takes lowercase keywords (`i=`, `q=`, `u=`, `v=`) and no longer accepts uppercase ones (#250)
- Type checking moved from mypy to ty (#250)
- **Breaking:** `MapMakingConfig.atop_tau` renamed to `pomme_tau` (#251)

### Removed

- `StreamOperator` no longer rejects shared inputs sharded over the stream axis (#236)

### Fixed

- The fitted noise PSD no longer averages in Welch windows that fall in an observation's padded tail (#239)
- The Welch segment is clipped to the shortest observation, so the noise fit never sees a padded sample (#236)
- Aligned `Stokes.from_stokes` keyword handling with its declared overloads (#250)
- Pomme in `MultiObservationMapMaker` now widens the scanning mask to whole intervals too (#254)

## [0.12.1] - 2026-09-03

### Added

- `StreamOperator.block_row`/`block_column`: fuse several streams into one, evaluating a joint system in a single pass over the data (#190)
- API reference page for `furax.mapmaking.streaming` (#190)
- API reference page for `furax.mapmaking.templates` (#214)
- `AbstractLinearOperator.profile()` and a new `furax.profiling` module for estimated cost analysis (#193)
- `furax.mapmaking.templates.Basis.per_detector_stack()` to stack per-detector templates into a single basis (#214)
- Mapmaking config entry for T-to-P leakage deprojection (#214)
- `furax.mapmaking.gram` module with Gram machinery for template deprojection (#215)
- Multi-observation template mapmaking capabilities (#125)

### Changed

- **Breaking:** the four stream operator classes collapse into a single `StreamOperator` (#190):
  - `StreamDiagonalOperator.create(op)` → `StreamOperator.diagonal(op)`, and likewise `.column`, `.row`, `.addition`
  - `in_stacked`/`out_stacked` say which side carries the stream axis, per component, so one stream can mix shared and per-slice components
- **Breaking:** `AbstractLinearOperator.__call__`, `BJPreconditioner.create`, and the `LBSObservation`/`ToastObservation` pointing helpers now raise `TypeError` (previously `ValueError`/`RuntimeError`) for invalid argument/operator/landscape types (#194)
- Bumped ruff to 0.16.1 and updated rule selection accordingly (#194)
- Fixed detection of templates usage in map-making configuration (#225)
- Template algebra code overhaul, replacing `PerDetectorTemplate` with `(Stokes)TemplateOperator` (#214)
- **Breaking**: template configuration keys are now spelled out (`binaz_synchronous` → `binned_azimuth_synchronous`, `azhwp_synchronous` → `azimuth_hwp_synchronous`, `binazhwp_synchronous` → `binned_azimuth_hwp_synchronous`, `spline_hwpss` → `spline_hwp_synchronous`) (#214)

### Removed

- "Two-step" single-observation mapmakers (the `TwoStep` method and `TwoStepMapmaker` class) (#214)

## [0.12.0] - 2026-07-24

This version drops support for Python 3.11 following the latest JAX release (0.11.0).

### Added

- Introduce `XSamplingOperator` to support precomputed bilinear pointing (#181)
- Implement `LocalStokesLandscape` (#186)

### Changed

- Rename scan-block operators to `Stream*` and make the module public (`streaming.py`) (#173)
- Avoid unnecessary array copies in observation readers (#175)
- Migrate multi-observation mapmaker to furax CG and support verbose mode (#176)
- Split long API documentation pages (#179)
- Improve `MapMakingConfig` documentation and add examples (#179)
- Generalise `XSamplingOperator` to cache world angles, enabling precomputed bilinear pointing for HEALPix (#183)
- Allow the ML mapmaker to run with any weighting mode (identity/diagonal/Toeplitz), and restrict bilinear pointing to the ML solver (the direct binned solvers now raise on bilinear) (#187)
- Bumped minimum bounds for Python (3.12+), JAX (0.11+), Numpy (2.1+), and SciPy (1.15+) (#188)

### Fixed

- Revert change to `lax.map` in forward on-the-fly pointing (#180)
- Fix precomputed nearest pointing in multi-observation mapmaking (#182)

## [0.11.3] - 2026-07-14

### Changed

- Migrated the documentation website from Sphinx to Zensical (Material for MkDocs), with the
  API reference now generated by mkdocstrings

## [0.11.2] - 2026-07-14

### Added

- `BandedCholeskyOperator` and block-banded Cholesky routines (#167)
- More reader fields (#166)

### Changed

- Backed `Stokes` maps with a single dense array (#165)
- Optimised `PointingOperator` matvec using `lax.map` (#172)
- Streamed fused scan-block bodies (#170)
- Improved logging in the multi-observation mapmaker (#171)

## [0.11.1] - 2026-07-01

### Added

- Nested PCG capabilities in the multi-observation mapmaker (#162)
- Elevation modulation in the atmosphere pointing operator (#161)
- `WeightOperator` bundling noise weights and mask (#158)
- Spline-based HWP-synchronous signal template (#146)
- Basis-template operators for mapmaking (#144)
- `IDEMPOTENT` operator tag and `P @ P = P` reduction rule (#155)
- Sharding-aware CG solver (#83)
- Direct loading of sotodlib observations from the preproc db (#152)
- `cuda` dependency group to install `jax[cuda]` (#139)

### Changed

- Split binary rules into composition/addition flavours (#137)
- Rebased observation timestamps to a zero origin before the float32 downcast (#145)
- Supported static leaves and scalar fusion in scan-block operators (#143)
- Improved reader fields handling (#148)
- Structure compatibility now checks only shape and dtype (#153)

### Fixed

- CG instability past convergence with stabilisation enabled (#159)
- dtype of `MaskOperator.to_boolean_mask()` (#160)
- Scan-block fusion to keep obs-axis sharding (#147)
- `MapMakingConfig.double_precision=False` (non-functional path) (#118)

## [0.11.0] - 2026-06-05

Drops support for Python 3.10 (now requires JAX 0.10+) and includes breaking changes to the
mapmaking configuration.

### Added

- Distributed multi-observation mapmaking (#117, #132)
- Identity noise option to disable noise weighting (#120)
- Low-rank approximation using the Lanczos algorithm (#80, #122, #123)
- `atomic` flag on `QURotationOperator` to prevent reduction (#119)
- SHT beam convolution support (#114)

### Changed

- **Breaking:** Dropped support for Python 3.10; now requires JAX 0.10+ (#104, #112, #115)
- **Breaking:** Refactored the mapmaking noise weighting configuration (#126)
- Observation handling now returns host (NumPy) arrays and pads host-side (#128, #130)
- Moved the SO multi-observation CLI to the standalone `so_mapmaking` package (#133)
- Improved error messages for incompatible operator composition and comparison (#113, #116)

### Fixed

- Metadata hashing in gap-filling noise realizations (#131)
- Various mapmaking and ATOP/MLMapMaker hotfixes (#108, #109, #111)

## [0.10.4] - 2026-04-10

### Added

- Improved FFT and overlap-and-save methods in `SymmetricBandToeplitzOperator` (#100)

### Changed

- Cleaned up PSD fitting code by relying on CADRE (#101, #103)

### Fixed

- Computation of pixel indices in the expanded pointing operator (#102)
- POMME operator with no tail (#105, #106)

## [0.10.3] - 2026-04-01

### Added

- Bilinear interpolation (#95)
- Atmosphere separation infrastructure (#96)
- ATOP support in the multi-observation mapmaker (#93)

### Changed

- Reorganised `MapMakingConfig` (#92)
- Reduced memory usage in `MultiObsMapMaker` (#97)
- Improved `MapMakingResults` (#99)

## [0.10.2] - 2026-03-25

### Added

- `tree.norm` (#82)
- `WCSLandscape` with CAR projection (#89)
- `asoperator` factory (#32)
- SO-specific mapmaking configuration (#88)

### Changed

- Refactored `MapMakingResults` (#84) and multi-observation logic into a helper class (#87)
- Improved JAX compatibility of the FGBuster instrument (#85)
- Improved documentation (#75)
- Bumped pre-commit hooks and GitHub actions (#78)

### Fixed

- Stacking when creating `DetectorArray` (#81)

## [0.10.1] - 2026-03-06

### Changed

- Avoid a direct dependency on `litebird_sim` (#76)

## [0.10] - 2026-03-06

Major mapmaking and observation release.

### Added

- Multi-observation mapmaker (#40) with gap-filling (#54) and noise-weighting improvements (#53)
- Data reader for sotodlib-format observations (#29, #30, #33, #39) and multi-observation
  mapmaking script (#65)
- `MaskOperator`, supporting PyTree inputs (#31, #72)
- `FourierOperator` (#35) and noise weighting built on it (#49)
- `furax.linalg` module with analytic 2×2 and 3×3 `eigvalsh` (#73)
- Analytic likelihood gradient (#58)
- Preliminary LiteBIRD (`lbs`) interface (#57)
- Support for demodulated data in mapmaking (#68)
- `quat2index` for any `StokesLandscape` (#41)
- Citation metadata (#38, #52)

### Changed

- Dataclass-based abstract linear operators (#62)
- Mapmaking renaming (#27)
- Simplified `PointingOperator` (#45) and factored out QU rotation logic (#74)
- Made `fft_size` static in the Toeplitz operator (#46)
- Clarified angle conventions (#70)
- Bumped `sotodlib` for Python 3.13 support (#63); faster CI (#51); revisited ruff rules (#55)

### Fixed

- Traced arrays used in scanning mask (#34)
- FGBuster instrument PyTree (#61)
- Error if `solver_options` is passed directly to parametrize an inverse (#71)

## [0.9] - 2025-07-25

### Added

- Parametrizable `.I` (inverse) on operators (#19)
- ReadTheDocs documentation (#24)

### Changed

- Updated component separation (#16)
- More linting rules (#12); updated pre-commit hooks (#21)

### Fixed

- Tests involving inexact arrays on the CPU platform (#14)
- Block row operator with a single leaf (#13)
- `IndexOperator` and `ReshapeOperator` edge cases (#15, #23)

## [0.8] - 2025-02-05

First public release with CI and a release workflow.

### Added

- Continuous integration (#2) and release workflow
- Generic `IndexOperator` (#3)
- Gap filling (#4)
- SED operators for component separation (#1)
- `TreeOperator` and basic PyTree operations: matvec, vecmat, matmat (#9)

### Changed

- Reorganised the codebase
- Renamed `StokesPyTree` → `Stokes`, `StokesIQUPyTree` → `StokesIQU`, etc.
- Updated installation instructions (#10)

### Fixed

- Toeplitz operator fix (#8)

## [0.7] - 2024-10-30

### Added

- `FrequencyLandscape` and tests

## [0.6] - 2024-08-02

### Changed

- `SymmetricBandToeplitzOperator`: broadcastable and multidimensional band values

## [0.5] - 2024-07-02

### Added

- `ToastObservationMatrixOperator`

## [0.4] - 2024-05-31

### Added

- `.I` (inverse) for all operators

## [0.3] - 2024-05-06

### Added

- Multidimensional landscapes

## [0.2] - 2024-05-13

### Fixed

- Deployment

## [0.1] - 2024-02-12

Initial tagged release.

### Added

- Project classifiers and editable-mode installation instructions

[unreleased]: https://github.com/CMBSciPol/furax/compare/v0.17.2...HEAD
[0.17.2]: https://github.com/CMBSciPol/furax/compare/v0.17.1...v0.17.2
[0.17.1]: https://github.com/CMBSciPol/furax/compare/v0.17.0...v0.17.1
[0.17.0]: https://github.com/CMBSciPol/furax/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/CMBSciPol/furax/compare/v0.15.5...v0.16.0
[0.15.5]: https://github.com/CMBSciPol/furax/compare/v0.15.4...v0.15.5
[0.15.4]: https://github.com/CMBSciPol/furax/compare/v0.15.3...v0.15.4
[0.15.3]: https://github.com/CMBSciPol/furax/compare/v0.15.2...v0.15.3
[0.15.2]: https://github.com/CMBSciPol/furax/compare/v0.15.1...v0.15.2
[0.15.1]: https://github.com/CMBSciPol/furax/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/CMBSciPol/furax/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/CMBSciPol/furax/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/CMBSciPol/furax/compare/v0.12.1...v0.13.0
[0.12.1]: https://github.com/CMBSciPol/furax/compare/v0.12.0...v0.12.1
[0.12.0]: https://github.com/CMBSciPol/furax/compare/v0.11.3...v0.12.0
[0.11.3]: https://github.com/CMBSciPol/furax/compare/v0.11.2...v0.11.3
[0.11.2]: https://github.com/CMBSciPol/furax/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/CMBSciPol/furax/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/CMBSciPol/furax/compare/v0.10.4...v0.11.0
[0.10.4]: https://github.com/CMBSciPol/furax/compare/v0.10.3...v0.10.4
[0.10.3]: https://github.com/CMBSciPol/furax/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/CMBSciPol/furax/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/CMBSciPol/furax/compare/v0.10...v0.10.1
[0.10]: https://github.com/CMBSciPol/furax/compare/v0.9...v0.10
[0.9]: https://github.com/CMBSciPol/furax/compare/v0.8...v0.9
[0.8]: https://github.com/CMBSciPol/furax/compare/v0.7...v0.8
[0.7]: https://github.com/CMBSciPol/furax/compare/v0.6...v0.7
[0.6]: https://github.com/CMBSciPol/furax/compare/v0.5...v0.6
[0.5]: https://github.com/CMBSciPol/furax/compare/v0.4...v0.5
[0.4]: https://github.com/CMBSciPol/furax/compare/v0.3...v0.4
[0.3]: https://github.com/CMBSciPol/furax/compare/v0.2...v0.3
[0.2]: https://github.com/CMBSciPol/furax/compare/v0.1...v0.2
[0.1]: https://github.com/CMBSciPol/furax/releases/tag/v0.1
