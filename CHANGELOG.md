# Changelog

## Unreleased

- Added XYZ admittance, unilateral tool contact with sliding friction, and
  workcell traces of contact loads and compliant reference offsets.
- Added opt-in six-axis operational-space pose tracking, shortest-arc
  orientation interpolation, and angular error reporting for workcell simulations.
- Added Cartesian position tracking with inertia-weighted torque control,
  analytical velocity bias and optional velocity and acceleration feedforward.
  Fixed repeated pose resampling and double PD feedback in the URDF
  computed-torque controller.
- Added recursive NumPy dynamics for fixed-base serial URDF models (RNEA,
  CRBA and ABA). NumPy and C++ now compute velocity bias without perturbing
  joint coordinates, including at exact position limits.
- Added null-space posture targets and optional one-step joint position
  bounds to single and batched differential IK for DH and URDF models.
- Fixed zero-damping differential IK on rank-deficient DH and URDF arms.
  Added batched solves, optional joint rate limits and velocity diagnostics,
  and single-configuration kinematic metrics for spatial URDF models.
- Added ConformalClassifier for probability-based prediction sets, and
  CVPlusRegressor and JackknifePlusRegressor for cross-fitted intervals.
- Added ConformalRegressor for split conformal prediction intervals, including
  finite-sample rank correction and held-out coverage and width reports.
- Tabular CV now refits the selected pipeline. Added nested search evaluation,
  grouped integer splits, and common folds and loss-aware ordering for tabular
  leaderboards. The end-to-end example now uses independent test rows.

- Corrected histogram tree leaf constraints to count samples independently of
  Hessian sums in NumPy and C++, retaining a separate Newton-denominator guard.
- Encoded decision-tree class labels losslessly for native split search while
  retaining original labels in leaves, including strings and fractional labels.
- Made k-means++ initialization handle constant data and fewer unique rows
  than requested clusters without NaN probabilities, with seeded determinism.
- Added cross-backend semantic ML regressions and an optional scikit-learn
  reference check, beyond backend-to-backend numerical parity.
- Added a versioned robotics numerical contract, per-kernel capability report,
  deployment health check, and release-wheel robotics smoke test.
- Added an explicit `cpp` backend selection alongside `auto`, `cython`, and
  `numpy`, while preserving automatic NumPy fallback behavior.
- Projected ill-conditioned Kalman and EKF covariance matrices onto the
  positive-semidefinite cone after prediction and update roundoff.
- Added C++ batched chain self-collision summaries with link-radius inflation,
  exclusion pairs, and NumPy parity for path-level collision APIs.
- Added opt-in `PlanningResult` diagnostics for RRT/RRT*, including success
  status, failure reason, iteration count, node count, cost, and elapsed time;
  the default path-returning API is unchanged.
- Added structured trajectory safety diagnostics with `status`,
  `failure_reason`, and machine-readable `violation_details` while preserving
  the existing `valid`/`execution_ready` mapping fields.
- Added reproducible `SimulationTrace` records for `RobotSimulation.rollout`,
  including actions, summary properties, and a stable digest for regression
  comparisons; mapping-style access remains compatible.
- Added JSON trace persistence, strict replay checks, and episode
  `snapshot()`/`restore()` branching for deterministic simulation workflows.
- Added `compare_simulation_traces()` and trace comparison helpers for state
  error, reward error, termination parity, and first divergence diagnostics.
- Added lazy Matplotlib plotting helpers on `SimulationTrace` for state,
  reward, and per-step trace error inspection.
- Added reusable `Scenario` definitions and `RobotSimulationBatch` for seeded,
  independent batch episode rollouts with aggregate returns, lengths,
  success rates, and termination reasons.
- Added offline `SimulationMetrics` for tracking error, control effort,
  collision/termination diagnostics, and optional sampled clearance; missing
  measurements remain explicit rather than being reported as zero.
- Added batch JSON summaries, pickle-free packed NPZ trajectories, and
  per-episode replay artifacts with overwrite protection; preserved configured
  initial states and validated whole action batches before mutating environments.
- Added a fixed-workload estimation benchmark for Kalman, EKF, and particle
  filters, alongside benchmark contract coverage for estimation and planning.
- Reduced RRT* distance-search overhead with squared-distance comparisons and
  reduced particle-filter prediction overhead by batching finite-value checks.
- Added optional batch transition and likelihood callbacks to `ParticleFilter`,
  with scalar callback fallbacks and strict shape validation.

## 0.1.17

- Added machine-readable Stable, Beta, Experimental, and Internal API tiers
  with lazy stability queries for all top-level public names.
- Added `ModelBundle` for validated preprocessing, prediction, safe versioned
  persistence, metadata summaries, and end-to-end data-contract enforcement.
- Changed fitted data contracts to retain a lightweight schema snapshot rather
  than the complete training table, and safely encoded categorical object
  arrays without pickle in checkpoints.
- Added deterministic, model-agnostic permutation importance and integrated it
  into `TabularExperiment` reports as an opt-in inspection section.
- Added one-feature partial-dependence and ICE analysis with numeric or
  categorical grids, response selection, centering, and tabular report storage.
- Added structured model cards plus `mastermlx inspect`, `validate`, and
  `predict` commands for JSON/CSV model-bundle inference.
- Added `TabularExperiment.to_bundle()` to package the selected fitted pipeline
  and data contract for deployment without retraining.
- Included project documentation and the changelog in source distributions so
  packaged README links resolve in release artifacts.
- Added a cross-family Stable API contract matrix for cloning, fitted feature
  metadata, prediction shapes, multi-output and incremental learning, and
  sparse validation behavior.
- Added a versioned backend benchmark record with fixed workload metadata,
  enforced distance/IIR/time-series/metric parity bounds, and retained CI
  benchmark artifacts.
- Reused centered time-series data and variance across all autocorrelation
  lags in the Cython ACF kernel, preserving the NumPy result contract.
- Added a Cython top-k accuracy kernel that avoids materializing sorted score
  matrices while preserving deterministic tie handling and NumPy parity.
- Accelerated binary and one-vs-rest ROC-AUC ranking with a Cython average-rank
  reduction while retaining the NumPy fallback and exact tie semantics.
- Corrected average precision to evaluate complete tied-score threshold groups
  and added a lower-allocation Cython reduction with NumPy parity.
- Added Stable `rolling_variance` and `rolling_std` APIs with `ddof` support,
  NumPy fallbacks, and a drift-bounded Cython sliding-window implementation.
- Added a C++ linear-MPC prediction-matrix recursion with NumPy fallback and
  fixed-workload backend parity coverage.
- Added size-routed C++ projected-gradient box-QP solves for Linear MPC while
  retaining BLAS-backed NumPy execution for larger decision vectors.
- Preallocated RRT/RRT* node storage and vectorized nearest/radius queries,
  reusing new-node distances across parent selection and rewiring.
- Propagated RRT* rewiring cost changes through descendant nodes and skipped
  edge sampling when no collision callback is configured.
- Made systematic particle resampling accept consistent array-like inputs and
  reject negative or non-finite weights across NumPy and compiled backends.
- Corrected particle-filter updates to accumulate sequential likelihoods with
  prior weights, and validated particle, transition, and likelihood shapes.
- Prevented the compiled EKF prediction path from applying the transition
  Jacobian a second time to an already predicted nonlinear state.
- Switched Kalman and EKF covariance updates to the Joseph form, added explicit
  state/measurement dimension checks, and extended backend parity benchmarks.
- Enforced the documented serial-URDF boundary by rejecting explicit-tip
  branching chains, with regression coverage for all unsupported joint types.

## 0.1.16

- Added copy-and-run tutorials and an API reference across the public examples,
  including regression, probabilistic models, bandits, reinforcement learning,
  and NLP topic modelling.
- Made the 766-name top-level facade lazy, reducing a cold `import mastermlx`
  from loading the full domain stack to four lightweight modules, and added a
  deterministic eager-load check plus a 250 ms median import-time CI budget.
- Added a deterministic headless smoke suite for representative public
  examples and consolidated release builds, artifact validation, and PyPI
  publication into one workflow.
- Made plotting examples create their own ignored output directories so they
  run successfully from a fresh source checkout.

## 0.1.15

- Stabilized F-test and chi-square p-values across large degrees of freedom,
  preserved tied quantiles, and aggregated multiclass linear coefficients
  along the feature axis.
- Added legacy Sequential optimizer-key migration, robust scheduler/splitter
  callable handling, PEP 440 checkpoint version parsing, and side-effect-free
  learning-rate range tests for slot-based or non-deepcopyable estimators.
- Added an always-numeric `best_loss_` training attribute while preserving
  `best_val_loss_=None` when no validation set exists.
- Preserved deterministic default `TabularExperiment.cv_score()` folds while
  continuing to honor an explicitly configured `random_state`.
- Made Voting and Stacking ensembles clone user-provided base estimators, and
  made SelectFromModel clone its estimator, applied hard-voting weights, and
  made RANSAC honor explicit zero-valued parameters instead of replacing them.
- Documented corrected sklearn-style contracts: MiniBatchKMeans rejects more
  clusters than samples and reports summed inertia; weighted AdaBoostRegressor
  fitting is stochastic unless `random_state` is set; IK uses best-effort mode
  unless `strict=True` is requested.
- Rebuilt NLP LDA around batch variational EM with per-iteration sufficient
  statistics, real convergence state, ELBO scoring, and perplexity reporting.
- Made reinforcement-learning evaluation side-effect free and corrected DQN
  and REINFORCE hidden-layer gradients to use forward-pass weights.
- Reused fitted histogram bin edges for validation and aligned LabelSpreading
  with the standard soft-clamped fixed point.
- Unified DH and spatial URDF inverse-kinematics failure contracts with
  best-effort defaults, `strict=True`, `return_info`, and clipped seeds.
- Added checkpoint library-version validation, built-in English stop words,
  generator-compatible KMeans initialization, and strict EXP3 reward checks.
- Added explicit optional-build warnings, shared compiled-backend predicates,
  deterministic test seeding, backend parity coverage, export-conflict checks,
  and a 70% coverage floor.
- Standardized estimator single-sample prediction and scoring shapes.
- Fixed RRT parent links and isolated Sequential optimizer state per layer.
- Added true out-of-fold probability calibration and enabled configured
  AdaGrad/AdamW optimizers.
- Aligned anomaly scores with the convention that higher values indicate
  inliers and added public API contract regression tests.
- Added coverage measurement to CI.
- Added optional C++ batched arbitrary-axis/RPY URDF kinematics and recursive
  Newton-Euler inverse dynamics, with NumPy fallbacks and parity tests.
- Added chain-level AABB pruning, precomputed obstacle bounds, and parallel
  C++ collision batches while preserving detailed-hit ordering and truncation.
- Added `bench_ml_comparison.py` for reproducible mastermlx, SciPy, and
  scikit-learn runtime and quality comparisons.
- Added `bench_robotics_spatial.py` and updated the robotics acceleration
  roadmap with measured backend comparisons.
- Fixed self-collision policy propagation through workcell path optimization
  and URDF joint-space planning.
- Made NumPy neighbor graphs and manifold fallbacks exclude self-neighbors and
  use deterministic index tie-breaking for duplicate samples.
- Rejected negative HMM probability inputs consistently in Python and C++
  kernels.

## 0.1.14

- Added C++ batched rigid-body mass, gravity, inverse, forward, and Coriolis
  dynamics kernels with NumPy fallbacks and reusable output buffers.
- Added large-workcell collision and dynamics scaling profiles, including AABB
  broad-phase, detailed-hit capacity, and backend comparisons.
- Added `RobotWorkcell.plan_pick_and_place()` for Cartesian approach/retract,
  collision-aware transfer planning, retimed motion, safety reports, and
  time-aligned gripper open/close events.

- Added shared `BaseResult`, `BaseReport`, and `BaseExperiment` helpers for workflow outputs and JSON/CSV report exports.
- Added `DataReadinessReport` for business-facing tabular quality, drift, and data-contract readiness checks.
- Added `SignalHealthExperiment` for signal health scoring with optional windowed vibration-feature trends.
- Split visualization dependencies into a `viz` optional extra while keeping development installs fully featured.
- Added business workflow, API policy, and maintenance guidance docs.
- Split CI into quick workflow checks, full test matrix, NumPy fallback, compiled parity, quality, and benchmark-smoke jobs.
- Added copy-and-run tabular readiness and signal health examples.
- Added a business workflow smoke benchmark covering tabular readiness, signal health, and robot workcell planning.
- Added shared multi-report export helpers and JSON artifact output for the business workflow benchmark.
- Added condition-monitoring signal APIs for quality reports, vibration
  features, and feature-transformer integration with signal experiments.
- Added windowed vibration feature extraction and threshold-based signal health
  assessment with health scores, statuses, and machine-readable alerts.
- Added a Cython batched forward-kinematics kernel plus workspace-position
  batches and damped differential-IK velocity helpers on `RobotModel`.
- Added a Cython batched geometric-Jacobian kernel and batch joint-velocity to
  end-effector-twist mapping on `RobotModel`.
- Added C++ batch transform composition and pose interpolation with NumPy
  fallback paths and reusable output buffers.
- Added batched workcell kinematic diagnostics using compiled Jacobians and
  NumPy SVD, reducing Python loops in long safety reports.
- Added C++ batched chain-frame positions and deterministic bounded worker
  pools for RRT/RRT* edge queries in robot workcells.
- Added typed C++ batch collision summaries and reusable-buffer trajectory peak
  diagnostics for safety reports.
- Added typed C++ batch collision details with reusable hit and closest-element
  output buffers, including explicit truncation reporting for bounded memory.
- Added C++ piecewise trajectory sampling with reusable time, position,
  velocity, and acceleration output buffers.
- Added typed path-level collision summaries that compose batched kinematics
  with compiled collision diagnostics, plus a workcell convenience method.
- Restored `TextSeq` compatibility with Python 3.9 runtime typing.
- Added reusable-buffer batch rigid-body mass, gravity, inverse, and forward
  dynamics APIs based on explicit link inertias.
- Added a robotics scaling profile for AABB broad-phase behavior, hit-buffer
  capacity, allocation reuse, and batch dynamics.
- Added model-level joint position limits, clipping and violation diagnostics,
  projected constrained IK, and URDF joint-limit import.
- Added warm-started batch inverse kinematics for position and pose target sequences.
- Added weighted CSR graphs with C++-accelerated Dijkstra, strongly connected
  components, and multi-source BFS, with Python fallbacks and label-preserving
  wrappers.
- Added robot collision and clearance diagnostics for sphere/circle, box, and capsule obstacles.
- Added an RRT* path planner with optional early return for fast demos and tests.
- Added a `RobotWorkcell.plan_motion()` workflow that plans, retimes, optionally tracks, and reports a joint-space motion.
- Added a PyTorch-inspired `Module`/`Parameter` interface with recursive
  parameter discovery, state dictionaries, strict loading, train/eval mode,
  and portable `.npz` save/load for sequential and MLP models.
- Vectorized the Conv1D NumPy path and added optional Cython kernels for Conv1D
  im2col/col2im and SimpleRNN forward execution with safe fallbacks.
- Added cepstral analysis and cepstrum-peak extraction, Hilbert envelope
  demodulation, envelope spectra, and cyclic spectral-density estimation.
- Added signal autocorrelation/cross-correlation with lag-aware peak analysis.
- Added Yule-Walker AR, Hannan-Rissanen ARMA, Prony, and ESPRIT estimators with
  spectra, modal frequencies, damping, and amplitude outputs.
- Added FFT-based Hilbert analytic signals with instantaneous amplitude, phase,
  and frequency extraction.
- Added NumPy continuous wavelet transforms with Morlet and Mexican-hat
  wavelets, scale generation, wavelet power maps, and time-frequency ridge
  extraction.
- Added IIR system analysis for magnitude, phase, and group-delay responses,
  pole-zero inspection, stability checks, causal filtering, and zero-phase
  filtering.
- Added NumPy-only Butterworth lowpass, highpass, bandpass, and bandstop
  design through bilinear transformation, with normalized passband gain.
- Added filter verification reports with response arrays, pole-radius metrics,
  and optional passband-ripple and stopband-attenuation checks.
- Added mathematical signal-analysis tools for Welch PSD, periodograms, cross spectra, coherence, discrete-system frequency response, and group delay.
- Split tabular workflows and data quality/schema/drift checks into focused implementation modules while preserving existing public imports.
- Added an optional C++ histogram-tree kernel for `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`, with numerical parity and a NumPy fallback.
- Made backend loaders honor `set_backend("numpy")` and `set_backend("cython")` instead of using compiled modules unconditionally.
- Corrected acceleration benchmarks to switch backends through the public API, report missing Cython extensions accurately, and keep development runs practical.
- Added Cython acceleration for `confusion_matrix` counting in `mastermlx.utils.metrics`.
- Added Cython acceleration for particle-filter systematic resampling and weight normalization.
- Added Cython acceleration for linear, cosine, polynomial, and sigmoid kernels.
- Added Cython acceleration for scalar distance helpers in `mastermlx.utils.distance`.
- Added Cython acceleration for linear Kalman predict/update and shared EKF matrix updates.
- Added Cython acceleration for cosine, hamming, jaccard, and Mahalanobis pairwise distances.
- Routed RBF kernel evaluation through the C++ backend in `mastermlx.utils.kernels`.
- Added Cython acceleration for discrete LQR recursion and batch joint-trajectory sampling.
- Added roadmap guidance for the next Cython / C++ optimization batches.
- Added optional Cython forward kernels for LSTM and GRU, plus backend-aware
  IIR filtering and time-frequency ridge extraction.
- Added backend capability reporting and regression tests for NumPy/compiled
  numerical parity and backend switching.
- Made the development build tolerate missing `pybind11` by still compiling
  available Cython extensions.
- Added `bench_neural.py` for recurrent, Conv1D, IIR, and ridge hot-path timing.
- Corrected Adam and AdamW bias correction to advance once per optimizer step,
  and fixed ROC-AUC ranking for tied scores.
- Made the remaining major Cython/C++ paths honor `set_backend("numpy")`, with
  expanded backend capability reporting and optional KD-tree fallback.
- Added gradient accumulation, configurable neural training metrics, multilabel
  Sequential training, multi-output regression, and full-object model
  checkpoints with optimizer/scheduler state.
- Changed release automation so a tag creates a GitHub Release and the release
  workflow publishes once, avoiding the previous duplicate PyPI upload path.
- Added Cython acceleration for time-series hot paths such as rolling mean, autocorrelation, exponential smoothing, and CUSUM detection.

## 0.1.13

- Optimized the pure NumPy squared-Euclidean distance fallback with a BLAS-friendly matrix formulation.
- Removed the large three-dimensional broadcast buffer from the NumPy distance path, reducing memory usage and improving fallback performance.
- Made default time-series cross-validation adapt to short series while validating the minimum training-fold size.
- Added regression coverage for the optimized distance fallback and short-series model comparison.

## 0.1.12

- Continued the compiled acceleration pass into particle-filter utilities.

## 0.1.11

- Continued the compiled acceleration pass into the remaining high-frequency pairwise kernels.

## 0.1.10

- Continued the compiled acceleration pass into one-to-one distance helpers.

## 0.1.9

- Continued the compiled acceleration pass into state-estimation matrix updates.

## 0.1.8

- Continued the compiled acceleration pass into distance metrics that previously used 3D NumPy broadcasts.

## 0.1.7

- Added compiled hot-path helpers for control, robotics, and time-series routines.
- Continued the Cython optimization pass into LQR and trajectory sampling.

## 0.1.6

- Added Cython acceleration for robotics hot paths in `mastermlx.control` and `mastermlx.robotics`.
- Moved iLQR rollout, finite-difference Jacobians, and trajectory cost accumulation off the Python slow path when Cython is available.
- Added Cython-accelerated forward kinematics, geometric Jacobian, and inverse kinematics packing for serial manipulators.

## 0.1.5

- Added a new `mastermlx.control` package with PID, LQR, finite-horizon MPC, and iLQR optimization control.
- Continued the robotics stack with optimization-based control foundations.

## 0.1.4

- Added a new `mastermlx.estimation` package for Kalman, extended Kalman, and particle filtering.
- Continued the robotics stack with state estimation foundations.

## 0.1.3

- Restored non-negative input validation for chi-squared and Hellinger kernels.
- Made Hellinger kernel numerically stable for large values.
- Restored positive-exponent validation for Minkowski pairwise distances.

- Added a new `mastermlx.robotics` foundation package for transforms, kinematics, Jacobians, trajectories, and visualization.

## 0.1.1

- Tightened packaging metadata for PyPI publication.
- Added and validated compiled acceleration for convolution and max pooling.
- Improved KNN and DBSCAN hot paths.
- Refreshed README content for end users and technical readers.

## 0.1.0

Initial public release of `mastermlx`.

- NumPy-first machine learning library
- Top-level API with classic ML algorithms
- Math tools for metrics, distance functions, kernels, statistics, and time series
- Optional C++ and Cython acceleration
- Added an optional C++ backend for batched DH forward kinematics and geometric Jacobians; `auto` selects it when compiled.
- Added an optional C++ batched collision-clearance backend for sphere, box, and capsule workcell obstacles.
- Added an optional C++ quintic trajectory-retiming backend with velocity, acceleration, and jerk limits.
- Added an optional C++ batch position-IK backend with damped least-squares, limits, and warm starts.
- Added conservative C++ AABB broad-phase filtering for batched workcell collision checks.
