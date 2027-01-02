# Run all default tasks for local development
default: format check mypy pytest docs

format:
	uv run ruff format

check:
	uv run ruff check --fix

mypy:
	uv run mypy

pytest:
	uv run pytest

docs:
	uv run mkdocs build --strict
	uv run python -m scripts.check_api_reference

# Fixed policy qualification, including independent exact finite-sample references.
qualify-readings:
	uv run --no-sync pytest tests/test_readings.py tests/test_gates.py src/op_infer/gates.py

# Optional qualification: install op, jax and torch extras before this recipe.
# Explicit imports make missing backends a failure, never a successful skipped run.
qualify-numerical:
	uv run --no-sync python -c 'import op_engine, jax, torch'
	uv run --no-sync pytest tests/test_numerical_reference.py

# Requires the released OP floors declared by the ``op`` extra.
qualify-forward:
	uv run --no-sync python -c 'from op_system import CompiledImpulse, StructuralModelIdentity; import op_engine, jax, torch, trade_study'
	uv run --no-sync mypy
	uv run --no-sync pytest tests/test_forward.py tests/test_forward_op.py tests/test_forward_op_dynamic.py tests/test_forward_op_origin.py
	uv run --no-sync python -m scripts.require_no_skips tests/test_forward_impulses.py
	uv run --no-sync python examples/compiled_forward.py

# Opt-in stage checks require an engine revision exporting the checked fixed step.
qualify-forward-checked:
	uv run --no-sync python -c 'from op_system import StructuralModelIdentity; import jax, torch, trade_study; from op_engine.stage_diagnostics import FixedStageCheckConfig; from op_engine.core_solver import CoreSolver; assert callable(CoreSolver.fixed_explicit_step_checked)'
	uv run --no-sync mypy
	uv run --no-sync python -m scripts.require_no_skips tests/test_forward_op_checked.py tests/test_forward_op.py tests/test_forward_op_origin.py

# Optional numerical packages are required here, rather than successful skips.
qualify-identify:
	uv run --no-sync python -c 'from op_system import symbolic_derivatives; from op_engine import solve_sensitivities; import jax, torch'
	uv run --no-sync pytest tests/test_identify.py tests/test_identify_op.py tests/test_structural_identifiability.py

# The global step in Julia, whose project must contain StructuralIdentifiability.jl.
qualify-structural project="identifiability":
	julia --project={{project}} -e 'using Pkg; Pkg.add(name="StructuralIdentifiability", version="0.6.1")'
	OP_INFER_JULIA="julia --project={{project}}" uv run --no-sync pytest tests/test_structural_identifiability.py

# Optional snapshots: missing dependencies must fail this qualification.
qualify-posterior:
	uv run --no-sync python -c 'import arviz_base, xarray, netCDF4'
	uv run --no-sync mypy
	uv run --no-sync pytest tests/test_posterior_arviz.py
	uv run --no-sync pytest tests/test_structural_artifacts.py::test_netcdf_roundtrip_refuses_a_changed_structural_model

# Required native I/O: no skipped store case qualifies this bounded interface.
qualify-posterior-store:
	uv run --no-sync python -c 'import arviz_base, xarray, netCDF4'
	uv run --no-sync mypy
	uv run --no-sync pytest tests/test_posterior_store.py

# Run after installing both jax and torch; no skipped native cases are accepted.
qualify-native-posterior:
	uv run --no-sync python -c 'import jax, torch'
	uv run --no-sync pytest tests/test_posterior_backends.py

# Required statistical families: native imports fail rather than hiding skips.
qualify-statistics:
	uv run --no-sync python -c 'import jax, numpyro, torch'
	uv run --no-sync pytest tests/test_priors.py tests/test_hierarchy.py tests/test_correlated_hierarchy.py tests/test_observe.py tests/test_student_t_observation.py tests/test_multinomial_observation.py tests/test_statistical_backends.py tests/test_ar1_observe.py tests/test_simulation.py tests/test_cohort.py -k "not fits_the_declared_cohort and not masked_npe_accepts" tests/test_identify.py src/op_infer/priors.py src/op_infer/observe.py

# Task keys must replay on both real backends; missing extras fail this recipe.
qualify-rng:
	uv run --no-sync python -c 'import jax, torch'
	uv run --no-sync pytest tests/test_rng_backends.py

# Native fitting qualification must fail if NumPyro/JAX are not installed.
qualify-numpyro:
	uv run --no-sync python -c 'import jax, numpyro'
	uv run --no-sync mypy
	uv run --no-sync pytest tests/test_numpyro_settings.py tests/test_compilation.py tests/test_numpyro_nuts.py tests/test_cohort.py::test_nuts_fits_the_declared_cohort
	JAX_ENABLE_X64=1 uv run --no-sync pytest tests/test_compilation.py tests/test_numpyro_nuts.py

# Exact-runtime no-transition collector controls; native parity is separate.
qualify-numpyro-store-contracts:
	uv run --no-sync python -c 'from op_infer.adapters.numpyro_store import numpyro_collection_reference; numpyro_collection_reference()'
	uv run --no-sync python -m scripts.require_no_skips tests/test_numpyro_store.py

# No native transitions; a separate reviewed controller owns the finite crash campaign.
qualify-numpyro-restart-contracts:
	uv run --no-sync python -c 'from op_infer.adapters.numpyro_resumable import numpyro_state_codec_reference; numpyro_state_codec_reference()'
	uv run --no-sync python -m scripts.require_no_skips tests/test_numpyro_restart.py tests/test_resumable_store_records.py tests/test_restart_qualification.py

example-numpyro:
	uv run --no-sync python examples/numpyro_normal.py

# Modern named diagnostics require the reference and an actual native posterior.
qualify-diagnostics:
	uv run --no-sync python -c 'import arviz_stats.base, jax, numpyro'
	uv run --no-sync mypy
	uv run --no-sync pytest tests/test_mcmc_diagnostics.py tests/test_mcmc_diagnostics_native.py
	JAX_ENABLE_X64=1 uv run --no-sync pytest tests/test_mcmc_diagnostics_native.py
	uv run --no-sync python examples/mcmc_diagnostics.py

# Fixed coverage planning and reference TARP; missing extras fail qualification.
qualify-coverage:
	uv run --no-sync python -c 'import tarp, deprecation, tqdm'
	uv run --no-sync mypy
	uv run --no-sync pytest tests/test_coverage_planning.py tests/test_tarp.py src/op_infer/coverage.py
	uv run --no-sync python examples/coverage_diagnostics.py --check

# Provider package (flepimop2-op_infer); needs flepimop2 available
provider-sync:
	cd flepimop2-op_infer && uv venv --clear && uv sync --dev

pytest-provider: provider-sync
	cd flepimop2-op_infer && uv run pytest

# CI entry point (no auto-fix)
ci:
	uv run ruff format --check
	uv run ruff check
	uv run mypy
	uv run pytest
	uv run mkdocs build --strict
	uv run python -m scripts.check_api_reference

# Deterministic synthetic controls only; the full ladder has a separate output directory.
qualify-synthetic-ode:
	uv run --no-sync python -c 'import jax, numpyro, op_system; from op_engine.stage_diagnostics import FixedStageCheckConfig'
	uv run --no-sync python -m scripts.require_no_skips tests/test_synthetic_ode_example.py

# Required no-transition synthetic guard/reference controls; no fits or banks.
qualify-synthetic-smoke:
	uv run --no-sync python -c 'import jax, numpyro, op_system; from op_engine.stage_diagnostics import FixedStageCheckConfig'
	uv run --no-sync python -m scripts.require_no_skips tests/test_synthetic_smoke_guard.py tests/test_synthetic_smoke_reference.py

# Source checks plus standalone wheels; no source path or core test fixtures leak in.
qualify-process-provider:
	#!/usr/bin/env bash
	set -euo pipefail
	uv pip install --python .venv/bin/python "${FLEPIMOP2_SPEC:-flepimop2==0.3.0}"
	uv run --no-sync ruff format --check flepimop2-op_infer
	uv run --no-sync ruff check flepimop2-op_infer
	MYPYPATH=src:flepimop2-op_infer/src uv run --no-sync mypy --strict --explicit-package-bases flepimop2-op_infer/src/flepimop2/process/op_infer/__init__.py flepimop2-op_infer/tests/test_provider_scaffold.py
	INFER_CLEANROOM="$(mktemp -d)"
	trap 'rm -rf "${INFER_CLEANROOM}"' EXIT
	uv build --wheel --out-dir "${INFER_CLEANROOM}/dist"
	uv build --project flepimop2-op_infer --wheel --out-dir "${INFER_CLEANROOM}/dist"
	uv venv --python 3.12 "${INFER_CLEANROOM}/venv"
	uv pip install --python "${INFER_CLEANROOM}/venv/bin/python" --find-links "${INFER_CLEANROOM}/dist" 'flepimop2-op-infer==0.0.4' "${FLEPIMOP2_SPEC:-flepimop2==0.3.0}" pytest
	cp -R flepimop2-op_infer/tests "${INFER_CLEANROOM}/tests"
	cp docs/provider.md "${INFER_CLEANROOM}/tests/provider-guide.md"
	cd "${INFER_CLEANROOM}"
	unset PYTHONPATH
	"${INFER_CLEANROOM}/venv/bin/python" -c 'from pathlib import Path; import op_infer, flepimop2.process.op_infer as provider; assert ".venv" not in str(Path.cwd()); assert "site-packages" in str(op_infer.__file__); assert "site-packages" in str(provider.__file__)'
	"${INFER_CLEANROOM}/venv/bin/python" -m pytest tests -q

# Fast core API examples; optional workflows have required recipes below.
doctest:
	uv run pytest --doctest-modules src/op_infer

# Requires the study extra; do not accept a skipped example as qualification.
qualify-study:
	uv run --no-sync python -c 'import trade_study'
	uv run --no-sync pytest tests/test_documented_blocks.py tests/test_documentation.py tests/test_sbc_runner.py tests/test_design_study.py tests/test_design_batches.py tests/test_design_reading_policy.py tests/test_amortized_design.py tests/test_coverage.py tests/test_data_sbc.py tests/test_integration_study.py
	just figures-check
	just qualify-masked

# Require actual scheduling and a standalone fixed-bank example.
qualify-masked:
	#!/usr/bin/env bash
	set -euo pipefail
	uv run --no-sync python -c 'import trade_study'
	uv run --no-sync pytest tests/test_masked_sbc.py
	MASKED_SBC_EXAMPLE="$(mktemp -d)"
	trap 'rm -rf "${MASKED_SBC_EXAMPLE}"' EXIT
	uv run --no-sync python examples/masked_normal_sbc.py "${MASKED_SBC_EXAMPLE}"

example-masked directory:
	uv run --no-sync python examples/masked_normal_sbc.py {{quote(directory)}}

# Requires the study extra; rendering is optional and stays outside the core.
figures-check:
	uv run --no-sync python examples/illustrate_normal_sbc.py --check
	uv run --no-sync python examples/illustrate_multistart.py --check
	uv run --no-sync python examples/illustrate_geometry.py --check

example-sbc directory:
	uv run --no-sync python examples/normal_sbc.py {{quote(directory)}}


# Release units are separate. Both commands validate local installed wheels.
build-all-core:
	uv run --with build --with twine python -m scripts.build_release --scope core

build-all-provider:
	uv run --with build --with twine python -m scripts.build_release --scope provider

citation:
	uvx --from cffconvert==2.0.0 cffconvert --validate
	uv run python scripts/check_citation.py

release-validate-core: citation build-all-core

# Actual optional reporting references are required rather than successful skips.
qualify-reporting:
	uv run --no-sync python -c 'import trade_study, arviz_stats.ecdf_utils'
	uv run --no-sync pytest tests/test_reporting.py

# Raw weights and optional native tail diagnostics; no missing-extra skips accepted.
qualify-unit-integration:
	uv run --no-sync python -c 'from arviz_stats.base import array_stats; import op_infer.integration'
	uv run --no-sync pytest tests/test_integration.py tests/test_importance_nodes.py tests/test_mixtures.py tests/test_unit_integration_example.py tests/test_laplace.py tests/test_laplace_example.py tests/test_laplace_multistart.py tests/test_multistart_vignette.py tests/test_proposal_geometry.py tests/test_geometry_vignette.py tests/test_importance_tail.py

# Native predictive scoring and paired resampling are required, not skipped.
qualify-unit-refits:
	uv run --no-sync python -c 'import trade_study, scoringrules'
	uv run --no-sync pytest tests/test_loo.py

# Native versions, masking and guarded training/snapshot APIs must really execute.
qualify-sbi:
	uv run --no-sync python -c 'import torch, sbi; from op_infer.adapters._sbi_training import require_checkpoint_runtime; require_checkpoint_runtime()'
	uv run --no-sync pytest tests/test_sbi_npe.py tests/test_sbi_training.py tests/test_structural_sbi.py tests/test_npe_gaussian_reference.py tests/test_cohort.py::test_masked_npe_accepts_the_same_declaration

# Qualify hierarchical declaration/native-fit/reference examples explicitly.
qualify-hierarchy:
	uv run --no-sync python -c 'import jax, numpyro, arviz_stats, trade_study'
	uv run --no-sync pytest tests/test_hierarchy.py tests/test_correlated_hierarchy.py tests/test_hierarchical_examples.py
# Native power-scaling kernels and independent analytic Gaussian references.
qualify-sensitivity:
	uv run --no-sync python -c 'import arviz_stats, trade_study'
	uv run --no-sync pytest tests/test_power_sensitivity.py tests/test_data_sbc.py

# Require the released physical-measure and native derivative stack.
qualify-static-field:
	uv run --no-sync python -c 'import op_system, op_engine, jax, numpyro'
	uv run --no-sync pytest tests/test_static_field_refinement.py

# Native PSIS sign/predictive references and retained failed-attempt recovery.
qualify-psis:
	uv run --no-sync python -c 'import arviz_stats'
	uv run --no-sync pytest tests/test_psis_recovery.py

# All native cohort paths must execute, including both estimators.
qualify-cohort:
	uv run --no-sync python -c 'import jax, torch, numpyro, sbi'
	uv run --no-sync python -m scripts.require_no_skips tests/test_cohort.py src/op_infer/cohort.py

# CPU generic-array conformance; distributions retain native-library lowerings.
qualify-strict:
	uv sync --dev --group strict
	uv run --no-sync python -c 'import array_api_strict'
	uv run --no-sync python -m scripts.require_no_skips tests/test_array_api_strict.py

# Manufactured held-out composition only; no trajectory, model fit or native draw.
qualify-synthetic-heldout:
	uv run --no-sync python -c 'import jax, numpyro, op_system, torch, sbi, arviz_base, trade_study'
	uv run --no-sync python -m scripts.require_no_skips tests/test_synthetic_heldout_contracts.py tests/test_synthetic_heldout_observation.py
