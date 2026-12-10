"""Render frozen geometry controls and verify all plotted raw importance values."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from development_geometry import POLICIES, SCENARIOS, initial_mixture, target
from illustration_artifacts import IllustrationData, build_artifacts
from scipy.special import logsumexp
from scipy.stats import norm

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


def _freeze(native: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((native / "plan.json").read_text())
    producer = Path(__file__).with_name("development_geometry.py")
    if plan["source_sha256"] != hashlib.sha256(producer.read_bytes()).hexdigest():
        msg = "Native producer differs from current source"
        raise ValueError(msg)
    for receipt in ("plan", "report", "attempts", "result", "development-attempts"):
        shutil.copyfile(
            native / (receipt + ".json"), output / ("native-" + receipt + ".json")
        )
    reports = json.loads((native / "report.json").read_text())
    for report in reports:
        name, policy = report["scenario"], report["policy"]
        _initial, means, scales, _box = initial_mixture(name)
        if report["frozen_mixture"] is None or report["estimated_evaluations"] != 4:
            msg = (
                "Retain this failed run; illustrated fixture requires "
                "four estimated banks per row"
            )
            raise ValueError(msg)
        if policy.startswith("geometry"):
            parameters = np.load(native / name / policy / "native-parameters.npy")
            size = len(means)
            means = parameters[size + 1 : 2 * size + 1].reshape(-1, 1)
            scales = np.exp(parameters[2 * size + 1 :]).reshape(-1, 1)
        values = {
            "means": means,
            "scales": scales,
            "weights": np.array(report["frozen_mixture"]["weights"]),
        }
        for replicate in range(4):
            source = native / name / f"{policy}-evaluation-{replicate}"
            for field, file in (
                ("nodes", "nodes"),
                ("target", "target"),
                ("q", "mixture"),
                ("logw", "log-weights"),
            ):
                values[f"{field}_{replicate}"] = np.load(source / (file + ".npy"))
        save_named = cast("Callable[..., None]", np.savez_compressed)
        save_named(output / f"{name}-{policy}.npz", **values)


def _read(
    output: Path,
) -> tuple[list[dict[str, object]], dict[str, dict[str, NDArray[np.float64]]]]:
    plan = json.loads((output / "native-plan.json").read_text())
    producer = Path(__file__).with_name("development_geometry.py")
    root = producer.parents[1] / "src/op_infer"
    if plan["source_sha256"] != hashlib.sha256(
        producer.read_bytes()
    ).hexdigest() or any(
        digest != hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name, digest in plan["source_modules"].items()
    ):
        msg = "Regenerate the illustrated native bank from the current sources"
        raise ValueError(msg)
    reports = json.loads((output / "native-report.json").read_text())
    expected = {(s, p) for s in SCENARIOS for p in POLICIES}
    if (
        len(reports) != 16
        or {(r["scenario"], r["policy"]) for r in reports} != expected
    ):
        msg = "Exactly sixteen declared policy rows required"
        raise ValueError(msg)
    panels = {}
    for report in reports:
        name, policy = report["scenario"], report["policy"]
        with np.load(output / f"{name}-{policy}.npz") as native:
            raw = {key: native[key] for key in native.files}
        fields = {"means", "scales", "weights"} | {
            f"{field}_{r}"
            for r in range(4)
            for field in ("nodes", "target", "q", "logw")
        }
        if set(raw) != fields or any(
            a.dtype.kind != "f" or not np.all(np.isfinite(a)) for a in raw.values()
        ):
            msg = "Complete finite real geometry and raw-bank fields required"
            raise ValueError(msg)
        if (
            raw["means"].ndim != 2
            or raw["means"].shape[1] != 1
            or raw["scales"].shape != raw["means"].shape
            or raw["weights"].shape != (len(raw["means"]) + 1,)
            or np.any(raw["scales"] <= 0)
            or np.any(raw["weights"] <= 0)
            or not np.isclose(raw["weights"].sum(), 1, rtol=0, atol=1e-10)
        ):
            msg = "Normalized diagonal geometry required"
            raise ValueError(msg)
        estimates = []
        for replicate in range(4):
            nodes = raw[f"nodes_{replicate}"]
            if nodes.shape != (2048, 1):
                msg = "Each plotted bank requires all 2048 planned draws"
                raise ValueError(msg)
            density = _density(nodes[:, 0], raw)
            known = target(name, nodes)
            np.testing.assert_allclose(
                raw[f"target_{replicate}"], known, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                raw[f"q_{replicate}"], density, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                raw[f"logw_{replicate}"], known - density, rtol=1e-12, atol=1e-12
            )
            estimates.append(
                float(np.exp(logsumexp(known - density) - np.log(len(nodes))))
            )
        np.testing.assert_allclose(
            estimates, report["estimates"], rtol=1e-12, atol=1e-12
        )
        if (
            report["planned_evaluations"] != 4
            or report["estimated_evaluations"] != 4
            or report["application_adequacy_admitted"] is not False
            or report["known_mode_control_passed"] != (name != "missed")
            or report["finite_second_moment_control_passed"] != (name != "heavy_tail")
        ):
            msg = "Complete denominators and failed negative-control gates required"
            raise ValueError(msg)
        grid = np.linspace(-10, 10, 1401)
        panels[f"{name}-{policy}"] = {
            "grid": np.round(grid, 12),
            "target": np.round(np.exp(target(name, grid[:, None])), 12),
            "proposal": np.round(np.exp(_density(grid, raw)), 12),
            "estimates": np.asarray(report["estimates"], dtype=np.float64),
        }
    return reports, panels


def _density(
    points: NDArray[np.float64], raw: dict[str, NDArray[np.float64]]
) -> NDArray[np.float64]:
    densities = [
        norm.logpdf(points, float(m[0]), float(s[0]))
        for m, s in zip(raw["means"], raw["scales"], strict=True)
    ]
    densities.append(norm.logpdf(points, 0, 4))
    return np.asarray(
        logsumexp(np.log(raw["weights"])[:, None] + np.stack(densities), axis=0)
    )


def _render(output: Path, panels: dict[str, dict[str, NDArray[np.float64]]]) -> None:
    mpl = importlib.import_module("matplotlib")
    mpl.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")
    plt.rcParams.update({"svg.hashsalt": "development-geometry", "font.size": 9})
    fig, axes = plt.subplots(4, 2, figsize=(10, 11), layout="constrained")
    colors = ("#777777", "#0072B2", "#009E73", "#D55E00")
    styles = ("--", "-.", "-", ":")
    labels = ("Fixed", "Weights", "Geometry CE", "Geometry second moment")
    for row, name in enumerate(SCENARIOS):
        panel = panels[f"{name}-fixed"]
        axes[row, 0].plot(
            panel["grid"], panel["target"], color="black", label="Known target"
        )
        for index, policy in enumerate(POLICIES):
            panel = panels[f"{name}-{policy}"]
            axes[row, 0].plot(
                panel["grid"],
                panel["proposal"],
                color=colors[index],
                linestyle=styles[index],
                label=labels[index],
            )
            axes[row, 1].scatter(
                index + np.linspace(-0.12, 0.12, 4),
                panel["estimates"],
                color=colors[index],
                marker=("o", "s", "^", "x")[index],
            )
        axes[row, 0].set(
            title=name.replace("_", " ").title(),
            xlabel="Integration coordinate x",
            ylabel="Density",
        )
        axes[row, 1].axhline(1, color="black", linestyle="--", lw=0.9)
        axes[row, 1].set(
            xticks=range(4),
            xticklabels=("Fixed", "Weights", "Geom CE", "Geom 2nd"),
            ylabel="Raw integral estimate",
            title="All four independent evaluation banks",
        )
        if name == "heavy_tail":
            axes[row, 0].set_yscale("log")
            axes[row, 0].set_ylim(1e-5, 1)
            axes[row, 0].set_ylabel("Density (log scale)")
        for axis in axes[row]:
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.savefig(output / "figure.svg", metadata={"Date": None})
    svg = output / "figure.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    fig.savefig(output / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    """Freeze a fresh native run, render, or verify without Matplotlib."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--native-directory", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/assets/development-geometry",
    )
    args = parser.parse_args()
    if args.native_directory is not None:
        if args.check:
            parser.error("--check cannot change the frozen bank")
        _freeze(args.native_directory, args.output)
    reports, panels = _read(args.output)
    table = (
        "| Target / policy | Banks | Fit calls | Fit seconds | Evaluation seconds |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
    )
    for report in reports:
        table += (
            f"| {report['scenario']} / {report['policy']} | 4/4 | "
            f"{report['fit_objective_calls']} | "
            f"{report['construction_seconds']:.4f} | "
            f"{report['evaluation_seconds']:.4f} |\n"
        )
    sources = [
        Path(__file__),
        Path(__file__).with_name("development_geometry.py"),
        *(
            Path(__file__).parents[1] / "src/op_infer" / name
            for name in ("proposal_geometry.py", "mixtures.py", "integration.py")
        ),
        *sorted(args.output.glob("*.npz")),
        *sorted(args.output.glob("native-*.json")),
    ]
    build_artifacts(
        args.output,
        IllustrationData(
            table,
            {
                name: {key: values.tolist() for key, values in panel.items()}
                for name, panel in panels.items()
            },
        ),
        sources,
        lambda output: _render(output, panels),
        check=args.check,
    )


if __name__ == "__main__":
    main()
