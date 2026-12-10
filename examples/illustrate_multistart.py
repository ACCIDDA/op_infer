"""Render retained multistart controls; --check verifies sources and raw formulas.

Native fitting is a separate fresh-directory command in multistart_proposals.py.
This renderer checks frozen raw nodes and densities, rather than rerunning timing
or expecting bit-identical optimizer behavior across dependency versions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from illustration_artifacts import IllustrationData, build_artifacts
from scipy.special import logsumexp
from scipy.stats import norm, t

if TYPE_CHECKING:
    from numpy.typing import NDArray


def _densities(
    points: NDArray[np.float64], raw: dict[str, NDArray[np.float64]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    shape = (-1,) + (1,) * points.ndim
    target = logsumexp(
        np.log(raw["weights"]).reshape(shape)
        + norm.logpdf(
            points, raw["means"].reshape(shape), raw["scales"].reshape(shape)
        ),
        axis=0,
    )
    local = norm.logpdf(
        points, raw["local_means"].reshape(shape), raw["local_scales"].reshape(shape)
    )
    components = np.concatenate(
        [local, (t.logpdf(points / 3, df=3) - np.log(3))[None, ...]]
    )
    proposal = logsumexp(
        np.log(raw["proposal_weights"]).reshape(shape) + components, axis=0
    )
    return np.asarray(target), np.asarray(proposal)


def _read(path: Path) -> dict[str, NDArray[np.float64]]:
    with np.load(path) as data:
        if any(data[name].dtype.kind != "f" for name in data.files):
            msg = "Retained illustration arrays must be real floating arrays"
            raise TypeError(msg)
        raw = {name: np.array(data[name], dtype=np.float64) for name in data.files}
    required = {
        "means",
        "scales",
        "weights",
        "local_means",
        "local_scales",
        "proposal_weights",
        "raw_nodes",
        "raw_targets",
        "raw_proposals",
        "estimates",
        "grid",
        "target",
        "proposal",
    }
    if set(raw) != required or any(not np.all(np.isfinite(a)) for a in raw.values()):
        msg = "Complete finite plot and evaluation arrays required"
        raise ValueError(msg)
    sizes = {
        "means": (3,),
        "scales": (3,),
        "weights": (3,),
        "raw_nodes": (8, 2048),
        "raw_targets": (8, 2048),
        "raw_proposals": (8, 2048),
        "estimates": (8,),
        "grid": (1401,),
        "target": (1401,),
        "proposal": (1401,),
    }
    if any(raw[key].shape != size for key, size in sizes.items()) or np.any(
        np.diff(raw["grid"]) <= 0
    ):
        msg = "Plot grid and complete planned bank shapes are invalid"
        raise ValueError(msg)
    scales, qweights = raw["local_scales"], raw["proposal_weights"]
    if (
        raw["local_means"].shape != scales.shape
        or scales.ndim != 1
        or qweights.shape != (len(scales) + 1,)
        or np.any(scales <= 0)
        or np.any(raw["scales"] <= 0)
        or np.any(qweights <= 0)
        or np.any(raw["weights"] <= 0)
        or not np.isclose(raw["weights"].sum(), 1)
        or not np.isclose(qweights.sum(), 1)
    ):
        msg = "Invalid retained normalized geometry"
        raise ValueError(msg)
    target, proposal = _densities(raw["raw_nodes"], raw)
    estimate = np.exp(logsumexp(target - proposal, axis=1) - np.log(2048))
    grid_target, grid_proposal = _densities(raw["grid"], raw)
    if (
        not np.allclose(target, raw["raw_targets"], atol=2e-10, rtol=1e-12)
        or not np.allclose(proposal, raw["raw_proposals"], atol=2e-10, rtol=1e-12)
        or not np.allclose(estimate, raw["estimates"], atol=1e-12, rtol=1e-12)
        or not np.allclose(np.exp(grid_target), raw["target"], atol=1e-14, rtol=1e-12)
        or not np.allclose(
            np.exp(grid_proposal), raw["proposal"], atol=1e-14, rtol=1e-12
        )
    ):
        msg = "Retained raw integral/whole-mixture/plot reference failed"
        raise ValueError(msg)
    return raw


def _registry(
    reports: list[dict[str, object]], panels: dict[str, dict[str, NDArray[np.float64]]]
) -> None:
    names = {
        scenario + suffix
        for scenario in ["separated", "unequal", "narrow"]
        for suffix in ["-complete", "-missed"]
    }
    if (
        set(panels) != names
        or len(reports) != 6
        or {r["name"] for r in reports} != names
    ):
        msg = "Exactly six declared panels and report entries required"
        raise ValueError(msg)
    for report in reports:
        name = str(report["name"])
        raw = panels[name]
        complete = name.endswith("-complete")
        statuses = ["retained", "excluded", "retained"] + (
            ["retained"] if complete else []
        )
        matched = [
            any(abs(mode - truth) < 0.2 for mode in raw["local_means"])
            for truth in raw["means"]
        ]
        estimates = np.asarray(report["estimates"], dtype=np.float64)
        if (
            estimates.shape != (8,)
            or len(raw["local_means"]) != (3 if complete else 2)
            or sum(matched) != (3 if complete else 2)
            or report["statuses"] != statuses
            or report["planned_starts"] != len(statuses)
            or report["known_modes"] != 3
            or report["retained_modes"] != sum(matched)
            or report["matched_known_modes"] != matched
            or report["known_mode_control_passed"] != all(matched)
            or report["planned_evaluations"] != 8
            or report["draws_per_evaluation"] != 2048
            or report["application_adequacy_admitted"] is not False
            or not np.allclose(estimates, raw["estimates"], atol=1e-12, rtol=1e-12)
        ):
            msg = (
                "Panel controls/denominators/mode statuses do not match retained arrays"
            )
            raise ValueError(msg)


def _render(output: Path, panels: dict[str, dict[str, NDArray[np.float64]]]) -> None:
    mpl = importlib.import_module("matplotlib")
    mpl.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")
    plt.rcParams.update({"svg.hashsalt": "op-infer-multistart", "font.size": 10})
    fig, axes = plt.subplots(3, 2, figsize=(9, 8.3), layout="constrained")
    for row, name in enumerate(["separated", "unequal", "narrow"]):
        full = panels[name + "-complete"]
        missed = panels[name + "-missed"]
        axes[row, 0].plot(
            full["grid"], full["target"], color="black", label="Known target"
        )
        axes[row, 0].plot(
            full["grid"],
            full["proposal"],
            color="#0072B2",
            linestyle="--",
            label="3 retained modes + defense",
        )
        axes[row, 0].plot(
            missed["grid"],
            missed["proposal"],
            color="#D55E00",
            linestyle=":",
            label="2 retained modes + defense",
        )
        axes[row, 0].set(
            xlabel="Integration coordinate x",
            ylabel="Normalized density",
            title=name.capitalize(),
        )
        for offset, raw, color, label in [
            (-0.12, full, "#0072B2", "Known-mode control passed"),
            (0.12, missed, "#D55E00", "Missed-mode control failed"),
        ]:
            axes[row, 1].scatter(
                np.arange(1, 9) + offset,
                raw["estimates"],
                color=color,
                marker="o" if offset < 0 else "x",
                label=label,
            )
        axes[row, 1].axhline(
            1, color="black", linestyle="--", label="Analytic integral = 1"
        )
        axes[row, 1].set(
            xlabel="Independent evaluation replicate",
            ylabel="Raw importance estimate",
            title="Fixed construction; all 8/8 banks shown",
            xticks=np.arange(1, 9),
        )
        for axis in axes[row]:
            axis.spines[["top", "right"]].set_visible(False)
            axis.legend(frameon=False, fontsize=7, loc="best")
    fig.savefig(output / "figure.svg", metadata={"Date": None})
    fig.savefig(output / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    """Validate frozen arrays, generate table, then render or check export identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/assets/multistart-proposals",
    )
    args = parser.parse_args()
    output = args.output
    files = sorted(output.glob("*.npz"))
    panels = {p.stem: _read(p) for p in files}
    receipt = json.loads((output / "native-source.json").read_text())
    producer = Path(__file__).with_name("multistart_proposals.py")
    constructor = Path(__file__).parents[1] / "src/op_infer/laplace.py"
    if (
        receipt["script_sha256"] != hashlib.sha256(producer.read_bytes()).hexdigest()
        or receipt["laplace_sha256"]
        != hashlib.sha256(constructor.read_bytes()).hexdigest()
    ):
        msg = "Regenerate the native bank from the current declared sources"
        raise ValueError(msg)
    reports = json.loads((output / "native-report.json").read_text())
    _registry(reports, panels)
    lines = [
        (
            "| Control | Starts / retained / excluded | Known modes | "
            "Banks / planned draws | Mean estimate | Construction (s) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        values = panels[report["name"]]
        lines.append(
            f"| {report['name']} | {report['planned_starts']} / "
            f"{report['retained_modes']} / {report['statuses'].count('excluded')} | "
            f"{report['retained_modes']}/3 | 8/8 / 16,384 | "
            f"{np.mean(values['estimates']):.5f} | "
            f"{report['construction_seconds']:.4f} |"
        )
    content = IllustrationData(
        "\n".join(lines) + "\n",
        {
            name: {
                key: values.tolist()
                for key, values in data.items()
                if key in {"grid", "target", "proposal", "estimates"}
            }
            for name, data in panels.items()
        },
    )
    sources = [
        Path(__file__),
        Path(__file__).with_name("multistart_proposals.py"),
        Path(__file__).parents[1] / "src/op_infer/laplace.py",
        *files,
        output / "native-report.json",
        output / "native-source.json",
        output / "refusal-and-saddle.json",
        output / "native-plan.json",
        output / "native-attempts.json",
        output / "native-result.json",
    ]
    build_artifacts(
        output, content, sources, lambda dest: _render(dest, panels), check=args.check
    )


if __name__ == "__main__":
    main()
