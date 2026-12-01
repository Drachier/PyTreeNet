"""
Plot script for the gauge transformation application experiments.

This script plots the condition number of the inserted gauge transformations
against the truncation error of the SDC application, averaged over all bonds
and all seeds. Each desired bond dimension yields one line, distinguished by
both colour and linestyle. There is one subplot per bond dimension with
which the TTNS and TTNO were generated, where the number of subplots is
adapted to the data on the fly. A completely independent figure is produced
for each TTN structure (and each diagonal generation method).

Usage: python plot.py <data_directory> [<plot_directory>]
"""

from __future__ import annotations
import os
import sys

from numpy.typing import NDArray
import numpy as np
import matplotlib.pyplot as plt

# Make the simulation script in the same folder importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pytreenet.random.random_matrices import DiagonalGaugeGenerationMethod
from pytreenet.special_ttn.special_states import TTNStructure
from pytreenet.time_evolution.results import Results
from pytreenet.util.experiment_util.metadata_file import MetadataFilter
from pytreenet.util.plotting.configuration import (DocumentStyle,
                                                   config_matplotlib_to_latex,
                                                   set_size)
from pytreenet.util.plotting.line_config import LineConfig, StyleOption
from pytreenet.util.plotting.plotables.standard_plottable import StandardPlottable
from pytreenet.util.plotting.plotables.multiplot import (
    multiple_conv_from_multiple_standard)

from sim_script import (GaugeApplicationParams,
                        CONDITION_NUMBER_ID,
                        TRUNC_ERROR_ID)

# Colours and linestyles used to distinguish the desired bond dimensions.
# Custom dash patterns are included so that enough distinct linestyles are
# available for the lines to differ from each other in both colour and
# linestyle (for up to min(len(COLORS), len(LINESTYLES)) lines).
COLORS = StyleOption.COLOR.map_range()
LINESTYLES = ("solid", "dashed", "dotted", "dashdot",
              (0, (1, 1)), (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (5, 5, 1, 5)))


def extract_cond_vs_avg_err(result: Results
                            ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Extracts the condition number vs. error data from the simulation results,
    averaging the error over all bonds for each condition number.

    Args:
        result (Results): The simulation results containing the condition
            numbers and truncation errors.

    Returns:
        tuple[NDArray[np.floating], NDArray[np.floating]]: The unique
            condition numbers and the corresponding errors averaged over
            all bonds.
    """
    cond_numbers = result.operator_result(CONDITION_NUMBER_ID)
    errors = result.operator_result(TRUNC_ERROR_ID)
    # The results arrays have one more entry than was filled, which remains
    # zero. Drop it, as a condition number of zero is not meaningful.
    nonzero = cond_numbers > 0
    cond_numbers = cond_numbers[nonzero]
    errors = errors[nonzero]
    unique_conds, inverse = np.unique(cond_numbers, return_inverse=True)
    avg_errors = np.array([np.mean(errors[inverse == i])
                           for i in range(len(unique_conds))])
    return unique_conds, avg_errors


def load_data(data_dir: str) -> list[StandardPlottable]:
    """
    Loads all results from the data directory and averages the error over
    all bonds and all seeds for each condition number.

    Args:
        data_dir (str): The directory containing the data.

    Returns:
        list[StandardPlottable]: One plottable per parameter combination
            (except the seed), averaged over the seeds. The x values are the
            condition numbers, the y values the average errors.
    """
    md_filter = MetadataFilter()
    params_results = md_filter.load_valid_results_and_parameters(
        data_dir, parameter_class=GaugeApplicationParams, allow_non_exist=True)
    pltbs: list[StandardPlottable] = []
    for params, results in params_results:
        pltb = StandardPlottable.from_simulation_result(results, params,
                                                        extract_cond_vs_avg_err)
        # Tuples are stored as arrays in HDF5, which would break the
        # comparison of associated parameters, so convert back to a tuple.
        if "condition_numbers" in pltb.assoc_params:
            pltb.assoc_params["condition_numbers"] = tuple(
                pltb.assoc_params["condition_numbers"])
        pltbs.append(pltb)
    convs = multiple_conv_from_multiple_standard(pltbs, conv_param="seed",
                                                 allow_x_mismatch=True)
    return [conv.average_results() for conv in convs]


def group_by_figure(pltbs: list[StandardPlottable]
                    ) -> dict[tuple[str, int], list[StandardPlottable]]:
    """
    Groups the plottables by TTN structure and diagonal generation method,
    so that each group is plotted in its own completely independent figure.

    Args:
        pltbs (list[StandardPlottable]): The plottables to group.

    Returns:
        dict[tuple[str, int], list[StandardPlottable]]: A mapping from
            (structure, generation method) to the plottables of that group.
    """
    groups: dict[tuple[str, int], list[StandardPlottable]] = {}
    for pltb in pltbs:
        key = (pltb.assoc_params["structure"],
               pltb.assoc_params["diagonal_generation_method"])
        groups.setdefault(key, []).append(pltb)
    return groups


def build_line_config(index: int, desired_bond_dim: int) -> LineConfig:
    """
    Builds the line configuration for one desired bond dimension. Colour and
    linestyle are chosen such that different lines differ in both.

    Args:
        index (int): The index of the desired bond dimension in the sorted
            list of desired bond dimensions.
        desired_bond_dim (int): The desired bond dimension.

    Returns:
        LineConfig: The line configuration for the desired bond dimension.
    """
    lc = LineConfig()
    lc.color = COLORS[index % len(COLORS)]
    lc.linestyle = LINESTYLES[index % len(LINESTYLES)]
    lc.label = rf"$\chi_\mathrm{{des}}={desired_bond_dim}$"
    return lc


def plot_figure(pltbs: list[StandardPlottable],
                structure: str,
                method: int,
                save_path: str) -> None:
    """
    Plots the condition number against the average error for one TTN
    structure and one diagonal generation method. There is one subplot per
    bond dimension with which the TTNS and TTNO were generated (adapted to
    the data on the fly) and one line per desired bond dimension.

    Args:
        pltbs (list[StandardPlottable]): The plottables of this figure.
        structure (str): The value of the TTN structure.
        method (int): The value of the diagonal generation method.
        save_path (str): The path to save the plot to.
    """
    bond_dims = sorted({p.assoc_params["bond_dim"] for p in pltbs})
    desired_bond_dims = sorted({p.assoc_params["desired_bond_dim"] for p in pltbs})
    lookup = {(p.assoc_params["bond_dim"], p.assoc_params["desired_bond_dim"]): p
              for p in pltbs}
    num_subplots = len(bond_dims)
    config_matplotlib_to_latex(style=DocumentStyle.THESIS)
    size = set_size(width=DocumentStyle.THESIS, subplots=(1, num_subplots))
    fig, axs = plt.subplots(1, num_subplots, figsize=(size[0], size[1]))
    axs = np.atleast_1d(axs)
    for ax, bond_dim in zip(axs, bond_dims):
        for index, desired_bond_dim in enumerate(desired_bond_dims):
            pltb = lookup.get((bond_dim, desired_bond_dim))
            if pltb is None:
                continue
            pltb.line_config = build_line_config(index, desired_bond_dim)
            pltb.plot_on_axis(ax)
        ax.set_title(rf"$\chi_\mathrm{{gen}}={bond_dim}$")
        ax.set_xlabel("Condition number")
        ax.set_ylabel("Average error")
        ax.set_xscale("log")
        ax.set_yscale("log")
    axs[0].legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, format="pdf")
    plt.close(fig)


def main(data_dir: str, plot_dir: str) -> None:
    """
    Main function of the plotting script. Loads the data and produces one
    figure per TTN structure and diagonal generation method.

    Args:
        data_dir (str): The directory containing the data.
        plot_dir (str): The directory to save the plots to.
    """
    pltbs = load_data(data_dir)
    groups = group_by_figure(pltbs)
    for (structure, method), group in sorted(groups.items()):
        structure_enum = TTNStructure(structure)
        method_enum = DiagonalGaugeGenerationMethod(method)
        print(f"Plotting for structure: {structure_enum.value}, "
              f"generation method: {method_enum.name.lower()}")
        save_path = os.path.join(
            plot_dir,
            f"cond_vs_avg_err_{structure_enum.value}_"
            f"{method_enum.name.lower()}.pdf")
        plot_figure(group, structure, method, save_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot.py <data_directory> [<plot_directory>]")
        sys.exit(1)
    data_dir = sys.argv[1]
    plot_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(data_dir, "plots")
    main(data_dir, plot_dir)
