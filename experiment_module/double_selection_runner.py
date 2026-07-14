"""Experiment module with functions to test the double selection distimator."""

import multiprocessing as mp
import os
from functools import partial
from itertools import product
from typing import Iterable

import numpy as np
import tqdm

import graph_state.double_selection as ds
import graph_state.graph_state as gs


def _double_selection_bsqn_worker(
    combination: tuple,
    num_repeats: int,
    output_dir: str,
    overwrite: bool,
    compute_distillation_fidelity: bool = False,
) -> str:
    # Unpack the combination tuple
    g, err, fid, shots = combination

    # Construct filename and check for overwrite
    filename_diags = f"ds_diags_{g.n}q_F{fid:.3f}_err_{err}_shots_{shots}.npy"
    filepath_diags = os.path.join(output_dir, filename_diags)

    filename_fids = f"ds_fids_{g.n}q_F{fid:.3f}_err_{err}_shots_{shots}.npy"
    filepath_fids = os.path.join(output_dir, filename_fids)

    if not overwrite and os.path.exists(filepath_diags):
        if not compute_distillation_fidelity:
            return f"Skipped (exists): {filename_diags}"
        if os.path.exists(filepath_fids):
            return f"Skipped (exists): {filename_diags} & {filename_fids}"

    actual_shots = shots // 3
    bell_samples = ds.sample_multipartite_distillation_with_double_selection(
        g, err, fid, actual_shots * num_repeats, seed=num_repeats
    )
    samples_split = np.split(bell_samples, num_repeats)

    all_diags_for_combo = []
    all_fidelities_for_combo = []

    for samples in samples_split:
        if compute_distillation_fidelity:
            all_fidelities_for_combo.append(
                ds.compute_distillation_fidelity(g, samples)
            )

        samples = ds.prepare_outcomes_for_bsqn(g, samples)

        exps = np.array(
            [
                gs.expectation_value_of_observables_from_bell_bitpacked(
                    np.packbits(stab, bitorder="little"), samples
                ) for stab in g.generate_all_int_stabilizers()
            ]
        )

        # Compute the normalization factors K
        indices = ds.get_error_stabilizers_indices(g)
        exps = ds.correct_damping(g, exps, indices)

        sqrt_exps_safe = np.sqrt(np.maximum(0, exps))
        diags = gs.get_diagonals_from_all_stabilizer_observables(g, sqrt_exps_safe)
        all_diags_for_combo.append(diags)

    stacked_diags = np.array(all_diags_for_combo) # Shape (num_repeats, number_of_diagonals)

    np.save(filepath_diags, stacked_diags)
    if compute_distillation_fidelity:
        np.save(filepath_fids, np.array(all_fidelities_for_combo))

    return f"Saved ({stacked_diags.shape}): {filepath_diags}"


def double_selection_distillation_with_bsqn_experiment(
    graphs: ds.DoubleSelectionGraphState | Iterable[ds.DoubleSelectionGraphState],
    err_model: str | Iterable[str],
    fidelity: float | Iterable[float],
    num_shots: int | Iterable[int],
    num_repeats: int,
    output_dir: str,
    overwrite: bool,
    compute_distillation_fidelity: bool = False,
) -> None:
    # Normalize all inputs to be lists
    graphs_list = [graphs] if isinstance(graphs, gs.GraphState) else list(graphs)
    err_models = [err_model] if isinstance(err_model, str) else list(err_model)
    fidelities = [fidelity] if isinstance(fidelity, (float, int)) else list(fidelity)
    shots_list = [num_shots] if isinstance(num_shots, int) else list(num_shots)

    # Create the directory for saving results
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving experiment data to: '{output_dir}/'")

    # Create all combinations of the parameters
    combinations = list(product(graphs_list, err_models, fidelities, shots_list))
    
    print(f"Starting Double Selection experiment for {len(graphs_list)} graph(s), "
          f"{len(err_models)} error model(s), {len(fidelities)} fidelity value(s), "
          f"{len(shots_list)} shot setting(s), and {num_repeats} trials.")
    print(f"Total combinations (jobs) to run: {len(combinations)}")

    # Set up the partial function for the worker
    worker_partial = partial(
        _double_selection_bsqn_worker,
        num_repeats=num_repeats,
        output_dir=output_dir,
        overwrite=overwrite,
        compute_distillation_fidelity=compute_distillation_fidelity,
    )
    
    # Set up and run the multiprocessing pool
    num_processes = max(1, os.cpu_count() - 2) # Leave some cores free
    print(f"Running on {num_processes} processes...")

    results = []
    with mp.Pool(processes=num_processes) as pool:
        for result in tqdm.tqdm(
            pool.imap_unordered(worker_partial, combinations),
            total=len(combinations),
            desc="Running Experiments",
        ):
            results.append(result)
