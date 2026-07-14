"""Module with the double selection distimation logic."""

from __future__ import annotations
from functools import reduce
from operator import xor

import numpy as np
import stim

import graph_state.graph_state as gs
from graph_state.array_helper import probabilistic_select_rows


class DoubleSelectionGraphState(gs.GraphState):
    """Graph state class that performs the double selection distimation."""

    def __init__(self, n: int, graph_type="complete", edges: list[tuple[int, int]] = None) -> DoubleSelectionGraphState:
        """Initialize the graph state and checks if it's two-colorable."""
        super().__init__(n, graph_type, edges)

        # Check that graph is two-colorable, and define groups
        is_two_colorable, group_mask = self.graph.is_bipartite(return_types=True)

        if not is_two_colorable:
            raise ValueError("Graph is not two-colorable!")

        self.group_a = np.arange(self.n)[group_mask]
        self.group_b = np.arange(self.n)[[not i for i in group_mask]]

    def get_double_selection_circuit(self) -> stim.Circuit:
        """Construct the double selection circuit."""
        sampling_circuit = stim.Circuit(
            # CNOT0,1 for copies from Group A
            f"CX {' '.join([f'{i} {i + self.n}' for i in self.group_a])}\n"

            # CNOT1,0 for copies from Group B
            f"CX {' '.join([f'{i + self.n} {i}' for i in self.group_b])}\n"

            # BELL2,1 for copies from Group A
            f"CX {' '.join([f'{i + 2 * self.n} {i + self.n}' for i in self.group_a])}\n"
            f"H {' '.join([str(i + 2 * self.n) for i in self.group_a])}\n"
    
            # BELL1,2 for copies from Group B
            f"CX {' '.join([f'{i + self.n} {i + 2 * self.n}' for i in self.group_b])}\n"
            f"H {' '.join([str(i + self.n) for i in self.group_b])}\n"

            # these CX's and X are for measuring YY
            f"CX {' '.join([f'{self.n + i} {3 * self.n + i}' for i in range(self.n)])}\n"
            f"CX {' '.join([f'{2 * self.n + i} {3 * self.n + i}' for i in range(self.n)])}\n"
            f"X {' '.join(map(str,range(3 * self.n, 4 * self.n)))}\n"

            # Measure the remaining state to check the fidelity
            f"CZ {' '.join(
                [
                    f'{u} {v}'
                    for u in range(self.n)
                    for v in range(u + 1, self.n) if self.adj_mat[u][v]
                ]
            )}\n"
            f"H {' '.join([str(i) for i in range(self.n)])}\n"

            f"MZ {' '.join(map(str, range(4 * self.n)))}\n"
        )

        return sampling_circuit


def sample_multipartite_distillation_with_double_selection(
    g: DoubleSelectionGraphState,
    error_model: str,
    fidelity: float,
    shots: int,
    seed: int = None,
) -> np.ndarray:
    """Compile and sample the double selection distillation circuit."""
    if error_model != "depolarizing":
        circuit = (
            g.get_graph_state_circuit(0) +
            g.get_graph_state_circuit(g.n) +
            g.get_graph_state_circuit(2 * g.n)
        )
        circuit += (
            g.get_noise_circuit(fidelity, error_model, 0) +
            g.get_noise_circuit(fidelity, error_model, g.n) +
            g.get_noise_circuit(fidelity, error_model, 2 * g.n)
        )
        circuit += g.get_double_selection_circuit()
        return circuit.compile_sampler(seed=seed).sample(shots)

    # In this case, error model is depolarizing, so we must build 8 circuits
    base_circ = (
        g.get_graph_state_circuit(0) +
        g.get_graph_state_circuit(g.n) +
        g.get_graph_state_circuit(2 * g.n)
    )
    bell_circ = g.get_double_selection_circuit()

    error_circuits = [
        stim.Circuit(),
        g.get_noise_circuit(fidelity, "fully-dephased", 0),
        g.get_noise_circuit(fidelity, "fully-dephased", g.n),
        g.get_noise_circuit(fidelity, "fully-dephased", 2 * g.n),
        (
            g.get_noise_circuit(fidelity, "fully-dephased", 0) +
            g.get_noise_circuit(fidelity, "fully-dephased", g.n)
        ),
        (
            g.get_noise_circuit(fidelity, "fully-dephased", 0) +
            g.get_noise_circuit(fidelity, "fully-dephased", 2 * g.n)
        ),
        (
            g.get_noise_circuit(fidelity, "fully-dephased", g.n) +
            g.get_noise_circuit(fidelity, "fully-dephased", 2 * g.n)
        ),
        g.get_noise_circuit(fidelity, "fully-dephased", 0) +
        g.get_noise_circuit(fidelity, "fully-dephased", g.n) +
        g.get_noise_circuit(fidelity, "fully-dephased", 2 * g.n),
    ]

    circuits = [
        base_circ + error_circuit + bell_circ
        for error_circuit in error_circuits
    ]
    samples = [c.compile_sampler(seed=seed).sample(shots) for c in circuits]

    N = 2 ** g.n
    p = fidelity - (1 - fidelity) / (N - 1)

    samples = probabilistic_select_rows(
        samples,
        (
            [p ** 3] +
            [p ** 2 * (1 - p)] * 3 +
            [p * (1 - p) ** 2] * 3 +
            [(1 - p) ** 3]
        ),
        seed=seed,
    )
    return samples


def compute_distillation_fidelity(
    g: DoubleSelectionGraphState, samples: np.ndarray
) -> float:
    """Compute the fidelity of the distilled state."""
    n_valid_samples = 0
    correct_outcomes = 0

    for sample in samples:
        sample_is_valid = True

        for i in g.group_a:
            bits = [2 * g.n + i] + [2 * g.n + j for j in g.graph.neighbors(i)]
            outputs_to_check = [sample[j] for j in bits]
            if reduce(xor, outputs_to_check):
                sample_is_valid = False

        for i in g.group_b:
            bits = [g.n + i] + [g.n + j for j in g.graph.neighbors(i)]
            outputs_to_check = [sample[j] for j in bits]
            if reduce(xor, outputs_to_check):
                sample_is_valid = False
    
        if sample_is_valid:
            n_valid_samples += 1
            if not any(sample[:g.n]):
                correct_outcomes += 1

    return correct_outcomes / n_valid_samples


def prepare_outcomes_for_bsqn(
    g: DoubleSelectionGraphState, samples: np.ndarray
) -> np.ndarray:
    """Prepare the outcomes for the BSQN post-processing."""
    cols_first = [g.n + i for i in g.group_a]
    cols_second = [g.n + j for j in cols_first]
    samples[:, cols_first + cols_second] = samples[:, cols_second + cols_first]
    return np.packbits(samples[:, g.n:4 * g.n], bitorder="little", axis=1)


def get_error_stabilizers_indices(g: DoubleSelectionGraphState) -> np.ndarray:
    """Compute indices to retrieve the damping factors."""
    group_b = np.array(g.group_b)
    num_error_generators = len(group_b)
    powers_of_2_for_selection = 2 ** np.arange(num_error_generators)
    indices = []

    for i in range(1, 1 << num_error_generators):
        selection_mask = (i & powers_of_2_for_selection) != 0
        selected_generators = group_b[selection_mask]
        indices.append(int(np.sum(2 ** selected_generators)))

    return np.array(indices)


def correct_damping(
    g: DoubleSelectionGraphState, exps: np.array, indices: np.array
) -> np.array:
    """Apply the damping correction factor to each element in exps."""
    bitmask = sum(2 ** i for i in g.group_b)
    exps = np.concatenate([np.array([1.0]), exps])
    for i in indices:   # TODO: Maybe kill this loop
        exps[(bitmask & np.arange(1 << g.n)) == i] /= np.cbrt(max(0, exps[i]))
    return exps[1:]
