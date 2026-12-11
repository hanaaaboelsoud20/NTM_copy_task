"""
Educational demonstration inspired by the Copy Task discussed in:
"A Review on Neural Turing Machine (NTM)", SN Computer Science, 2020.

IMPORTANT:
This is NOT a trained Neural Turing Machine and NOT an LSTM-vs-NTM experiment.
It is a small deterministic simulation illustrating the role of external,
addressable memory in copying sequences of arbitrary tested lengths.
"""

from dataclasses import dataclass, field
from random import Random
from typing import List


@dataclass
class FixedWindowMemory:
    """A simple baseline with a fixed storage capacity."""
    capacity: int

    def copy(self, sequence: List[int]) -> List[int]:
        # The baseline can only retain the first `capacity` symbols.
        stored = sequence[: self.capacity]
        return stored.copy()


@dataclass
class ExternalMemory:
    """
    Simplified external memory:
    - write: store each input symbol in a memory cell
    - read: retrieve cells in their original order
    This models the memory idea, not the neural controller/addressing
    mechanism of a full NTM.
    """
    cells: List[int] = field(default_factory=list)

    def write(self, sequence: List[int]) -> None:
        self.cells = []
        for position, symbol in enumerate(sequence):
            if symbol not in (0, 1):
                raise ValueError("The demo expects binary symbols: 0 or 1.")
            # Each list index acts as a memory address.
            self.cells.append(symbol)

    def read(self) -> List[int]:
        return [self.cells[address] for address in range(len(self.cells))]

    def copy(self, sequence: List[int]) -> List[int]:
        self.write(sequence)
        return self.read()


def make_binary_sequence(length: int, rng: Random) -> List[int]:
    return [rng.randint(0, 1) for _ in range(length)]


def exact_match(expected: List[int], actual: List[int]) -> bool:
    return expected == actual


def run_experiment() -> None:
    rng = Random(7)
    fixed_capacity = 10
    baseline = FixedWindowMemory(capacity=fixed_capacity)
    external_memory = ExternalMemory()

    test_lengths = [5, 10, 15, 20, 50, 100]

    print("COPY TASK: Fixed-window memory vs. expandable external memory")
    print("-" * 76)
    print(f"{'Length':>8} | {'Fixed-window exact match':>25} | {'External-memory exact match':>27}")
    print("-" * 76)

    for length in test_lengths:
        sample = make_binary_sequence(length, rng)

        baseline_output = baseline.copy(sample)
        memory_output = external_memory.copy(sample)

        baseline_ok = exact_match(sample, baseline_output)
        memory_ok = exact_match(sample, memory_output)

        print(f"{length:>8} | {str(baseline_ok):>25} | {str(memory_ok):>27}")

    print("\nDETAILED EXAMPLE")
    sample = [1, 0, 1, 1, 0, 0, 1]
    result = external_memory.copy(sample)
    print("Input: ", sample)
    print("Output:", result)
    print("Exact match:", exact_match(sample, result))

    print("\nINTERPRETATION")
    print(f"- The fixed-window baseline stores at most {fixed_capacity} symbols.")
    print("- The expandable memory stores and retrieves all tested symbols.")
    print("- This demonstrates a memory-capacity idea, not learned NTM behavior.")
    print("- A full NTM would require a neural controller, differentiable read/write")
    print("  operations, addressing weights, and training (e.g., gradient descent).")


if __name__ == "__main__":
    run_experiment()
