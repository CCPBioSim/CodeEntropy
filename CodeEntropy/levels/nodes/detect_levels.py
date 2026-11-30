"""Detect hierarchy levels present for each molecule in the reduced universe.

This module defines a static DAG node responsible for determining which
hierarchical levels (united_atom, residue, polymer) apply to each molecule.
"""

from __future__ import annotations

from typing import Any

from CodeEntropy.levels.hierarchy import HierarchyBuilder

SharedData = dict[str, Any]
Levels = list[list[str]]


class DetectLevelsNode:
    """Static node that determines hierarchy levels per molecule.

    Produces:
        shared_data["levels"]
        shared_data["complex_list"]
    """

    def __init__(self) -> None:
        """Initialize the node with a HierarchyBuilder helper."""
        self._hierarchy = HierarchyBuilder()

    def run(self, shared_data: SharedData) -> dict[str, Any]:
        """Detect levels and store results in shared_data.

        Args:
            shared_data: Shared data dictionary. Requires:
                - "reduced_universe"

        Returns:
            Dict containing:
                - "levels": List of levels per molecule.
                - "number_molecules": Total molecule count.

        Raises:
            KeyError: If required keys are missing.
        """
        universe = shared_data["reduced_universe"]
        complexes = shared_data["args"].complexes

        complex_list, levels = self._detect_levels(universe, complexes)

        shared_data["levels"] = levels
        shared_data["complex_list"] = complex_list

        return {
            "levels": levels,
            "complex_list": complex_list,
        }

    def _detect_levels(self, universe: Any, complexes) -> tuple[int, Levels]:
        """Delegate level detection to HierarchyBuilder.

        Args:
            universe: Reduced MDAnalysis universe.

        Returns:
            Tuple of molecule count and levels list.
        """
        return self._hierarchy.select_levels(universe, complexes)
