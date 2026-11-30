"""Initialize covariance accumulators.

This module defines a LevelDAG static node that allocates all per-frame reduction
accumulators (means) and counters used by downstream frame processing.

The node owns only initialization concerns (single responsibility):
- create group-id <-> index mappings
- allocate force/torque covariance mean containers
- allocate optional combined force-torque (FT) mean containers
- allocate per-level frame counters

The structure created here is treated as the canonical storage layout for the
rest of the pipeline.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

import numpy as np

SharedData = MutableMapping[str, Any]


@dataclass(frozen=True)
class GroupIndex:
    """Bidirectional mapping between group ids and contiguous indices."""

    group_id_to_index: dict[int, int]
    index_to_group_id: list[int]


@dataclass(frozen=True)
class CovarianceAccumulators:
    """Container for covariance mean accumulators and frame counters."""

    force_covariances: dict[str, Any]
    torque_covariances: dict[str, Any]
    frame_counts: dict[str, Any]
    forcetorque_covariances: dict[str, Any]
    forcetorque_counts: dict[str, Any]


class InitCovarianceAccumulatorsNode:
    """Allocate accumulators and counters for per-frame reductions.

    Produces the following keys in `shared_data`:

    Canonical mean accumulators:
        - force_covariances: {"ua": dict, "residue": list, "polymer": list,
                               "complex": list}
        - torque_covariances: {"ua": dict, "residue": list, "polymer": list,
                                   "complex": list}
        - forcetorque_covariances: {"residue": list, "polymer": list,
                                   "complex": list}  (6N x 6N means)

    Counters:
        - frame_counts: {"ua": dict, "residue": np.ndarray[int],
           "polymer": np.ndarray[int], "complex": np.ndarray[int]}
        - forcetorque_counts: {"residue": np.ndarray[int], "polymer": np.ndarray[int],
             "complex": np.ndarray[int]}

    Group index mapping:
        - group_id_to_index: {group_id: index}
        - index_to_group_id: [group_id_by_index]
    """

    def run(self, shared_data: dict[str, Any]) -> dict[str, Any]:
        """Initialize and attach all accumulator structures into shared_data.

        Args:
            shared_data: Shared pipeline dictionary. Must contain "groups".

        Returns:
            A dict of keys written into shared_data.

        Raises:
            KeyError: If "groups" is missing from shared_data.
        """
        groups = shared_data["groups"]
        group_index = self._build_group_index(groups)

        accumulators = self._build_accumulators(
            n_groups=len(group_index.index_to_group_id)
        )

        self._attach_to_shared_data(shared_data, group_index, accumulators)
        return self._build_return_payload(shared_data)

    @staticmethod
    def _build_group_index(groups: dict[int, Any]) -> GroupIndex:
        """Build deterministic mappings between group IDs and contiguous indices.

        Group IDs are sorted before indices are assigned, ensuring that the
        resulting mappings do not depend on dictionary insertion order.

        Args:
            groups: Mapping of group IDs to their members.

        Returns:
            Bidirectional mappings between group IDs and contiguous indices.
        """
        group_ids = sorted(groups)
        gid2i = {gid: index for index, gid in enumerate(group_ids)}

        return GroupIndex(
            group_id_to_index=gid2i,
            index_to_group_id=group_ids,
        )

    @staticmethod
    def _build_accumulators(n_groups: int) -> CovarianceAccumulators:
        """Allocate empty covariance means and counters.

        Args:
            n_groups: Number of molecule groups.

        Returns:
            CovarianceAccumulators containing allocated containers.
        """
        force_cov = {
            "ua": {},
            "residue": [None] * n_groups,
            "polymer": [None] * n_groups,
            "complex": [None] * n_groups,
        }
        torque_cov = {
            "ua": {},
            "residue": [None] * n_groups,
            "polymer": [None] * n_groups,
            "complex": [None] * n_groups,
        }

        frame_counts = {
            "ua": {},
            "residue": np.zeros(n_groups, dtype=int),
            "polymer": np.zeros(n_groups, dtype=int),
            "complex": np.zeros(n_groups, dtype=int),
        }

        forcetorque_cov = {
            "residue": [None] * n_groups,
            "polymer": [None] * n_groups,
            "complex": [None] * n_groups,
        }
        forcetorque_counts = {
            "residue": np.zeros(n_groups, dtype=int),
            "polymer": np.zeros(n_groups, dtype=int),
            "complex": np.zeros(n_groups, dtype=int),
        }

        return CovarianceAccumulators(
            force_covariances=force_cov,
            torque_covariances=torque_cov,
            frame_counts=frame_counts,
            forcetorque_covariances=forcetorque_cov,
            forcetorque_counts=forcetorque_counts,
        )

    @staticmethod
    def _attach_to_shared_data(
        shared_data: SharedData, group_index: GroupIndex, acc: CovarianceAccumulators
    ) -> None:
        """Attach canonical structures to shared_data.

        Args:
            shared_data: Shared pipeline dictionary.
            group_index: GroupIndex object.
            acc: CovarianceAccumulators object.
        """
        shared_data["group_id_to_index"] = group_index.group_id_to_index
        shared_data["index_to_group_id"] = group_index.index_to_group_id

        shared_data["force_covariances"] = acc.force_covariances
        shared_data["torque_covariances"] = acc.torque_covariances
        shared_data["frame_counts"] = acc.frame_counts

        shared_data["forcetorque_covariances"] = acc.forcetorque_covariances
        shared_data["forcetorque_counts"] = acc.forcetorque_counts

    @staticmethod
    def _build_return_payload(shared_data: SharedData) -> dict[str, Any]:
        """Build the return payload containing initialized keys.

        Args:
            shared_data: Shared pipeline dictionary.

        Returns:
            Dict of keys to values that were set in shared_data.
        """
        return {
            "group_id_to_index": shared_data["group_id_to_index"],
            "index_to_group_id": shared_data["index_to_group_id"],
            "force_covariances": shared_data["force_covariances"],
            "torque_covariances": shared_data["torque_covariances"],
            "frame_counts": shared_data["frame_counts"],
            "forcetorque_covariances": shared_data["forcetorque_covariances"],
            "forcetorque_counts": shared_data["forcetorque_counts"],
        }
