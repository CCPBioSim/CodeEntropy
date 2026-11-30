"""Task and worker-side helpers for frame-chunk execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from CodeEntropy.levels.graph.frame_dag import FrameGraph
from CodeEntropy.levels.neighbors import Neighbors

FRAME_WORKER_EXCLUDED_SHARED_KEYS = {
    "force_covariances",
    "torque_covariances",
    "forcetorque_covariances",
    "frame_counts",
    "forcetorque_counts",
    "neighbor_totals",
    "neighbor_samples",
    "n_frames",
    "entropy_manager",
    "run_manager",
    "reporter",
    "dask_client",
}


@dataclass(frozen=True)
class FrameChunkTask:
    """MAP-stage input for a chunk of selected trajectory frames."""

    chunk_index: int
    frame_indices: tuple[int, ...]


@dataclass
class CovarianceChunkPartial:
    """Compact, mergeable covariance partial for one frame chunk."""

    force: dict[str, dict[Any, Any]] = field(
        default_factory=lambda: {"ua": {}, "residue": {}, "polymer": {}, "complex": {}}
    )
    torque: dict[str, dict[Any, Any]] = field(
        default_factory=lambda: {"ua": {}, "residue": {}, "polymer": {}, "complex": {}}
    )
    frame_counts: dict[str, dict[Any, int]] = field(
        default_factory=lambda: {"ua": {}, "residue": {}, "polymer": {}, "complex": {}}
    )
    forcetorque: dict[str, dict[Any, Any]] = field(
        default_factory=lambda: {"residue": {}, "polymer": {}, "complex": {}}
    )
    forcetorque_counts: dict[str, dict[Any, int]] = field(
        default_factory=lambda: {"residue": {}, "polymer": {}, "complex": {}}
    )


@dataclass(frozen=True)
class FrameChunkResult:
    """MAP-stage output for a completed frame chunk."""

    chunk_index: int
    covariance_partial: CovarianceChunkPartial
    neighbor_totals: dict[int, int]
    neighbor_samples: dict[int, int]
    frame_indices: tuple[int, ...]


def make_frame_worker_shared_data(shared_data: dict[str, Any]) -> dict[str, Any]:
    """Build the worker-visible subset of shared workflow data.

    Args:
        shared_data: Full parent-side shared workflow data.

    Returns:
        A shallow copy excluding parent-owned accumulators, reporting objects, and
        Dask client state.
    """
    return {
        key: value
        for key, value in shared_data.items()
        if key not in FRAME_WORKER_EXCLUDED_SHARED_KEYS
    }


def incremental_mean_value(old: Any, new: Any, n: int) -> Any:
    """Update a worker-local running mean.

    Args:
        old: Existing running mean, or ``None`` for the first sample.
        new: New sample to incorporate.
        n: One-based sample count after adding ``new``.

    Returns:
        The updated running mean value.
    """
    if old is None:
        return new.copy() if hasattr(new, "copy") else new
    return old + (new - old) / float(n)


def reduce_frame_covariance_into_partial(
    partial: CovarianceChunkPartial,
    frame_out: dict[str, Any],
) -> None:
    """Reduce one frame covariance payload into a chunk partial.

    Args:
        partial: Worker-local covariance partial mutated in place.
        frame_out: Frame covariance payload with force, torque, and optional
            force-torque sections.

    Raises:
        KeyError: If required force or torque sections are missing.
    """
    f_frame = frame_out["force"]
    t_frame = frame_out["torque"]

    for key, force_matrix in f_frame["ua"].items():
        partial.frame_counts["ua"][key] = partial.frame_counts["ua"].get(key, 0) + 1
        n = partial.frame_counts["ua"][key]
        partial.force["ua"][key] = incremental_mean_value(
            partial.force["ua"].get(key),
            force_matrix,
            n,
        )

    for key, torque_matrix in t_frame["ua"].items():
        if key not in partial.frame_counts["ua"]:
            partial.frame_counts["ua"][key] = partial.frame_counts["ua"].get(key, 0) + 1
        n = partial.frame_counts["ua"][key]
        partial.torque["ua"][key] = incremental_mean_value(
            partial.torque["ua"].get(key),
            torque_matrix,
            n,
        )

    for group_id, force_matrix in f_frame["residue"].items():
        partial.frame_counts["residue"][group_id] = (
            partial.frame_counts["residue"].get(group_id, 0) + 1
        )
        n = partial.frame_counts["residue"][group_id]
        partial.force["residue"][group_id] = incremental_mean_value(
            partial.force["residue"].get(group_id),
            force_matrix,
            n,
        )

    for group_id, torque_matrix in t_frame["residue"].items():
        if group_id not in partial.frame_counts["residue"]:
            partial.frame_counts["residue"][group_id] = (
                partial.frame_counts["residue"].get(group_id, 0) + 1
            )
        n = partial.frame_counts["residue"][group_id]
        partial.torque["residue"][group_id] = incremental_mean_value(
            partial.torque["residue"].get(group_id),
            torque_matrix,
            n,
        )

    for group_id, force_matrix in f_frame["polymer"].items():
        partial.frame_counts["polymer"][group_id] = (
            partial.frame_counts["polymer"].get(group_id, 0) + 1
        )
        n = partial.frame_counts["polymer"][group_id]
        partial.force["polymer"][group_id] = incremental_mean_value(
            partial.force["polymer"].get(group_id),
            force_matrix,
            n,
        )

    for group_id, torque_matrix in t_frame["polymer"].items():
        if group_id not in partial.frame_counts["polymer"]:
            partial.frame_counts["polymer"][group_id] = (
                partial.frame_counts["polymer"].get(group_id, 0) + 1
            )
        n = partial.frame_counts["polymer"][group_id]
        partial.torque["polymer"][group_id] = incremental_mean_value(
            partial.torque["polymer"].get(group_id),
            torque_matrix,
            n,
        )

    for group_id, force_matrix in f_frame["complex"].items():
        partial.frame_counts["complex"][group_id] = (
            partial.frame_counts["complex"].get(group_id, 0) + 1
        )
        n = partial.frame_counts["complex"][group_id]
        partial.force["complex"][group_id] = incremental_mean_value(
            partial.force["complex"].get(group_id),
            force_matrix,
            n,
        )

    for group_id, torque_matrix in t_frame["complex"].items():
        if group_id not in partial.frame_counts["complex"]:
            partial.frame_counts["complex"][group_id] = (
                partial.frame_counts["complex"].get(group_id, 0) + 1
            )
        n = partial.frame_counts["complex"][group_id]
        partial.torque["complex"][group_id] = incremental_mean_value(
            partial.torque["complex"].get(group_id),
            torque_matrix,
            n,
        )

    if "forcetorque" not in frame_out:
        return

    ft_frame = frame_out["forcetorque"]
    for group_id, matrix in ft_frame.get("residue", {}).items():
        partial.forcetorque_counts["residue"][group_id] = (
            partial.forcetorque_counts["residue"].get(group_id, 0) + 1
        )
        n = partial.forcetorque_counts["residue"][group_id]
        partial.forcetorque["residue"][group_id] = incremental_mean_value(
            partial.forcetorque["residue"].get(group_id),
            matrix,
            n,
        )

    for group_id, matrix in ft_frame.get("polymer", {}).items():
        partial.forcetorque_counts["polymer"][group_id] = (
            partial.forcetorque_counts["polymer"].get(group_id, 0) + 1
        )
        n = partial.forcetorque_counts["polymer"][group_id]
        partial.forcetorque["polymer"][group_id] = incremental_mean_value(
            partial.forcetorque["polymer"].get(group_id),
            matrix,
            n,
        )

    for group_id, matrix in ft_frame.get("complex", {}).items():
        partial.forcetorque_counts["complex"][group_id] = (
            partial.forcetorque_counts["complex"].get(group_id, 0) + 1
        )
        n = partial.forcetorque_counts["complex"][group_id]
        partial.forcetorque["complex"][group_id] = incremental_mean_value(
            partial.forcetorque["complex"].get(group_id),
            matrix,
            n,
        )


def execute_frame_map_output(
    *,
    shared_data: dict[str, Any],
    frame_index: int,
    frame_dag: FrameGraph,
    neighbor_helper: Neighbors | None = None,
) -> dict[str, Any]:
    """Execute all MAP operations for one frame in serial mode.

    Args:
        shared_data: Shared workflow data required by frame covariance and neighbour
            calculations.
        frame_index: Frame index to execute.
        frame_dag: Frame-local DAG used to compute covariance outputs.
        neighbor_helper: Optional neighbour helper. A default ``Neighbors`` instance
            is created when omitted.

    Returns:
        A MAP output containing ``covariance`` and ``neighbors`` entries.

    Raises:
        KeyError: If required shared workflow keys are missing.
    """
    frame_index = int(frame_index)
    frame_out: dict[str, Any] = {
        "covariance": frame_dag.execute_frame(shared_data, frame_index),
    }

    if neighbor_helper is None:
        neighbor_helper = Neighbors()

    universe = shared_data.get("reduced_universe", shared_data.get("universe"))
    frame_out["neighbors"] = neighbor_helper.get_frame_neighbor_counts(
        universe=universe,
        levels=shared_data["levels"],
        groups=shared_data["groups"],
        frame_source=shared_data["frame_source"],
        frame_index=frame_index,
        search_type=shared_data["args"].search_type,
    )

    return frame_out


def execute_frame_chunk_worker(
    task: FrameChunkTask,
    worker_shared_data: dict[str, Any],
    universe_operations: Any | None = None,
) -> FrameChunkResult:
    """Execute one frame chunk and return compact mergeable partials.

    Args:
        task: Frame chunk descriptor containing chunk index and selected frames.
        worker_shared_data: Worker-visible shared workflow data.
        universe_operations: Optional universe-operation adapter used to build the
            worker-local frame graph.

    Returns:
        A ``FrameChunkResult`` containing covariance partials, neighbour totals,
        neighbour sample counts, and processed frame indices.

    Raises:
        KeyError: If required worker shared-data keys are missing.
    """
    frame_dag = FrameGraph(universe_operations=universe_operations).build()
    neighbor_helper = Neighbors()

    covariance_partial = CovarianceChunkPartial()
    neighbor_totals = {group_id: 0 for group_id in worker_shared_data["groups"].keys()}
    neighbor_samples = {group_id: 0 for group_id in worker_shared_data["groups"].keys()}

    for frame_index in task.frame_indices:
        frame_index = int(frame_index)
        frame_covariance = frame_dag.execute_frame(worker_shared_data, frame_index)
        reduce_frame_covariance_into_partial(covariance_partial, frame_covariance)

        universe = get_worker_frame_universe(worker_shared_data)
        frame_neighbors = neighbor_helper.get_frame_neighbor_counts(
            universe=universe,
            levels=worker_shared_data["levels"],
            groups=worker_shared_data["groups"],
            frame_source=worker_shared_data["frame_source"],
            frame_index=frame_index,
            search_type=worker_shared_data["args"].search_type,
        )

        for group_id, (count, sample_count) in frame_neighbors.items():
            neighbor_totals[group_id] = neighbor_totals.get(group_id, 0) + int(count)
            neighbor_samples[group_id] = neighbor_samples.get(group_id, 0) + int(
                sample_count
            )

    return FrameChunkResult(
        chunk_index=task.chunk_index,
        covariance_partial=covariance_partial,
        neighbor_totals=neighbor_totals,
        neighbor_samples=neighbor_samples,
        frame_indices=task.frame_indices,
    )


def get_worker_frame_universe(worker_shared_data: dict[str, Any]) -> Any:
    """Return the universe object that should be used for frame-local work.

    Args:
        worker_shared_data: Worker-visible shared workflow data.

    Returns:
        The universe object to use for frame-local neighbour calculations.

    Raises:
        KeyError: If no usable universe is available.
    """
    frame_source = worker_shared_data.get("frame_source")
    frame_source_universe = getattr(frame_source, "universe", None)
    if frame_source_universe is not None:
        return frame_source_universe

    if "reduced_universe" in worker_shared_data:
        return worker_shared_data["reduced_universe"]

    return worker_shared_data["universe"]
