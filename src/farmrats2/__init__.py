"""FARMRATS2: Event-level parent-pointer models for ranked tree shapes."""

from farmrats2.diagnostics import (
    DiagnosticGrids,
    compute_diagnostic_grids,
    plot_dataset_comparison_heatmaps,
    plot_diagnostic_heatmaps,
)
from farmrats2.events import (
    EventSequence,
    admissible_diagonal_steps,
    ballot_diagonal_log_odds,
    ballot_diagonal_log_prob,
    ballot_diagonal_prob_minus,
    enumerate_event_sequences,
    is_diagonal_nontrivial,
    matrix_size,
    neutral_conditional_log_prob,
    neutral_joint_log_prob,
    neutral_parent_probs,
    replay_open_lineages,
    sample_neutral,
    sequence_length,
)
from farmrats2.hazards import (
    cell_hazards_to_q,
    event_conditionals_to_cell_grid,
    neutral_cell_hazards,
    q_to_cell_hazards,
)
from farmrats2.model import FarmratsPointer, PointerConfig
from farmrats2.tokenizer import (
    EventBatch,
    EventDataset,
    collate_events,
    tokenize_event_sequence,
)
from farmrats2.training import (
    TrainConfig,
    TrainResult,
    evaluate_nll,
    evaluate_nll_by_tips,
    load_checkpoint,
    save_checkpoint,
    train_pointer_model,
)
from farmrats2.tree import (
    TreeNode,
    clip_trifurcation,
    events_to_tree,
    newick_to_events,
    parse_newick,
    tree_to_events,
)

__version__ = "0.1.0"

__all__ = [
    "DiagnosticGrids",
    "EventBatch",
    "EventDataset",
    "EventSequence",
    "FarmratsPointer",
    "PointerConfig",
    "TrainConfig",
    "TrainResult",
    "TreeNode",
    "__version__",
    "admissible_diagonal_steps",
    "ballot_diagonal_log_odds",
    "ballot_diagonal_log_prob",
    "ballot_diagonal_prob_minus",
    "cell_hazards_to_q",
    "clip_trifurcation",
    "collate_events",
    "compute_diagnostic_grids",
    "enumerate_event_sequences",
    "evaluate_nll",
    "evaluate_nll_by_tips",
    "event_conditionals_to_cell_grid",
    "events_to_tree",
    "is_diagonal_nontrivial",
    "load_checkpoint",
    "matrix_size",
    "neutral_cell_hazards",
    "neutral_conditional_log_prob",
    "neutral_joint_log_prob",
    "neutral_parent_probs",
    "newick_to_events",
    "parse_newick",
    "plot_dataset_comparison_heatmaps",
    "plot_diagnostic_heatmaps",
    "q_to_cell_hazards",
    "replay_open_lineages",
    "sample_neutral",
    "save_checkpoint",
    "sequence_length",
    "tokenize_event_sequence",
    "train_pointer_model",
    "tree_to_events",
]
