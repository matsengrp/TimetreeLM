"""Unit tests and Section 4.3 verification checks for ShapeLM."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from timetreelm.diagnostics import (
    compute_diagnostic_grids,
    plot_dataset_comparison_heatmaps,
    plot_diagnostic_heatmaps,
)
from timetreelm.events import (
    EventSequence,
    ballot_diagonal_prob_minus,
    enumerate_event_sequences,
    is_diagonal_nontrivial,
    neutral_joint_log_prob,
    neutral_parent_probs,
    replay_open_lineages,
    sample_neutral,
)
from timetreelm.hazards import event_conditionals_to_cell_grid, neutral_cell_hazards
from timetreelm.model import ShapeLM, ShapeLMConfig
from timetreelm.tokenizer import collate_events, tokenize_event_sequence
from timetreelm.training import (
    TrainConfig,
    evaluate_nll,
    load_checkpoint,
    save_checkpoint,
    train_shape_lm,
)


def _randomize_all_weights(model: ShapeLM, seed: int = 42) -> None:
    """Perturb zero-initialized residual layers so the model is genuinely non-neutral."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "q_proj" in name or "rel_mlp" in name or "diagonal_head" in name:
                param.copy_(
                    torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.5
                )


def test_worked_4_leaf_tokenizer_matches_table_2() -> None:
    """Verify exact 5x7 token matrix from Table 2 of pointer_formulation.tex."""
    seq = EventSequence.from_pairs(
        [(0, 1), (1, 1), (2, -1), (1, -1), (0, -1)],
        n_tips=4,
        isochronous=False,
    )
    tokens = tokenize_event_sequence(seq)
    log4 = math.log(4.0)
    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.5, 0.0, log4],
            [1.0, 0.0, 1.0 / 6.0, 1.0 / 6.0, 0.75, 0.5, log4],
            [1.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0, 1.0, 1.0, log4],
            [-1.0, 1.0 / 3.0, 1.0 / 6.0, 0.5, 0.75, 1.5, log4],
            [-1.0, 1.0 / 6.0, 0.5, 2.0 / 3.0, 0.5, 1.0, log4],
        ],
        dtype=np.float32,
    )
    assert tokens.shape == (5, 7)
    assert np.allclose(tokens, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("isochronous", [True, False])
@pytest.mark.parametrize("n_tips", [2, 3, 4, 10, 50, 200, 500])
def test_verification_check_1_zero_init_neutrality(
    isochronous: bool, n_tips: int
) -> None:
    """Section 4.3 Check 1: Zero-initialized ShapeLM matches exact neutral law up to n=500."""
    torch.manual_seed(0)
    model = ShapeLM(
        ShapeLMConfig(
            isochronous=isochronous,
            d_model=32,
            num_heads=4,
            num_layers=2,
            diagonal_init="ballot",
        )
    ).double()
    model.eval()

    rng = np.random.default_rng(1000 + n_tips + int(isochronous))
    seq = sample_neutral(n_tips, isochronous=isochronous, rng=rng)
    d_rows, n_open, _ = replay_open_lineages(seq)

    with torch.no_grad():
        lp = float(model.log_prob(seq).item())
    expected_lp = neutral_joint_log_prob(seq)
    assert math.isclose(lp, expected_lp, rel_tol=1e-12, abs_tol=1e-12)

    # Check step-by-step q_phi and hazard-recovered p_{phi,i,j} (skip dense loop at n=500 -> check spot steps).
    q_list, r_list = model.event_conditionals(seq)
    steps_to_check = (
        range(1, seq.m)
        if n_tips <= 50
        else [1, 2, seq.m // 4, seq.m // 2, seq.m - 2, seq.m - 1]
    )
    for step in steps_to_check:
        q_expected = torch.as_tensor(
            neutral_parent_probs(d_rows[step - 1], step), dtype=torch.float64
        )
        assert torch.allclose(q_list[step - 1], q_expected, atol=1e-13, rtol=1e-12)
        if not isochronous and is_diagonal_nontrivial(
            step, seq.m, int(n_open[step - 1]), isochronous=False
        ):
            r_expected = ballot_diagonal_prob_minus(step, n_tips, int(n_open[step - 1]))
            assert r_list[step - 1] is not None
            assert math.isclose(
                float(r_list[step - 1].item()), r_expected, rel_tol=1e-12
            )

    if n_tips <= 50:
        cell_p, cell_lp, mask = event_conditionals_to_cell_grid(seq, q_list, r_list)
        assert math.isclose(
            float(cell_lp.sum().item()), expected_lp, rel_tol=1e-12, abs_tol=1e-12
        )
        for step in range(1, seq.m):
            d_prev = torch.as_tensor(d_rows[step - 1, :step], dtype=torch.long)
            h_neut = neutral_cell_hazards(d_prev)
            for j in range(step):
                if bool(mask[step, j].item()):
                    assert math.isclose(
                        float(cell_p[step, j].item()),
                        float(h_neut[j].item()),
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )


def test_zero_init_uniform_diagonal_and_first_step_gradient() -> None:
    """Verify uniform diagonal init (r = 0.5) and non-zero step-1 gradient into W_Q."""
    torch.manual_seed(1)
    model = ShapeLM(
        ShapeLMConfig(
            isochronous=False,
            d_model=16,
            num_heads=2,
            num_layers=2,
            diagonal_init="uniform",
        )
    )
    seq = EventSequence.from_pairs(
        [(0, 1), (1, 1), (2, -1), (1, -1), (0, -1)], n_tips=4, isochronous=False
    )
    # 2 non-trivial diagonal steps -> (1/2)^2 = 1/4, neutral conditional = 1/18 -> joint = 1/72.
    model.eval()
    lp = float(model.log_prob(seq).item())
    assert math.isclose(math.exp(lp), 1.0 / 72.0, rel_tol=1e-6)

    # First backward pass must yield non-zero gradient into W_Q (since gamma_ptr=1 and K != 0).
    model.train()
    loss = -model.log_prob([seq])
    loss.backward()
    assert model.pointer_head.q_proj.weight.grad is not None
    assert float(model.pointer_head.q_proj.weight.grad.abs().max().item()) > 0.0
    assert model.pointer_head.rel_mlp[-1].weight.grad is not None
    assert float(model.pointer_head.rel_mlp[-1].weight.grad.abs().max().item()) > 0.0
    assert model.diagonal_head is not None
    assert model.diagonal_head.net[-1].weight.grad is not None
    assert float(model.diagonal_head.net[-1].weight.grad.abs().max().item()) > 0.0


@pytest.mark.parametrize("isochronous", [True, False])
@pytest.mark.parametrize("n_tips", [2, 3, 4, 10, 50, 200, 500])
def test_verification_check_2_deterministic_hazard_identity(
    isochronous: bool, n_tips: int
) -> None:
    """Section 4.3 Check 2: Random-weight hazard reconstruction satisfies Eq. (14) to machine precision."""
    torch.manual_seed(77)
    model = ShapeLM(
        ShapeLMConfig(isochronous=isochronous, d_model=32, num_heads=4, num_layers=2)
    ).double()
    _randomize_all_weights(model, seed=88)
    model.eval()

    rng = np.random.default_rng(2000 + n_tips + int(isochronous))
    seq = sample_neutral(n_tips, isochronous=isochronous, rng=rng)

    batch = collate_events([seq], dtype=torch.float64)

    with torch.no_grad():
        event_lp = float(model(batch).item())
        ptr_logits, diag_logits = model.forward_distributions(batch)

    # Build q_list and r_list in float64 directly from the double-precision forward pass.
    q_list = [
        torch.softmax(ptr_logits[0, t, : t + 1], dim=-1) for t in range(seq.length)
    ]
    r_list: list[torch.Tensor | None] = []
    for t in range(seq.length):
        if not isochronous and bool(batch.diag_nontrivial[0, t].item()):
            assert diag_logits is not None
            r_list.append(torch.sigmoid(diag_logits[0, t]))
        else:
            r_list.append(None)

    _, cell_lp_grid, _ = event_conditionals_to_cell_grid(seq, q_list, r_list)
    assert math.isclose(
        float(cell_lp_grid.sum().item()), event_lp, rel_tol=1e-11, abs_tol=1e-11
    )


@pytest.mark.parametrize(
    ("n_tips", "isochronous"), [(4, True), (5, True), (3, False), (4, False)]
)
def test_random_weight_model_is_normalized_distribution(
    n_tips: int, isochronous: bool
) -> None:
    """Verify sum_{s in S_n} P_phi(s) == 1 for arbitrary random weights."""
    torch.manual_seed(9)
    model = ShapeLM(
        ShapeLMConfig(isochronous=isochronous, d_model=16, num_heads=2, num_layers=2)
    ).double()
    _randomize_all_weights(model, seed=19)
    model.eval()

    seqs = enumerate_event_sequences(n_tips, isochronous=isochronous)
    with torch.no_grad():
        total = float(model.log_prob(seqs).exp().sum().item())
    assert math.isclose(total, 1.0, rel_tol=1e-11, abs_tol=1e-11)


def test_strict_causality_and_lexicographic_diagonal_conditioning() -> None:
    """Verify q_i depends only on s_{<i} and r_i depends on (s_{<i}, a_i) only."""
    torch.manual_seed(11)
    model = ShapeLM(
        ShapeLMConfig(isochronous=False, d_model=16, num_heads=2, num_layers=2)
    ).double()
    _randomize_all_weights(model, seed=22)
    model.eval()

    # Two 4-leaf sequences agreeing on s_{<2} = ((0, +1)), differing at a_2 (0 vs 1).
    s1 = EventSequence.from_pairs(
        [(0, 1), (0, 1), (2, -1), (1, -1), (1, -1)], n_tips=4, isochronous=False
    )
    s2 = EventSequence.from_pairs(
        [(0, 1), (1, 1), (2, -1), (1, -1), (0, -1)], n_tips=4, isochronous=False
    )
    q1, r1 = model.event_conditionals(s1)
    q2, r2 = model.event_conditionals(s2)

    # At step i=2 (index 1), s_{<2} is identical -> q_2 must be bit-for-bit identical!
    assert torch.allclose(q1[1], q2[1], atol=1e-13)
    # At step i=2 (index 1), a_2 differs -> diagonal head sees h_{a_2} so r_2 should differ!
    assert r1[1] is not None and r2[1] is not None
    assert not math.isclose(float(r1[1].item()), float(r2[1].item()), abs_tol=1e-6)


def test_variable_tip_padding_invariance() -> None:
    """Mixed-size padded batch gives identical log-probs to single-tree evaluation."""
    torch.manual_seed(3)
    model = ShapeLM(
        ShapeLMConfig(isochronous=False, d_model=24, num_heads=4, num_layers=2)
    )
    _randomize_all_weights(model, seed=33)
    model.eval()

    rng = np.random.default_rng(55)
    seqs = [sample_neutral(n, isochronous=False, rng=rng) for n in [2, 3, 7, 15]]
    with torch.no_grad():
        batched_lp = model.log_prob(seqs)
        single_lps = torch.stack([model.log_prob(s)[0] for s in seqs])
    assert torch.allclose(batched_lp, single_lps, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("isochronous", [True, False])
@pytest.mark.parametrize("n_tips", [2, 4, 10, 50])
def test_kv_cached_sampling_matches_parallel_forward(
    isochronous: bool, n_tips: int
) -> None:
    """KV-cached O(n^2) sample() returns valid sequences and exact parallel log_prob."""
    torch.manual_seed(5)
    model = ShapeLM(
        ShapeLMConfig(isochronous=isochronous, d_model=32, num_heads=4, num_layers=2)
    ).double()
    _randomize_all_weights(model, seed=55)
    model.eval()

    gen = torch.Generator().manual_seed(123)
    seqs, sampled_lps = model.sample(n_tips=n_tips, n_samples=6, generator=gen)
    assert len(seqs) == 6
    assert all(s.n_tips == n_tips and s.isochronous == isochronous for s in seqs)

    with torch.no_grad():
        parallel_lps = model.log_prob(seqs)
    assert torch.allclose(sampled_lps, parallel_lps, atol=1e-11, rtol=1e-11)


def test_diagnostics_zero_at_neutral_init_and_matches_log_prob() -> None:
    """Neutral log-ratio heatmap is identically zero at neutral zero-initialization."""
    torch.manual_seed(17)
    model = ShapeLM(
        ShapeLMConfig(isochronous=False, d_model=16, num_heads=2, num_layers=1)
    )
    rng = np.random.default_rng(17)
    seqs = [sample_neutral(n, isochronous=False, rng=rng) for n in [4, 5, 6, 6]]

    grids = compute_diagnostic_grids(model, seqs)
    finite_lr = grids.mean_neutral_log_ratio[np.isfinite(grids.mean_neutral_log_ratio)]
    assert finite_lr.size > 0
    assert float(np.max(np.abs(finite_lr))) < 1e-6

    # Single-sequence cell log-prob grid sums to exact log_prob even for random weights.
    _randomize_all_weights(model, seed=18)
    one_seq = seqs[-1]
    one_grid = compute_diagnostic_grids(model, [one_seq])
    cell_sum = float(np.nansum(one_grid.mean_cell_log_prob))
    with torch.no_grad():
        event_lp = float(model.log_prob(one_seq).item())
    assert math.isclose(cell_sum, event_lp, rel_tol=1e-5, abs_tol=1e-5)


def test_diagnostic_heatmap_plotting_smoke(tmp_path: Path) -> None:
    """Verify 4-panel and side-by-side comparison heatmap rendering without display."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.manual_seed(23)
    model = ShapeLM(
        ShapeLMConfig(isochronous=False, d_model=16, num_heads=2, num_layers=1)
    )
    _randomize_all_weights(model, seed=24)
    rng = np.random.default_rng(25)
    seqs_a = [sample_neutral(n, isochronous=False, rng=rng) for n in [4, 5, 6, 6]]
    seqs_b = [sample_neutral(n, isochronous=False, rng=rng) for n in [4, 5, 6, 6]]

    grids_a = compute_diagnostic_grids(model, seqs_a)
    grids_b = compute_diagnostic_grids(model, seqs_b)

    single_png = tmp_path / "single.png"
    fig, _ = plot_diagnostic_heatmaps(grids_a, save_path=single_png)
    plt.close(fig)
    assert single_png.exists() and single_png.stat().st_size > 0

    comp_dir = tmp_path / "comparison"
    saved = plot_dataset_comparison_heatmaps(
        grids_a,
        grids_b,
        label_left="Jaffe",
        label_right="Tang",
        min_count=1,
        save_dir=comp_dir,
    )
    assert set(saved.keys()) == {
        "direct_pointer",
        "neutral_deviation",
        "cell_cond_prob",
        "cell_log_likelihood",
    }
    for key in saved:
        assert (comp_dir / f"{key}.png").exists()
        assert (comp_dir / f"{key}.pdf").exists()


def test_training_smoke_and_checkpoint_round_trip(tmp_path: Path) -> None:
    """Verify training lowers NLL on skewed data and checkpoint preserves exact predictions."""
    # Construct a dataset skewed heavily toward caterpillar shapes (a_i = i - 1).
    caterpillar = EventSequence.from_isochronous_parents([0, 1, 2, 3, 4], n_tips=7)
    train_seqs = [caterpillar] * 64
    model = ShapeLM(
        ShapeLMConfig(isochronous=True, d_model=16, num_heads=2, num_layers=1)
    )
    init_nll = evaluate_nll(model, train_seqs, device="cpu")
    result = train_shape_lm(
        model,
        train_seqs,
        config=TrainConfig(epochs=25, batch_size=32, lr=1e-2, seed=0, device="cpu"),
    )
    final_nll = evaluate_nll(model, train_seqs, device="cpu")
    assert final_nll < init_nll * 0.2
    assert len(result.train_nll_history) == 25

    ckpt_path = tmp_path / "pointer.pt"
    save_checkpoint(ckpt_path, model, metadata={"note": "smoke"})
    loaded, meta = load_checkpoint(ckpt_path, device="cpu")
    assert meta["note"] == "smoke"
    with torch.no_grad():
        assert torch.allclose(
            model.log_prob(caterpillar), loaded.log_prob(caterpillar), atol=1e-6
        )


def test_legacy_public_aliases_identity_and_exports() -> None:
    """Verify backwards-compatible aliases resolve to canonical ShapeLM symbols."""
    import timetreelm
    from timetreelm.conditional import (
        ConditionalFarmratsPointer,
        ConditionalPointerConfig,
        ConditionalShapeLM,
        ConditionalShapeLMConfig,
        EnsembleConditionalPointer,
        EnsembleConditionalShapeLM,
    )
    from timetreelm.model import (
        FarmratsPointer,
        PointerConfig,
        ShapeLM,
        ShapeLMConfig,
    )
    from timetreelm.sbi import train_conditional_pointer, train_conditional_shape_lm
    from timetreelm.training import train_pointer_model, train_shape_lm

    assert FarmratsPointer is ShapeLM
    assert PointerConfig is ShapeLMConfig
    assert ConditionalFarmratsPointer is ConditionalShapeLM
    assert ConditionalPointerConfig is ConditionalShapeLMConfig
    assert EnsembleConditionalPointer is EnsembleConditionalShapeLM
    assert train_pointer_model is train_shape_lm
    assert train_conditional_pointer is train_conditional_shape_lm

    assert timetreelm.FarmratsPointer is timetreelm.ShapeLM
    assert timetreelm.PointerConfig is timetreelm.ShapeLMConfig
    assert timetreelm.ConditionalFarmratsPointer is timetreelm.ConditionalShapeLM
    assert timetreelm.ConditionalPointerConfig is timetreelm.ConditionalShapeLMConfig
    assert (
        timetreelm.EnsembleConditionalPointer
        is timetreelm.EnsembleConditionalShapeLM
    )
    assert timetreelm.train_pointer_model is timetreelm.train_shape_lm
    assert (
        timetreelm.train_conditional_pointer is timetreelm.train_conditional_shape_lm
    )
