"""The outcome network (framework/outcome_network.py) and its trainer
(framework/training.py)."""

import numpy as np
import torch

from retroagi.domains.smb.choices import (
    CARES,
    ENEMY_SLOTS,
    GENERAL,
    ITEM_SLOTS,
    SPACE,
    SPEC,
    SURFACE_SLOTS,
)
from retroagi.domains.smb.domain import DOMAIN
from retroagi.framework.outcome_network import (
    PREDICTIONS,
    OutcomeConfig,
    OutcomeNetwork,
    check,
    load_model,
    pick,
    predict,
    save,
)
from retroagi.framework.sampling import OUTCOME_FIELDS
from retroagi.framework.training import loss_of, targets

SMALL = OutcomeConfig(width=32, layers=1, heads=2)


def tokens():
    world = DOMAIN.practice(4)
    world.reset()
    return SPACE.tokens(DOMAIN.truth_source().read(world))[0]


def test_one_pass_gives_every_choice_its_predictions():
    model = OutcomeNetwork(SPEC, SMALL)
    general, land, enemy, item = model(*(torch.as_tensor(t)[None] for t in tokens()))
    n = len(PREDICTIONS)
    # (each jump and run in every care: controller.CARE)
    assert land.shape == (1, SURFACE_SLOTS, 4 * CARES, n) and enemy.shape == (1, ENEMY_SLOTS, 3 * CARES, n)
    assert item.shape == (1, ITEM_SLOTS, CARES, n) and general.shape == (1, 1, len(GENERAL), n)
    # pick takes each choice's row from its own head.
    out = tuple(o.expand(6, *o.shape[1:]) for o in (general, land, enemy, item))
    kind = torch.tensor([0, 1, 2, 4, 5, 6])
    slot = torch.tensor([2, 1, 1, -1, 3, 1])
    modifier = torch.tensor([1, 0, 1, 1, 0, 0])
    p = pick(SPEC, out, kind, slot, modifier)
    assert torch.equal(p[0], land[0, 2, 1]) and torch.equal(p[1], enemy[0, 1, 0])
    assert torch.equal(p[2], enemy[0, 1, CARES + 1]) and torch.equal(p[3], general[0, 0, GENERAL.index((4, 1))])
    assert torch.equal(p[4], land[0, 3, 3 * CARES]) and torch.equal(p[5], item[0, 1, 0])
    chances = predict(model, tokens(), [(0, 0, 0), (3, -1, 1)], "cpu")
    assert chances.shape == (2, n) and ((0 <= chances[:, :3]) & (chances[:, :3] <= 1)).all()


def test_the_network_learns_a_handful_of_outcomes():
    # (one thread: on a machine whose every core samples outcomes, a thread
    # for each core made 200 steps of this small network take a minute)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _learns_a_handful_of_outcomes()
    finally:
        torch.set_num_threads(threads)


def _learns_a_handful_of_outcomes():
    torch.manual_seed(0)
    model = OutcomeNetwork(SPEC, SMALL)
    mario, surfaces, enemies, items = (torch.as_tensor(t)[None].expand(6, *np.shape(t)) for t in tokens())
    kind = torch.tensor([0, 0, 3, 3, 4, 4])
    slot = torch.tensor([0, 1, -1, -1, -1, -1])
    modifier = torch.tensor([1, 1, 0, 2, 0, 1])
    outcomes = np.zeros((6, len(OUTCOME_FIELDS)), np.float32)
    outcomes[:, OUTCOME_FIELDS.index("frames")] = 20.0  # (none ended at once: all feasible)
    outcomes[1, OUTCOME_FIELDS.index("died")] = 1.0  # the second landing kills
    outcomes[2, OUTCOME_FIELDS.index("progress")] = 32.0
    target = torch.as_tensor(targets(outcomes, DOMAIN.ends))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(200):
        loss = loss_of(pick(SPEC, model(mario, surfaces, enemies, items), kind, slot, modifier), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    p = pick(SPEC, model(mario, surfaces, enemies, items), kind, slot, modifier).detach()
    assert torch.sigmoid(p[1, 0]) > 0.8 and torch.sigmoid(p[0, 0]) < 0.2
    assert abs(float(p[2, PREDICTIONS.index("progress")]) * 64 - 32) < 4


def test_a_saved_network_carries_its_choice_space(tmp_path):
    model = OutcomeNetwork(SPEC, SMALL)
    save(model, str(tmp_path / "outcome.pt"))
    loaded = load_model(str(tmp_path / "outcome.pt"))
    assert loaded.spec == SPEC and loaded.reads == model.reads
    check(loaded, SPEC)
    same = predict(loaded, tokens(), [(0, 0, 0)], "cpu")
    assert np.array_equal(same, predict(model.eval(), tokens(), [(0, 0, 0)], "cpu"))
    # A network made for other choices is refused.
    other = SPEC.__class__(SPEC.groups, SPEC.kinds[:-1])
    try:
        check(loaded, other)
    except ValueError:
        pass
    else:
        raise AssertionError("another choice space was accepted")


def test_the_trainer_makes_a_network_of_the_size_asked_for(tmp_path):
    from retroagi.framework import sampling, training

    shard = sampling.sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    for folder in ("data", "fresh"):
        (tmp_path / folder).mkdir()
        np.savez(tmp_path / folder / "pit_000005_speed_run.npz", **shard)
    training.main(["--data", str(tmp_path / "data"), "--fresh", str(tmp_path / "fresh"), "--steps", "2",
                   "--batch", "8", "--width", "32", "--layers", "1", "--heads", "2",
                   "--output", str(tmp_path / "out")])
    model = load_model(str(tmp_path / "out" / "outcome.pt"))
    assert (model.config.width, model.config.layers, model.config.heads) == (32, 1, 2)


def test_with_no_choices_played_on_a_network_learns_no_end_and_is_chosen_by_the_priorities(tmp_path):
    from retroagi.framework import sampling, training
    from retroagi.framework.chooser import network_choosers
    from retroagi.framework.outcome_network import FIRST_PREDICTIONS

    shard = sampling.sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0, then=0)
    assert len(shard["next_cells"]) == 0 and (shard["choice_next"] == -1).all()
    assert (shard["outcomes"][:, sampling.OUTCOME_FIELDS.index("then_choices")] == 0).all()
    for folder in ("data", "fresh"):
        (tmp_path / folder).mkdir()
        np.savez(tmp_path / folder / "pit_000005_speed_run.npz", **shard)
    training.main(["--data", str(tmp_path / "data"), "--fresh", str(tmp_path / "fresh"), "--steps", "2",
                   "--batch", "8", "--width", "32", "--layers", "1", "--heads", "2", "--no-ends",
                   "--output", str(tmp_path / "out")])
    model = load_model(str(tmp_path / "out" / "outcome.pt"))
    assert model.n == FIRST_PREDICTIONS and model.parts == {"menu": "usual"}
    chooser = network_choosers(DOMAIN, str(tmp_path / "out" / "outcome.pt"), device="cpu")("speed_run")
    world = DOMAIN.practice(5, "pit")
    world.reset()
    chooser.decide(DOMAIN.truth_source().read(world))
    assert np.isnan(chooser.last[1][:, PREDICTIONS.index("reach")]).all()  # (the priorities pick)


def test_a_network_saved_before_the_ends_were_added_gives_none(tmp_path):
    from retroagi.framework.outcome_network import FIRST_PREDICTIONS

    model = OutcomeNetwork(SPEC, OutcomeConfig(width=32, layers=1, heads=2, outputs=FIRST_PREDICTIONS))
    save(model, str(tmp_path / "old.pt"))
    saved = torch.load(tmp_path / "old.pt")
    del saved["config"]["outputs"]  # (as saved then)
    torch.save(saved, tmp_path / "old.pt")
    loaded = load_model(str(tmp_path / "old.pt"))
    p = predict(loaded, tokens(), [(0, 0, 0)], "cpu")
    assert loaded.n == FIRST_PREDICTIONS and p.shape == (1, len(PREDICTIONS))
    assert np.isnan(p[0, FIRST_PREDICTIONS:]).all() and np.isfinite(p[0, :FIRST_PREDICTIONS]).all()


def test_ends_are_learned_from_the_choices_played_on_and_bootstrapped_by_the_choice_taken_where_they_stopped(
        tmp_path):
    from retroagi.framework.outcome_network import SCALES, all_cells
    from retroagi.framework.sampling import sample
    from retroagi.framework.training import LOST, REACH, Data, fields

    np.savez(tmp_path / "a.npz", **sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0))
    data = Data(str(tmp_path), SPEC, DOMAIN.ends, "cpu", DOMAIN.pace)
    # (the hand-written chooser's choices are mostly none of the candidates:
    # here each kept state's last candidate is the one taken, as a network's
    # choice always is one)
    bits = np.unpackbits(data.next_cells.numpy(), axis=1)
    data.next_taken = torch.as_tensor([np.flatnonzero(b).max() for b in bits])
    model = OutcomeNetwork(SPEC, SMALL).eval()
    rows = torch.arange(len(data))
    _, plain = data.outputs(model, rows)
    _, aimed = data.outputs(model, rows, ahead=model)
    left = data.left_in >= 0
    died = plain[:, 0] > 0
    # Settled by the choice itself: a death never finishes it, and those
    # targets are not bootstrapped; the rest are, from the kept states.
    assert (plain[died, REACH] == 0).all() and not left[died].any()
    assert torch.isnan(plain[left, REACH]).all() and torch.isfinite(aimed[left, REACH]).all()
    assert ((0 <= aimed[left, REACH]) & (aimed[left, REACH] <= 1)).all()
    # the choice taken there is the one read: the copy's guess for it, its
    # frames lost added to those of the choices played on
    states = data.left_in[left]
    taken = data.next_taken[states]
    other = OutcomeNetwork(SPEC, SMALL).eval()
    reach_next, lost_next = data.ends_from(other, states)
    p = all_cells(other(*data.end_tokens(states)))[torch.arange(len(states)), taken]
    assert torch.allclose(reach_next, torch.sigmoid(p[:, REACH]))
    assert torch.allclose(lost_next, data.frames_lost(p))
    reach_next, lost_next = data.ends_from(model, states)
    assert torch.allclose(aimed[left, REACH], reach_next)
    assert (data.then_lost[left] != 0).all()
    assert torch.allclose(aimed[left, LOST] * SCALES[3], data.then_lost[left] + lost_next, atol=1e-2)
    # with a half-life, the guess from there counts for half as much for
    # every so many frames the choices played on took; the chance in full
    halved = Data(str(tmp_path), SPEC, DOMAIN.ends, "cpu", DOMAIN.pace, half_life=100.0)
    halved.next_taken = data.next_taken
    _, less = halved.outputs(model, rows, ahead=model)
    frames = torch.as_tensor(fields(np.load(tmp_path / "a.npz")["outcomes"])["then_frames"])[left]
    assert (frames > 0).all() and torch.allclose(halved.then_weight[left], 0.5 ** (frames / 100.0))
    assert torch.allclose(less[left, LOST] * SCALES[3], data.then_lost[left] + 0.5 ** (frames / 100.0) * lost_next,
                          atol=1e-2)
    assert torch.equal(less[left, REACH], aimed[left, REACH])
    # where the choice taken is none of the candidates, nothing is bootstrapped
    data.next_taken[states[0]] = -1
    _, unknown = data.outputs(model, rows, ahead=model)
    first = torch.nonzero(left)[0, 0]
    assert torch.isnan(unknown[first, REACH]) and torch.isnan(unknown[first, LOST])
    same = ~left
    assert torch.equal(torch.nan_to_num(aimed[same], -9), torch.nan_to_num(plain[same], -9))
    # (the kept states' tokens back whole, each thing in its slot)
    kept = torch.arange(len(data.next_cells))
    surfaces = data.end_tokens(kept)[1]
    assert torch.equal((surfaces.abs().sum(-1) > 0).sum(1), data.next_count[1])


def test_a_finished_choice_loses_nothing_after_it():
    from retroagi.framework.training import LOST

    o = np.zeros((2, len(OUTCOME_FIELDS)), np.float32)
    f = {name: k for k, name in enumerate(OUTCOME_FIELDS)}
    o[:, f["frames"]], o[:, f["progress"]], o[:, f["end"]] = 40, 96, DOMAIN.ends.index("landed")
    o[0, f["finished"]] = 1
    t = targets(o, DOMAIN.ends)
    assert t[0, LOST] == 0 and np.isnan(t[1, LOST])


def test_the_choices_played_on_after_a_choice_settle_its_end_where_they_die_or_finish():
    from retroagi.framework.outcome_network import SCALES
    from retroagi.framework.training import LOST, REACH

    o = np.zeros((4, len(OUTCOME_FIELDS)), np.float32)
    f = {name: k for k, name in enumerate(OUTCOME_FIELDS)}
    o[:, f["frames"]], o[:, f["progress"]], o[:, f["end"]] = 40, 96, DOMAIN.ends.index("landed")
    o[:, f["then_choices"]], o[:, f["then_frames"]], o[:, f["then_progress"]] = 8, 300, 400
    o[0, f["then_died"]] = 1
    o[1, f["then_finished"]] = 1
    o[2, f["died"]], o[2, f["then_finished"]] = 1, 1  # (a choice that killed is not played on)
    t = targets(o, DOMAIN.ends, 1.6)
    assert t[0, REACH] == 0 and np.isnan(t[0, LOST])
    assert t[1, REACH] == 1 and np.isclose(t[1, LOST] * SCALES[3], 300 - 400 / 1.6)
    assert t[2, REACH] == 0 and np.isnan(t[2, LOST])
    assert np.isnan(t[3, REACH]) and np.isnan(t[3, LOST])  # (bootstrapped from where they stopped)
    # outcomes sampled before choices were played on: none were
    old = targets(o[:, :f["then_choices"]], DOMAIN.ends, 1.6)
    assert np.isnan(old[:2, REACH]).all() and np.isnan(old[:2, LOST]).all()


def test_a_choice_s_own_frames_lost_are_its_frames_less_its_progress_at_the_pace(tmp_path):
    from retroagi.framework.chooser import frames_lost
    from retroagi.framework.outcome_network import SCALES
    from retroagi.framework.sampling import sample
    from retroagi.framework.training import Data

    assert frames_lost(40.0, 96.0, 100.0, 1.6) == 40 - 96 / 1.6 + 100
    np.savez(tmp_path / "a.npz", **sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0))
    data = Data(str(tmp_path), SPEC, DOMAIN.ends, "cpu", pace=1.6)
    p = torch.zeros(1, len(PREDICTIONS))
    p[0, 4], p[0, 5], p[0, -1] = 96 / SCALES[0], 40 / SCALES[1], 100 / SCALES[3]
    assert abs(float(data.frames_lost(p)[0]) - (40 - 96 / 1.6 + 100)) < 1e-3


def test_the_state_s_part_of_the_frames_lost_after_a_choice_is_the_same_for_every_choice():
    from retroagi.framework.outcome_network import AFTER

    model = OutcomeNetwork(SPEC, SMALL).eval()
    t = [torch.as_tensor(x)[None].float() for x in tokens()]
    with torch.no_grad():
        out = model(*t)
        before = [o.clone() for o in out]
        model.shared.bias += 50.0
        moved = model(*t)
    for a, b in zip(before, moved):
        assert torch.allclose(b[..., AFTER] - a[..., AFTER], torch.full_like(a[..., AFTER], 50.0), atol=1e-4)
        assert torch.equal(a[..., :AFTER], b[..., :AFTER])


def test_a_choice_s_cell_is_where_pick_reads_it():
    from retroagi.framework.outcome_network import all_cells, cells_of

    model = OutcomeNetwork(SPEC, SMALL).eval()
    t = [torch.as_tensor(x)[None].float() for x in tokens()]
    rng = np.random.default_rng(0)
    kind = rng.integers(0, len(SPEC.kinds), 200)
    slot = rng.integers(-1, 24, 200)
    modifier = rng.integers(0, 12, 200)
    with torch.no_grad():
        out = model(*t)
        picked = pick(SPEC, out, *(torch.as_tensor(a) for a in (kind, slot, modifier)), owner=torch.zeros(200, dtype=torch.long))
        cells = all_cells(out)[0, cells_of(SPEC, kind, slot, modifier)]
    assert torch.equal(picked, cells)


def test_choices_counted_alike_give_the_loss_they_always_gave():
    torch.manual_seed(0)
    predicted, target = torch.randn(64, 7), torch.rand(64, 7).round()
    target[:, 4:] = torch.randn(64, 3)
    first, amounts = [0, 1, 2, 3], [4, 5, 6]
    feasible = target[:, 1] < 0.5
    old = (torch.nn.functional.binary_cross_entropy_with_logits(predicted[:, first], target[:, first])
           + torch.nn.functional.smooth_l1_loss(predicted[feasible][:, amounts], target[feasible][:, amounts]))
    assert torch.allclose(loss_of(predicted, target), old)
    assert torch.allclose(loss_of(predicted, target, torch.full((64,), 3.0)), old)


def test_choices_the_network_is_wrong_on_are_drawn_more_and_weighed_less_learning_the_same():
    from retroagi.framework.training import Focus

    torch.manual_seed(0)
    drawn = Focus(1000, 0.5, "cpu")
    drawn.learned(torch.arange(1000), torch.where(torch.arange(1000) < 100, 1.0, 0.01))
    value = torch.rand(1000)
    counts, weighted, weights = torch.zeros(1000), 0.0, 0.0
    for _ in range(400):
        rows, w = drawn.draw(512)
        counts += torch.bincount(rows, minlength=1000)
        weighted, weights = weighted + float((value[rows] * w).sum()), weights + float(w.sum())
    # The tenth it is wrong on is drawn far more often than its share...
    assert counts[:100].sum() / counts.sum() > 0.4
    # ...and the weights put the learning back as if all were drawn alike.
    assert abs(weighted / weights - float(value.mean())) < 0.01


def test_ensemble_predictor_averages_and_adds_death_uncertainty(tmp_path):
    from retroagi.framework.chooser import network_choosers
    from retroagi.framework.outcome_network import EnsemblePredictor, load_models, save_ensemble

    torch.manual_seed(0)
    m1 = OutcomeNetwork(SPEC, OutcomeConfig(width=32, layers=1, heads=2, dropout=0.1)).eval()
    torch.manual_seed(1)
    m2 = OutcomeNetwork(SPEC, OutcomeConfig(width=32, layers=1, heads=2, dropout=0.1)).eval()
    save(m1, str(tmp_path / "m1.pt"))
    save(m2, str(tmp_path / "m2.pt"))
    save_ensemble([m1, m2], str(tmp_path / "ens.pt"), risk_std=1.0)

    loaded_csv, std_csv = load_models(f"{tmp_path / 'm1.pt'},{tmp_path / 'm2.pt'}", "cpu")
    loaded_ens, std_ens = load_models(str(tmp_path / "ens.pt"), "cpu")
    assert len(loaded_csv) == 2 and std_csv == 0.0
    assert len(loaded_ens) == 2 and std_ens == 1.0

    world = DOMAIN.practice(4)
    world.reset()
    state = DOMAIN.truth_source().read(world)
    cands = SPACE.candidates(state)
    p1 = EnsemblePredictor([m1], SPACE, "cpu").predict(state, cands)
    p2 = EnsemblePredictor([m2], SPACE, "cpu").predict(state, cands)
    p_mean = EnsemblePredictor(loaded_csv, SPACE, "cpu", risk_std=0.0).predict(state, cands)
    p_ucb = EnsemblePredictor(loaded_ens, SPACE, "cpu", risk_std=1.0).predict(state, cands)
    assert np.allclose(p_mean, 0.5 * (p1 + p2), atol=1e-5)
    expected_death = np.clip(0.5 * (p1[:, 0] + p2[:, 0]) + 0.5 * np.abs(p1[:, 0] - p2[:, 0]), 0.0, 1.0)
    assert np.allclose(p_ucb[:, 0], expected_death, atol=1e-5)
    assert np.allclose(p_ucb[:, 1:], p_mean[:, 1:], atol=1e-5)

    # network_choosers works seamlessly with ensemble checkpoints.
    chooser = network_choosers(DOMAIN, str(tmp_path / "ens.pt"), device="cpu")("speed_run")
    chooser.decide(state)
    assert np.allclose(chooser.last[1], p_ucb, atol=1e-5)


def test_feasible_chances_loss_ignores_infeasible_death_finished_stuck():
    torch.manual_seed(0)
    predicted = torch.randn(32, 7)
    target = torch.zeros(32, 7)
    target[:16, 1] = 1.0  # first half infeasible
    target[16:, 0] = (torch.rand(16) > 0.5).float()
    target[16:, 3] = (torch.rand(16) > 0.5).float()
    target[:, 4:] = torch.randn(32, 3)
    loss_a = loss_of(predicted, target, feasible_chances=True)
    # Changing death/finished/stuck targets on infeasible rows must not change loss.
    mutated = target.clone()
    mutated[:16, [0, 2, 3]] = 1.0
    loss_b = loss_of(predicted, mutated, feasible_chances=True)
    assert torch.allclose(loss_a, loss_b)
    # Changing infeasible target on infeasible rows MUST change loss.
    mutated2 = target.clone()
    mutated2[:16, 1] = 0.0
    assert not torch.allclose(loss_a, loss_of(predicted, mutated2, feasible_chances=True))


def test_enemy_track_and_throws_features_are_encoded_and_backward_compatible():
    from retroagi.domains.smb.choices import ENEMY_WIDTH, TRACK_AGE, tokens as smb_tokens
    from retroagi.domains.smb.controller import State
    from retroagi.domains.smb.physics import NESPlayerMotion
    from retroagi.domains.smb.planner import ENEMY_KINDS, Enemy, Solid

    floor = Solid(0, 208, 400, 240, "ground", ("ground", 0))
    track = tuple((150.0 - 0.5 * k, 180.0 - (k % 5) * 2.0) for k in range(20))
    bro = Enemy((140, 172, 148, 196), -0.5, 0.0, ("enemies", 0), kind="walker", track=track, throws=True)
    state = State(body=(100, 196, 110, 208), motion=NESPlayerMotion(), grounded=True, solids=[floor], enemies=[bro])
    toks, slots = smb_tokens(state)
    e = toks[2][slots[("enemies", 0)]]
    base = 7 + len(ENEMY_KINDS)
    assert toks[2].shape[1] == ENEMY_WIDTH == base + 7
    assert e[base] == 1.0  # throws
    assert e[base + 1] == min(len(track), TRACK_AGE)
    assert np.isclose(e[base + 2], track[-1][0] - track[-9][0])
    assert np.isclose(e[base + 3], track[-1][1] - track[-9][1])
    assert np.isclose(e[base + 4], track[-1][0] - track[-17][0])
    assert np.isclose(e[base + 5], track[-1][1] - track[-17][1])
    assert np.isclose(e[base + 6], max(y for _, y in track) - min(y for _, y in track))
    # An older model that only reads the first 19 enemy features still checks and predicts cleanly.
    old_model = OutcomeNetwork(SPEC, OutcomeConfig(width=32, layers=1, heads=2, reads=(7, 14, base, 6))).eval()
    check(old_model, SPEC)
    out = predict(old_model, toks, [(0, 0, 0), (1, 0, 0)], "cpu")
    assert np.isfinite(out).all()


def test_heterogeneous_ensemble_saves_and_reloads_per_member_specs(tmp_path):
    from retroagi.framework.outcome_network import load_models, save_ensemble
    from retroagi.framework.training import _fit_spec

    narrow_spec = _fit_spec(SPEC, (7, 11, 19, 6))
    m_old = OutcomeNetwork(narrow_spec, OutcomeConfig(width=32, layers=1, heads=2, reads=(7, 11, 19, 6))).eval()
    m_new = OutcomeNetwork(SPEC, OutcomeConfig(width=32, layers=1, heads=2, norm_first=True)).eval()
    save_ensemble([m_old, m_new], str(tmp_path / "het.pt"), risk_std=1.0)
    loaded, rstd = load_models(str(tmp_path / "het.pt"), "cpu")
    assert len(loaded) == 2 and rstd == 1.0
    assert loaded[0].reads == (7, 11, 19, 6) and loaded[1].reads == tuple(g.width for g in SPEC.groups)
    for m in loaded:
        check(m, SPEC)
    toks = tokens()
    for m in loaded:
        assert np.isfinite(predict(m, toks, [(0, 0, 0)], "cpu")).all()


def test_warm_start_preserves_predictions_when_input_width_grows(tmp_path):
    """Warm-starting a wider-feature network from a narrower checkpoint
    zero-pads the newly appended feature columns so step-0 predictions match."""
    from retroagi.framework.training import _fit_spec, _warm_start

    old_widths = (7, 14, 19, 6)
    old_spec = _fit_spec(SPEC, old_widths)
    src = OutcomeNetwork(old_spec, OutcomeConfig(width=32, layers=1, heads=2, reads=old_widths)).eval()
    ckpt = tmp_path / "src.pt"
    save(src, ckpt)

    dst = OutcomeNetwork(SPEC, OutcomeConfig(width=32, layers=1, heads=2)).eval()
    _warm_start(dst, str(ckpt), torch.device("cpu"))

    toks = tokens()
    y_src = predict(src, toks, [(0, 0, 0), (1, 0, 0)], "cpu")
    y_dst = predict(dst, toks, [(0, 0, 0), (1, 0, 0)], "cpu")
    assert np.allclose(y_src, y_dst, atol=1e-4)


def test_weighted_draw_respects_folder_shares():
    from retroagi.framework.training import _WeightedDraw

    drawer = _WeightedDraw([100, 900], [0.4, 0.6], torch.device("cpu"))
    rows, w = drawer.draw(1000)
    assert len(rows) == 1000 and torch.all(w == 1.0)
    assert int((rows < 100).sum()) == 400
    assert int((rows >= 100).sum()) == 600
