"""Outcome sampling (framework/sampling.py,
docs/choose-and-control-plan.md phase 3): every candidate choice played
from a saved state by the executor, its outcome measured."""

from retroagi.domains.smb.choices import ENEMY_SLOTS, KINDS, SPACE, SURFACE_SLOTS
from retroagi.domains.smb.controller import Choice
from retroagi.domains.smb.domain import DOMAIN
from retroagi.domains.smb.sim.levels import FLOOR, SCROLL_X
from retroagi.domains.smb.sim.world import SimSource, SimWorld
from retroagi.framework.sampling import END, OUTCOME_FIELDS, outcome, sample

ENDS = DOMAIN.ends

DIED, DIED_AFTER, FRAMES, PROGRESS = (OUTCOME_FIELDS.index(f) for f in ("died", "died_after", "frames", "progress"))


def scene(platforms, enemies=()):
    world = SimWorld({
        "world_width": 1024,
        "scroll_x": SCROLL_X,
        "mario": [40, FLOOR - 12],
        "platforms": platforms,
        "platform_kinds": ["ground"] * len(platforms),
        "enemies": [{"x": x, "y": FLOOR - 14, "game_rules": True} for x in enemies],
        "task": {"family": "game_level"},
    })
    world.reset()
    return world


def test_an_outcome_is_the_same_each_time_from_a_saved_state():
    world = scene([[0, FLOOR, 1024, 32]], enemies=[200])
    source, saved = SimSource(), world.snapshot()
    first = outcome(world, source, DOMAIN, Choice("run", x=150, keep_speed=True))
    world.restore(saved)
    assert outcome(world, source, DOMAIN, Choice("run", x=150, keep_speed=True)) == first


def test_a_run_stops_at_a_pit_and_a_goomba_reaching_a_wait_is_jumped():
    # A pit from 120 to 200: a long run toward it stops at its edge.
    pit = scene([[0, FLOOR, 120, 32], [200, FLOOR, 824, 32]])
    result = outcome(pit, SimSource(), DOMAIN, Choice("run", x=140, keep_speed=True))
    assert not (result[DIED] or result[DIED_AFTER]) and ENDS[int(result[END])] == "edge"
    # A Goomba walking at a waiting Mario reaches him in the window after
    # the wait, but a jump from there over it saves him: no death.
    walker = scene([[0, FLOOR, 1024, 32]], enemies=[54])
    result = outcome(walker, SimSource(), DOMAIN, Choice("wait", frames=200))
    assert not (result[DIED] or result[DIED_AFTER])
    # Nothing near: a short wait is safe and takes its frames.
    safe = scene([[0, FLOOR, 1024, 32]])
    result = outcome(safe, SimSource(), DOMAIN, Choice("wait", frames=8))
    assert not (result[DIED] or result[DIED_AFTER]) and result[FRAMES] == 8
    assert ENDS[int(result[END])] == "waited"


def test_candidates_cover_every_kind_and_tokens_have_their_slots():
    world = scene([[0, FLOOR, 1024, 32], [160, FLOOR - 32, 32, 64]], enemies=[230])
    for _ in range(4):  # the Goomba wakes once on screen
        world.step(0)
    state = SimSource().read(world)
    options = SPACE.candidates(state)
    # (no block overhead nor item here: neither bump nor collect)
    assert {KINDS[c.kind] for c in options} == {"land", "stomp", "pass", "run", "wait"}
    (mario, surfaces, enemies, items), slots = SPACE.tokens(state)
    assert surfaces.shape[0] == SURFACE_SLOTS and enemies.shape[0] == ENEMY_SLOTS
    assert all(c.ref in slots for c in options if c.ref is not None)
    assert mario[6] == 1.0  # standing


def test_a_world_gives_states_choices_and_outcomes_that_line_up():
    # (one piece: a whole random level takes minutes to sample, a scene of
    # two pieces over a minute)
    shard = sample(DOMAIN, 7, "speed_run", kind="pipe", explore=0.3)
    states = len(shard["mario"])
    assert states > 5 and len(shard["choices"]) == len(shard["outcomes"])
    assert shard["choices"][:, 0].max() == states - 1


def test_a_skill_scene_is_sampled_until_it_is_passed_by_whatever_chooser_drives():
    from retroagi.domains.smb.scripted_chooser import ScriptedChooser

    shard = sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    assert 1 <= len(shard["mario"]) < 30 and len(shard["choices"]) == len(shard["outcomes"])
    # The driver is whatever chooser is given (an outcome network's, in the making of training data).
    asked = []

    class Driver(ScriptedChooser):
        def decide(self, state, last_event, last):
            asked.append(last_event)
            return super().decide(state, last_event, last)

    again = sample(DOMAIN, 5, "speed_run", kind="pit", driver=Driver, explore=0.0)
    assert asked and len(again["mario"]) == len(shard["mario"])

    # A play whose driver gets no further is given up, not sampled to the end of its time.
    class Waiter(ScriptedChooser):
        def decide(self, state, last_event, last):
            return next(c.choice for c in SPACE.candidates(state) if KINDS[c.kind] == "wait")

    waited = sample(DOMAIN, 5, "speed_run", kind="pit", driver=Waiter, explore=0.0, stalled=60)
    assert 1 <= len(waited["mario"]) <= 10


def test_outcomes_sampled_before_a_kind_was_added_are_filled_out_with_zeros(tmp_path):
    import numpy as np

    from retroagi.framework.sampling import load

    shard = sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    older = {k: (v[..., :-1] if k == "enemies" else v) for k, v in shard.items()}  # (one kind fewer)
    np.savez(tmp_path / "a.npz", **shard)
    np.savez(tmp_path / "b.npz", **older)
    joined = load(tmp_path)
    assert joined["enemies"].shape[-1] == shard["enemies"].shape[-1]
    assert len(joined["mario"]) == 2 * len(shard["mario"]) and not joined["enemies"][len(shard["mario"]):, :, -1].any()


def test_each_choice_leaving_mario_alive_is_played_on_and_keeps_the_state_that_left_him_in():
    import numpy as np

    from retroagi.framework.sampling import END, THEN

    shard = sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    o, left = shard["outcomes"], shard["choice_next"]
    f = {name: o[:, k] for k, name in enumerate(OUTCOME_FIELDS)}
    done = (o[:, DIED] > 0) | (o[:, DIED_AFTER] > 0) | (f["finished"] > 0) \
        | (o[:, FRAMES] == 0) | (o[:, END] == ENDS.index("infeasible"))
    # a choice that settles nothing is played on; one that does, not
    assert (f["then_choices"][~done] >= 1).all() and (f["then_choices"][done] == 0).all()
    assert (f["then_frames"][done] == 0).all() and (f["then_choices"] <= THEN).all()
    # where the choices played on stop at a decision, alive and not done,
    # after THEN of them, that state is kept
    stopped = ~done & (f["then_died"] == 0) & (f["then_finished"] == 0) & (f["then_choices"] == THEN)
    assert stopped.any() and (left[stopped] >= 0).all() and (left[~stopped] == -1).all()
    assert (left[left >= 0] == np.arange((left >= 0).sum())).all()
    kept = len(shard["next_cells"])
    assert kept == (left >= 0).sum() == len(shard["next_mario"]) == len(shard["next_surfaces_count"])
    assert len(shard["next_taken"]) == kept
    assert len(shard["next_surfaces"]) == shard["next_surfaces_count"].sum() == len(shard["next_surfaces_slot"])
    # every kept state has candidates
    assert np.unpackbits(shard["next_cells"], axis=1).any(axis=1).all()


def test_a_kept_state_is_kept_whole_its_tokens_and_its_candidates():
    import random

    import numpy as np

    from retroagi.framework.outcome_network import cell_count, cells_of
    from retroagi.framework.sampling import Sampler

    world = scene([[0, FLOOR, 300, 32], [360, FLOOR, 664, 32]], enemies=[200, 420])
    world.step(DOMAIN.idle)  # (the Goomba is seen from the first frame)
    source = SimSource()
    sampler = Sampler(DOMAIN, world, source, "speed_run", random.Random(0))
    assert sampler._left_in() == 0
    state = source.read(world)
    tokens, slots = SPACE.tokens(state)
    used = {}
    for g, (group, token) in enumerate(zip(SPACE.spec.groups, tokens)):
        if not group.slots:
            assert np.array_equal(sampler.next_tokens[g][0], np.float16(token))
            continue
        dense = np.zeros((group.slots, group.width), np.float16)
        dense[np.array(sampler.next_slots[g], int)] = np.array(sampler.next_tokens[g]).reshape(-1, group.width)
        assert sampler.next_counts[g] == [len(sampler.next_slots[g])]
        assert np.array_equal(dense, np.float16(token))
        used[group.name] = sampler.next_counts[g][0]
    assert used["surfaces"] == 2 and used["enemies"] >= 1
    candidates = SPACE.candidates(state)
    rows = np.array([(c.kind, slots.get(c.ref, -1) if c.ref is not None else -1, c.modifier) for c in candidates]).T
    cells = np.unpackbits(sampler.next_cells[0])[:cell_count(SPACE.spec)]
    assert set(np.flatnonzero(cells)) == set(cells_of(SPACE.spec, *rows))
    # which candidate the chooser took there: the output it is read from,
    # -1 when none was taken or the choice is none of the candidates
    assert sampler.next_taken == [-1]
    k = len(candidates) // 2
    sampler._left_in(candidates[k].choice)
    sampler._left_in(Choice("run", x=12345.0))
    assert sampler.next_taken[1:] == [cells_of(SPACE.spec, *rows)[k], -1]


def test_a_kept_state_is_where_the_choice_left_mario():
    world = scene([[0, FLOOR, 1024, 32]])
    source, saved = SimSource(), world.snapshot()
    outcome(world, source, DOMAIN, Choice("run", x=150, keep_speed=True))
    after = SPACE.tokens(source.read(world))[0]
    world.restore(saved)
    r = outcome(world, source, DOMAIN, Choice("run", x=150, keep_speed=True))
    assert r[DIED] == 0 and SPACE.tokens(source.read(world))[0][0].tolist() == after[0].tolist()
    # (Mario has moved on and stands: the next decision's state)
    assert world.settled and world.progress > 100


def test_kept_states_join_across_shards_and_older_shards_have_none(tmp_path):
    import numpy as np

    from retroagi.framework.sampling import UNRECORDED, load

    shard = sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    older = {k: v for k, v in shard.items() if not k.startswith("next_") and k != "choice_next"}
    untaken = {k: v for k, v in shard.items() if k != "next_taken"}
    np.savez(tmp_path / "a.npz", **shard)
    np.savez(tmp_path / "b.npz", **shard)
    np.savez(tmp_path / "c.npz", **older)
    joined = load(tmp_path)
    # (a shard sampled before the choice taken was recorded: none known)
    np.savez(tmp_path / "d.npz", **untaken)
    taken = load(tmp_path)["next_taken"]
    assert len(taken) == 3 * len(shard["next_cells"])
    assert (taken[:-len(shard["next_cells"])] == np.tile(shard["next_taken"], 2)).all()
    assert (taken[-len(shard["next_cells"]):] == -1).all()
    n, kept = len(shard["choices"]), len(shard["next_cells"])
    left = joined["choice_next"]
    assert (left[:n] == shard["choice_next"]).all()
    assert (left[n:2 * n][shard["choice_next"] >= 0] == shard["choice_next"][shard["choice_next"] >= 0] + kept).all()
    assert (left[2 * n:] == UNRECORDED).all() and len(joined["next_cells"]) == 2 * kept
    assert len(joined["next_surfaces"]) == 2 * len(shard["next_surfaces"]) == joined["next_surfaces_count"].sum()


def test_playing_on_after_each_choice_leaves_the_sampling_play_as_it_was(monkeypatch):
    import numpy as np

    from retroagi.framework import sampling

    shard = sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    monkeypatch.setattr(sampling, "THEN", 0)
    plain = sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    assert np.array_equal(shard["mario"], plain["mario"]) and np.array_equal(shard["choices"], plain["choices"])
    n = len(sampling.OUTCOME_FIELDS) - 5
    assert np.array_equal(shard["outcomes"][:, :n], plain["outcomes"][:, :n])


def test_the_play_goes_on_for_the_choices_asked_and_stops_at_a_decision():
    import random

    from retroagi.framework.agent import Agent
    from retroagi.framework.sampling import Sampler

    world = scene([[0, FLOOR, 1024, 32]])
    source = SimSource()
    sampler = Sampler(DOMAIN, world, source, "speed_run", random.Random(0))
    sampler.agent = Agent(source, lambda _: sampler, DOMAIN.controller, DOMAIN.idle)
    start = world.progress
    choices, frames, progress, died, finished, at_decision, taken = sampler.then(3)
    assert (choices, died, finished, at_decision) == (3, False, False, True)
    assert frames > 0 and progress == world.progress - start > 0
    assert source.read(world).decidable
    assert isinstance(taken, Choice)  # (the choice the chooser takes where the play stopped)


def test_what_follows_a_choice_is_tried_with_every_candidate_mario_could_take_there():
    # The labels "died right after" and "stuck" try the whole menu from
    # where a choice leaves Mario, after the few that settle most cases.
    world = scene([[0, FLOOR, 1024, 32], [160, FLOOR - 32, 32, 64]], enemies=[230])
    state = SimSource().read(world)
    probes = DOMAIN.probes(state)
    for c in DOMAIN.space.candidates(state):
        assert c.choice in probes
    assert probes[0].verb == "run"  # the long run first


def test_what_follows_choices_leaving_the_world_alike_is_found_once_and_is_the_same():
    world = DOMAIN.practice(7)
    world.reset()
    source = SimSource()
    for _ in range(30):
        world.step(0)
    saved, state = world.snapshot(), source.read(world)
    options = DOMAIN.space.candidates(state)
    plain, kept, rest = [], [], {}
    for c in options:
        plain.append(outcome(world, source, DOMAIN, c.choice))
        after_plain = world.snapshot()
        world.restore(saved)
        kept.append(outcome(world, source, DOMAIN, c.choice, rest=rest))
        assert world.snapshot() == after_plain  # left where it would be
        world.restore(saved)
    assert len(rest) < len(options) / 2  # many leave the world alike
    assert kept == plain
