"""How carefully a choice is carried out is part of the choice (user,
2026-11-12: "make them part of each choice"): every jump and run comes in
each of the menu's ways (its cares: choices.MENUS), the controller
carries each out its own way, and outcomes sampled for other kinds of
choice are refused in training. A network is played with the menu it
learned on."""

import numpy as np
import pytest

from retroagi.domains.smb.choices import KINDS, MENUS, Choices
from retroagi.domains.smb.controller import CARE, USUAL, State
from retroagi.domains.smb.domain import DOMAIN
from retroagi.domains.smb.physics import NESPlayerMotion
from retroagi.domains.smb.planner import ENEMY_MARGIN, SAFE_AFTER, Enemy, Goal, Solid, plan_jump

FLOOR = Solid(0, 208, 4000, 240, "ground", ("surfaces", 0))
STANDING = (100.0, 192.0, 112.0, 208.0)


@pytest.mark.parametrize("menu", sorted(MENUS))
def test_every_jump_and_run_comes_in_each_care(menu):
    goomba = Enemy((180.0, 198.0, 190.0, 204.0), -0.5, 0.0, ("slots", 0))
    step = Solid(160, 176, 176, 240, "ground", ("surfaces", 1))
    state = State(body=STANDING, motion=NESPlayerMotion(), grounded=True, solids=[FLOOR, step], enemies=[goomba])
    space = DOMAIN.using(menu=menu).space
    assert space.menu == MENUS[menu]
    cares = MENUS[menu].cares
    options = space.candidates(state)
    for c in options:
        if c.choice.verb == "wait":
            assert c.choice.care == CARE[USUAL]
        else:
            assert cares[c.modifier % len(cares)] == c.choice.care
    by = {}
    for c in options:
        by.setdefault((KINDS[c.kind], c.ref, c.modifier // len(cares)), []).append(c.choice.care)
    assert all(sorted(made, key=cares.index) == list(cares) for (kind, _, _), made in by.items() if kind != "wait")
    # Every run and wait of the menu is offered.
    runs = sorted(c.choice.x - 106 for c in options if c.choice.verb == "run" and c.choice.care == CARE[USUAL])
    assert runs == sorted([-b for b in MENUS[menu].backs] + list(MENUS[menu].runs))
    assert sorted(c.choice.frames for c in options if c.choice.verb == "wait") == sorted(MENUS[menu].waits)
    # The usual way is the controller's way before the choice was made of it.
    assert (CARE[USUAL].berth, CARE[USUAL].clear) == (ENEMY_MARGIN, SAFE_AFTER) and CARE[USUAL] in cares
    # Every candidate's (kind, modifier) has a head of its own in the network,
    # and every head a candidate.
    heads = {(c.kind, c.modifier) for c in options}
    for kind, modifier in heads:
        assert modifier < space.spec.kinds[kind].modifiers
    assert {k for k, _ in heads} == set(range(len(KINDS))) - {KINDS.index("bump"), KINDS.index("collect")}
    for kind in ("land", "stomp", "pass", "run", "wait"):
        k = KINDS.index(kind)
        assert {m for kk, m in heads if kk == k} == set(range(space.spec.kinds[k].modifiers))


def test_a_network_is_played_with_the_menu_it_learned_on(tmp_path):
    from retroagi.framework import sampling
    from retroagi.framework.chooser import network_choosers
    from retroagi.framework.outcome_network import OutcomeConfig, OutcomeNetwork, save

    wide = DOMAIN.using(menu="wide")
    assert wide.space.spec != DOMAIN.space.spec
    small = OutcomeConfig(width=16, layers=1, heads=1)
    save(OutcomeNetwork(wide.space.spec, small), str(tmp_path / "wide.pt"), parts={"menu": "wide"})
    save(OutcomeNetwork(DOMAIN.space.spec, small), str(tmp_path / "older.pt"))  # (no parts kept)
    state = State(body=STANDING, motion=NESPlayerMotion(), grounded=True, solids=[FLOOR], enemies=[])
    for name, menu in (("wide", "wide"), ("older", "usual")):
        chooser = network_choosers(DOMAIN, str(tmp_path / f"{name}.pt"), device="cpu")("speed_run")
        chooser.decide(state)
        assert chooser.space.menu == MENUS[menu] and len(chooser.last[0]) == len(Choices(MENUS[menu]).candidates(state))
    # Sampling with it records its choices only on its menu.
    with pytest.raises(SystemExit):
        sampling.main(["--levels", "1", "--driver", str(tmp_path / "wide.pt"), "--output", str(tmp_path / "s")])


def test_a_bold_landing_is_planned_where_a_careful_one_is_not():
    # A Goomba walks toward where Mario lands on the floor ahead: a landing
    # clear of it for a few frames is there, one clear for longer is not.
    found = {}
    for x in range(200, 320, 4):
        goomba = Enemy((float(x), 198.0, x + 10.0, 204.0), -0.5, 0.0, ("slots", 0))
        goal = Goal("land", FLOOR.ref, 150, 170, prefer="near", top=208)
        plans = [plan_jump(goal, NESPlayerMotion(), STANDING, [FLOOR], [goomba], 1, berth=c.berth,
                           safe_after=c.clear) for c in CARE]
        found[x] = [p is not None for p in plans]
    assert any(bold and not careful for bold, _, careful in found.values())
    assert all(bold or not careful for bold, _, careful in found.values())  # careful never where bold is not


def test_outcomes_sampled_for_other_kinds_of_choice_are_refused(tmp_path):
    from retroagi.framework.sampling import sample
    from retroagi.framework.training import Data

    shard = sample(DOMAIN, 5, "speed_run", kind="pit", explore=0.0)
    np.savez(tmp_path / "now.npz", **shard)
    Data(str(tmp_path), DOMAIN.space.spec, DOMAIN.ends, "cpu")  # (its own: taken)
    older = {k: v for k, v in shard.items() if k != "kinds"}  # (from before the kinds were recorded)
    np.savez(tmp_path / "older.npz", **older)
    with pytest.raises(ValueError, match="other kinds of choice"):
        Data(str(tmp_path), DOMAIN.space.spec, DOMAIN.ends, "cpu")
