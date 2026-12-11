"""The layers stay apart (docs/framework.md): the framework imports no
domain and no retired code, a domain imports no retired code, and Super
Mario Bros and Pong meet the framework's interfaces. And what the project
must be (docs/requirements.md): no network inside the controller, and
nothing of the real game inside Block SMB or Block Pong."""

import ast
from pathlib import Path

from retroagi.framework import registry
from retroagi.framework.interfaces import Candidate, Practice, Step, World
from retroagi.framework.outcome_network import ChoiceSpec

DEEP_LEARNING = ("torch", "tensorflow", "jax")


def imported(*places: str) -> set:
    """Every module imported anywhere in the files of ``places`` (folders,
    or single files; function-level imports too), relative ones resolved."""
    found = set()
    for path in (
        p
        for place in places
        for p in ([Path(place)] if place.endswith(".py") else Path(place).rglob("*.py"))
    ):
        package = list(path.with_suffix("").parts[:-1])
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                found |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                base = package[: len(package) - (node.level - 1)] if node.level else []
                module = ".".join(base + ([node.module] if node.module else []))
                found |= {module} | {f"{module}.{a.name}" for a in node.names}
    return found


def test_the_framework_imports_no_domain_and_no_retired_code():
    modules = imported("retroagi/framework")
    assert not [m for m in modules if m.startswith(("retroagi.domains", "retroagi.legacy"))]


def test_no_domain_imports_the_retired_code():
    assert not [m for m in imported("retroagi/domains") if m.startswith("retroagi.legacy")]


def test_no_network_runs_inside_the_controller():
    # The controller, its jump planner, the motion model and the models of
    # how other things move: plain arithmetic, fit for a fast control loop.
    modules = imported(
        "retroagi/domains/smb/controller.py",
        "retroagi/domains/smb/planner.py",
        "retroagi/domains/smb/physics.py",
        "retroagi/framework/observed_dynamics.py",
        "retroagi/framework/self_motion.py",
    )
    assert not [m for m in modules if m.split(".")[0] in DEEP_LEARNING]
    assert not [
        m
        for m in modules
        if m.startswith(("retroagi.framework.outcome_network", "retroagi.domains.smb.perception"))
    ]


def test_no_network_runs_inside_pongs_controller():
    modules = imported(
        "retroagi/domains/pong/controller.py",
        "retroagi/domains/pong/block_pong.py",
        "retroagi/domains/pong/knob.py",
        "retroagi/domains/pong/distilled_world.py",
    )
    assert not [m for m in modules if m.split(".")[0] in DEEP_LEARNING]
    assert not [m for m in modules if m.startswith("retroagi.framework.outcome_network")]


def test_block_pong_has_nothing_of_the_real_game_in_it():
    # No emulator, no network, no picture: its rules and its practice worlds only.
    modules = imported(
        "retroagi/domains/pong/block_pong.py",
        "retroagi/domains/pong/knob.py",
        "retroagi/domains/pong/world.py",
        "retroagi/domains/pong/distilled_world.py",
    )
    assert not [m for m in modules if m.split(".")[0] in (*DEEP_LEARNING, "retro", "pygame")]
    assert not [m for m in modules if m.startswith("retroagi.domains.pong.real")]


def test_mountain_car_distilled_world_and_controller_stay_pure_arithmetic():
    modules = imported(
        "retroagi/domains/mountain_car/distilled_world.py",
        "retroagi/domains/mountain_car/controller.py",
    )
    assert not [
        m
        for m in modules
        if m.split(".")[0] in (*DEEP_LEARNING, "gymnasium", "gym", "retro", "pygame")
    ]
    assert not [
        m
        for m in modules
        if m.startswith(
            ("retroagi.framework.outcome_network", "retroagi.domains.mountain_car.real")
        )
    ]


def test_pendulum_and_framework_distillers_stay_pure_arithmetic():
    modules = imported(
        "retroagi/framework/world_distill.py",
        "retroagi/framework/fast_skill.py",
        "retroagi/framework/online_id.py",
        "retroagi/framework/robot_bridge.py",
        "retroagi/framework/hardware_adapters.py",
        "retroagi/framework/lifelong.py",
        "retroagi/framework/edge_runtime.py",
        "retroagi/framework/export_c_edge.py",
        "retroagi/framework/spec.py",
        "retroagi/framework/language.py",
        "retroagi/framework/llm_adapter.py",
        "retroagi/domains/pendulum/distilled_world.py",
        "retroagi/domains/pendulum/controller.py",
        "retroagi/domains/reacher/distilled_world.py",
        "retroagi/domains/reacher/controller.py",
        "retroagi/domains/hopper/distilled_world.py",
        "retroagi/domains/hopper/controller.py",
        "retroagi/domains/breakout/distilled_world.py",
        "retroagi/domains/breakout/controller.py",
        "retroagi/domains/freeway/distilled_world.py",
        "retroagi/domains/freeway/controller.py",
        "retroagi/domains/half_cheetah/distilled_world.py",
        "retroagi/domains/half_cheetah/controller.py",
        "retroagi/domains/space_invaders/distilled_world.py",
        "retroagi/domains/space_invaders/controller.py",
        "retroagi/domains/ms_pacman/distilled_world.py",
        "retroagi/domains/ms_pacman/controller.py",
        "retroagi/domains/walker2d/distilled_world.py",
        "retroagi/domains/walker2d/controller.py",
        "retroagi/domains/asterix/distilled_world.py",
        "retroagi/domains/asterix/controller.py",
        "retroagi/domains/ant/distilled_world.py",
        "retroagi/domains/ant/controller.py",
        "retroagi/domains/riverraid/distilled_world.py",
        "retroagi/domains/riverraid/controller.py",
        "retroagi/domains/humanoid/distilled_world.py",
        "retroagi/domains/humanoid/controller.py",
        "retroagi/domains/pusher/distilled_world.py",
        "retroagi/domains/pusher/controller.py",
        "retroagi/domains/franka_panda/distilled_world.py",
        "retroagi/domains/franka_panda/controller.py",
        "retroagi/domains/unitree_go2/distilled_world.py",
        "retroagi/domains/unitree_go2/controller.py",
        "retroagi/domains/bimanual_franka/distilled_world.py",
        "retroagi/domains/bimanual_franka/controller.py",
        "retroagi/domains/mobile_manipulator/distilled_world.py",
        "retroagi/domains/mobile_manipulator/controller.py",
    )
    assert not [
        m
        for m in modules
        if m.split(".")[0]
        in (*DEEP_LEARNING, "gymnasium", "gym", "mujoco", "ale_py", "retro", "pygame")
    ]
    assert not [
        m
        for m in modules
        if m.startswith(
            (
                "retroagi.framework.outcome_network",
                "retroagi.domains.pendulum.real",
                "retroagi.domains.reacher.real",
                "retroagi.domains.hopper.real",
                "retroagi.domains.breakout.real",
                "retroagi.domains.freeway.real",
                "retroagi.domains.half_cheetah.real",
                "retroagi.domains.space_invaders.real",
                "retroagi.domains.ms_pacman.real",
                "retroagi.domains.walker2d.real",
                "retroagi.domains.asterix.real",
                "retroagi.domains.ant.real",
                "retroagi.domains.riverraid.real",
                "retroagi.domains.humanoid.real",
                "retroagi.domains.pusher.real",
                "retroagi.domains.franka_panda.real",
                "retroagi.domains.unitree_go2.real",
            )
        )
    ]


def test_half_cheetah_and_space_invaders_meet_the_interfaces():
    for name in (
        "half_cheetah",
        "space_invaders",
        "ms_pacman",
        "walker2d",
        "asterix",
        "ant",
        "riverraid",
        "humanoid",
        "pusher",
    ):
        domain = registry.load(name)
        assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
        for kind in domain.practices:
            world = domain.practice(5, kind)
            assert isinstance(world, World) and isinstance(world, Practice)
            world.reset()
            source = domain.truth_source()
            source.reset()
            state = source.read(world)
            assert state.decidable
            options = domain.space.candidates(state)
            assert options and all(isinstance(c, Candidate) for c in options)
            tokens, slots = domain.space.tokens(state)
            assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
            assert all(c.ref in slots for c in options if c.ref is not None)
            for k in domain.space.spec.kinds:
                assert k.first + k.modifiers <= domain.space.spec.groups[k.group].heads
            controller = domain.controller()
            controller.start(options[0].choice, state)
            saved = world.snapshot()
            act = controller.press(state)
            assert isinstance(world.step(act), Step)
            world.restore(saved)
            assert source.read(world) == state


def test_freeway_meets_the_interfaces():
    domain = registry.load("freeway")
    assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
    for kind in domain.practices:
        world = domain.practice(5, kind)
        assert isinstance(world, World) and isinstance(world, Practice)
        world.reset()
        source = domain.truth_source()
        source.reset()
        state = source.read(world)
        assert state.decidable
        options = domain.space.candidates(state)
        assert options and all(isinstance(c, Candidate) for c in options)
        tokens, slots = domain.space.tokens(state)
        assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
        assert all(c.ref in slots for c in options if c.ref is not None)
        for k in domain.space.spec.kinds:
            assert k.first + k.modifiers <= domain.space.spec.groups[k.group].heads
        controller = domain.controller()
        controller.start(options[0].choice, state)
        saved = world.snapshot()
        act = controller.press(state)
        assert isinstance(world.step(act), Step)
        world.restore(saved)
        assert source.read(world) == state


def test_hopper_meets_the_interfaces():
    domain = registry.load("hopper")
    assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
    for kind in domain.practices:
        world = domain.practice(5, kind)
        assert isinstance(world, World) and isinstance(world, Practice)
        world.reset()
        source = domain.truth_source()
        source.reset()
        state = source.read(world)
        assert state.decidable
        options = domain.space.candidates(state)
        assert options and all(isinstance(c, Candidate) for c in options)
        tokens, slots = domain.space.tokens(state)
        assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
        assert all(c.ref in slots for c in options if c.ref is not None)
        for k in domain.space.spec.kinds:
            assert k.first + k.modifiers <= domain.space.spec.groups[k.group].heads
        controller = domain.controller()
        controller.start(options[0].choice, state)
        saved = world.snapshot()
        act = controller.press(state)
        assert isinstance(world.step(act), Step)
        world.restore(saved)
        assert source.read(world) == state


def test_breakout_meets_the_interfaces():
    domain = registry.load("breakout")
    assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
    for kind in domain.practices:
        world = domain.practice(5, kind)
        assert isinstance(world, World) and isinstance(world, Practice)
        world.reset()
        source = domain.truth_source()
        source.reset()
        state = source.read(world)
        assert state.decidable
        options = domain.space.candidates(state)
        assert options and all(isinstance(c, Candidate) for c in options)
        tokens, slots = domain.space.tokens(state)
        assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
        assert all(c.ref in slots for c in options if c.ref is not None)
        for k in domain.space.spec.kinds:
            assert k.first + k.modifiers <= domain.space.spec.groups[k.group].heads
        controller = domain.controller()
        controller.start(options[0].choice, state)
        saved = world.snapshot()
        act = controller.press(state)
        assert isinstance(world.step(act), Step)
        world.restore(saved)
        assert source.read(world) == state


def test_reacher_meets_the_interfaces():
    domain = registry.load("reacher")
    assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
    for kind in domain.practices:
        world = domain.practice(5, kind)
        assert isinstance(world, World) and isinstance(world, Practice)
        world.reset()
        source = domain.truth_source()
        source.reset()
        state = source.read(world)
        assert state.decidable
        options = domain.space.candidates(state)
        assert options and all(isinstance(c, Candidate) for c in options)
        tokens, slots = domain.space.tokens(state)
        assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
        assert all(c.ref in slots for c in options if c.ref is not None)
        for k in domain.space.spec.kinds:
            assert k.first + k.modifiers <= domain.space.spec.groups[k.group].heads
        controller = domain.controller()
        controller.start(options[0].choice, state)
        saved = world.snapshot()
        act = controller.press(state)
        assert isinstance(world.step(act), Step)
        world.restore(saved)
        assert source.read(world) == state


def test_pendulum_meets_the_interfaces():
    domain = registry.load("pendulum")
    assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
    for kind in domain.practices:
        world = domain.practice(5, kind)
        assert isinstance(world, World) and isinstance(world, Practice)
        world.reset()
        source = domain.truth_source()
        source.reset()
        state = source.read(world)
        assert state.decidable
        options = domain.space.candidates(state)
        assert options and all(isinstance(c, Candidate) for c in options)
        tokens, slots = domain.space.tokens(state)
        assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
        assert all(c.ref in slots for c in options if c.ref is not None)
        for k in domain.space.spec.kinds:
            assert k.first + k.modifiers <= domain.space.spec.groups[k.group].heads
        controller = domain.controller()
        controller.start(options[0].choice, state)
        saved = world.snapshot()
        act = controller.press(state)
        assert isinstance(world.step(act), Step)
        world.restore(saved)
        assert source.read(world) == state


def test_block_smb_has_nothing_of_the_real_game_in_it():
    # Fast and cheap: no emulator, no network, none of the game's pictures or levels.
    modules = imported("retroagi/domains/smb/sim", "retroagi/domains/smb/distilled_world.py")
    assert not [m for m in modules if m.split(".")[0] in (*DEEP_LEARNING, "retro")]
    assert not [m for m in modules if m.startswith("retroagi.domains.smb.nes")]
    code = "".join(path.read_text() for path in Path("retroagi/domains/smb/sim").rglob("*.py"))
    assert "pygame.image" not in code and "full_smb" not in code
    # Its practice worlds are drawn at random from the game's pieces: none is a real level's layout.
    from retroagi.domains.smb.sim.levels import SCENE_KINDS

    assert registry.load("smb").practices == ("level", *SCENE_KINDS)


def test_super_mario_bros_meets_the_interfaces():
    domain = registry.load("smb")
    assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
    world = domain.practice(3)
    assert isinstance(world, World) and isinstance(world, Practice)
    world.reset()
    source = domain.truth_source()
    source.reset()
    state = source.read(world)
    assert state.decidable
    options = domain.space.candidates(state)
    assert options and all(isinstance(c, Candidate) for c in options)
    tokens, slots = domain.space.tokens(state)
    assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
    assert all(c.ref in slots for c in options if c.ref is not None)
    # Each kind of choice names a token group and heads that group has.
    for kind in domain.space.spec.kinds:
        assert kind.first + kind.modifiers <= domain.space.spec.groups[kind.group].heads
    controller = domain.controller()
    controller.start(options[0].choice, state)
    saved = world.snapshot()
    assert isinstance(world.step(controller.press(state)), Step)
    world.restore(saved)
    assert source.read(world).body == state.body


def test_pong_meets_the_interfaces():
    domain = registry.load("pong")
    assert isinstance(domain.space.spec, ChoiceSpec) and domain.ends.index("infeasible") >= 0
    for kind in domain.practices:
        world = domain.practice(5, kind)
        assert isinstance(world, World) and isinstance(world, Practice)
        world.reset()
        source = domain.truth_source()
        source.reset()
        state = source.read(world)
        assert state.decidable
        options = domain.space.candidates(state)
        assert options and all(isinstance(c, Candidate) for c in options)
        tokens, slots = domain.space.tokens(state)
        assert [t.shape[-1] for t in tokens] == [g.width for g in domain.space.spec.groups]
        assert all(c.ref in slots for c in options if c.ref is not None)
        for k in domain.space.spec.kinds:
            assert k.first + k.modifiers <= domain.space.spec.groups[k.group].heads
        controller = domain.controller()
        controller.start(options[0].choice, state)
        saved = world.snapshot()
        assert isinstance(
            world.step(controller.press(state) if controller.event is None else domain.idle), Step
        )
        world.restore(saved)
        assert source.read(world) == state
