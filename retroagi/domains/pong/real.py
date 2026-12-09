"""The real Pong as the agent plays and is scored in it: a whole game to 21
in the emulator (game.py), and the state from the game's memory.

Nothing here learns, and nothing learned is shaped by it: the real game
only scores (docs/requirements.md). The state from memory is Block Pong's
own state as the game keeps it (the same parts, the same units: scripts/
dev/pong_compare.py shows they agree), with the hidden knob followed from
the agent's own presses: it starts afresh at every reset (knob.py), and
its rule is exact.
"""

from retroagi.framework.interfaces import Step

from .block_pong import PongState
from .game import RealPong
from .knob import Knob
from .world import RETURN, WON

SCORING = 63  # the serve's wait as the point is scored (block_pong.SERVE_WAIT)


def state_from_memory(m, knob: Knob, returns: int = 0) -> PongState:
    """Block Pong's state for the game's memory ``m`` and the knob."""
    scored = int(m.serve_wait == SCORING and m.ball_y != 0)
    return PongState(m.ball_x, m.ball_y, m.across, m.speed, m.our_paddle, m.our_drawn, m.their_paddle, m.frame,
                     m.serve_wait, scored, (m.our_score, m.their_score), knob, returns)


class RealPongWorld:
    """A whole game of the real Pong, from its start."""

    settled = True

    def __init__(self, level: str = "Start", start_state: bytes = None):
        self.game = RealPong(level)
        self.start_state = start_state
        self.points, self.returns, self.last = (0, 0), 0, None
        self.screen = None  # the last screen shown (what seeing reads)

    def reset(self) -> None:
        self.screen = self.game.reset()
        if self.start_state is not None:
            self.game.load(self.start_state)
            self.screen = None  # nothing of the loaded state is drawn until its first frame
        self.returns, self.last = 0, self.game.memory()
        self.points = (self.last.our_score, self.last.their_score)

    def step(self, action: int) -> Step:
        self.screen, _, over = self.game.step(action)
        m = self.game.memory()
        if self.last is not None and self.last.across == 1 and m.across == -1 and m.ball_x > 128:
            self.returns += 1
        self.last = m
        self.points = (m.our_score, m.their_score)
        if over:
            return Step(over=True, died=m.their_score > m.our_score, finished=m.our_score > m.their_score)
        return Step()

    @property
    def progress(self) -> float:
        return RETURN * self.returns + WON * self.points[0]

    furthest = progress

    @property
    def score(self) -> float:
        return float(self.points[0] - self.points[1])

    def close(self) -> None:
        self.game.close()


class MemorySource:
    """The state from the real game's memory, the knob followed from the
    agent's presses."""

    def __init__(self):
        self.knob = Knob(step=0)

    def reset(self) -> None:
        self.knob = Knob(step=0)

    def read(self, world) -> PongState:
        state = state_from_memory(world.game.memory(), self.knob, world.returns)
        return state.copy()

    def acted(self, action: int) -> None:
        self.knob.press(action)


DEFAULT_VISION = "data/pong_vision/vision.pt"


class VisionSource:
    """The state from the screen alone: the vision network's reading of
    each frame (vision.py), followed by the tracker (seeing.py), with the
    knob followed from the agent's presses. None (the agent waits) until
    the tracker follows the ball."""

    def __init__(self, model, step_fn=None):
        from .seeing import Seeing

        self.model = model
        self.seeing = Seeing(step_fn=step_fn) if step_fn is not None else Seeing()
        self.reset()

    def reset(self) -> None:
        self.knob = Knob(step=0)
        self.seeing.reset()

    def read(self, world):
        from .vision import read

        if world.screen is None:
            return None
        return self.seeing.observe(read(self.model, world.screen), self.knob)

    def acted(self, action: int) -> None:
        self.knob.press(action)
        self.seeing.acted(action)


class PixelSource:
    """Zero-RAM, zero-vision-network state source: discovers the playfield and
    entities unsupervised from raw RGB screens (framework/world_distill.py) and
    tracks exact states with ``Seeing`` (using the distilled world's step rule
    when supplied) + the agent's knob presses."""

    def __init__(self, distilled_model=None):
        from .seeing import Seeing

        self.distilled_model = distilled_model
        step_fn = distilled_model.step if distilled_model is not None else None
        self.seeing = Seeing(step_fn=step_fn) if step_fn is not None else Seeing()
        self.layout = None
        # Screen-to-playfield alignment derived from discovered walls/paddles.
        self._dx = 49
        self._dy = 14
        try:
            self._calibrate()
        except RuntimeError:
            # If an emulator instance is already open in this process, layout
            # will be derived directly from the first live frame.
            self.layout = None
        self.reset()

    def _layout_from_frame(self, screen) -> None:
        import numpy as np

        from retroagi.framework.world_distill import PixelLayout

        h, w, _ = screen.shape
        mid_color = np.median(screen[h // 3 : 2 * h // 3], axis=(0, 1)).astype(np.uint8)
        bg = np.broadcast_to(mid_color, (h, w, 3)).copy()
        row_std = screen.std(axis=1).mean(axis=1)
        row_diff = np.abs(screen.mean(axis=1) - mid_color).mean(axis=1)
        wall_rows = np.where((row_std < 3.0) & (row_diff > 15.0))[0]
        upper = wall_rows[wall_rows < h // 3]
        lower = wall_rows[wall_rows > 2 * h // 3]
        play_y_min = int(upper.max() + 1) if len(upper) else 34
        play_y_max = int(lower.min()) if len(lower) else 194
        self.layout = PixelLayout(
            background=bg,
            play_y_min=play_y_min,
            play_y_max=play_y_max,
            agent_x_band=(138, 145),
            other_x_bands=[(14, 21)],
        )
        if self.distilled_model is not None:
            self._dx = int(self.distilled_model.our_turn_x[0] - 139)
            self._dy = int(self.distilled_model.top_wall - (play_y_min - 3))

    def _calibrate(self) -> None:
        from retroagi.framework.world_distill import discover_pixel_layout

        from .game import DOWN, UP

        game = RealPong()
        game.reset()
        screens, actions = [], []
        for t in range(260):
            act = UP if (t // 65) % 2 == 0 else DOWN
            scr, _, over = game.step(act)
            screens.append(scr)
            actions.append(act)
            if over:
                game.reset()
        game.close()
        self.layout = discover_pixel_layout(screens, actions, up_action=UP, down_action=DOWN)
        if self.distilled_model is not None:
            # Align discovered right paddle band & top wall to the distilled model's frame.
            our_col = self.layout.agent_x_band[0] + 2
            self._dx = int(self.distilled_model.our_turn_x[0] - (our_col - 1))
            self._dy = int(self.distilled_model.top_wall - (self.layout.play_y_min - 3))

    def reset(self) -> None:
        self.knob = Knob(step=0)
        self.seeing.reset()

    def _pixel_logp(self, screen) -> dict:
        import numpy as np

        from retroagi.framework.world_distill import extract_pixel_entities

        if self.layout is None:
            self._layout_from_frame(screen)
        bx_s, by_s, our_s, others_s = extract_pixel_entities(screen, self.layout)
        their_s = others_s[0] if others_s else None

        def peak(center: int, size: int = 256, spread: tuple = (0,)) -> np.ndarray:
            lp = np.full(size, -12.0, dtype=np.float64)
            for off, bonus in spread:
                idx = center + off
                if 0 <= idx < size:
                    lp[idx] = max(lp[idx], bonus)
            # Normalize to valid log-probabilities.
            m = lp.max()
            return lp - (m + np.log(np.exp(lp - m).sum()))

        top_clip = self.layout.play_y_min
        bot_clip = self.layout.play_y_max
        if by_s > 0:
            ball_x = peak(bx_s + self._dx, 256, ((0, 0.0), (-1, -2.5), (1, -2.5)))
            if by_s <= top_clip + 2:
                # Ball partially hidden behind top wall: top of visible stub is clipped downward.
                ball_y = peak(by_s + self._dy, 256, tuple((off, 0.0) for off in range(-5, 3)))
            elif by_s >= bot_clip - 5:
                # Ball partially hidden behind bottom wall.
                ball_y = peak(by_s + self._dy, 256, tuple((off, 0.0) for off in range(-2, 6)))
            else:
                ball_y = peak(by_s + self._dy, 256, ((0, 0.0), (1, -0.5), (-1, -1.0), (2, -2.5)))
        else:
            # Brief 1-2 frame ball-wall or ball-paddle occlusion carries no
            # x-position evidence; keep Seeing hypotheses locked across wall
            # bounces while still favoring y=0 on multi-frame serves.
            ball_x = np.zeros(256, dtype=np.float64)
            ball_y = np.full(256, -1.5, dtype=np.float64)
            ball_y[0] = 0.0
        if our_s is None:
            our_drawn = np.full(256, -np.log(256.0), dtype=np.float64)
        elif our_s <= top_clip + 1:
            # Paddle partly behind top wall: flat over clipped range [38..top_clip+dy+1].
            hi = min(255, top_clip + self._dy + 1)
            our_drawn = peak(hi, 256, tuple((v - hi, 0.0) for v in range(38, hi + 1)))
        else:
            our_drawn = peak(our_s + self._dy, 256, ((0, 0.0), (-1, 0.0), (1, -1.5), (2, -3.0)))

        if their_s is None:
            theirs = np.full(256, -np.log(256.0), dtype=np.float64)
        elif their_s <= top_clip + 1:
            hi = min(255, top_clip + self._dy + 2)
            theirs = peak(hi, 256, tuple((v - hi, 0.0) for v in range(0, hi + 1)))
        else:
            theirs = peak(their_s + self._dy + 1, 256, ((0, 0.0), (-1, -1.5), (1, -1.5), (2, -3.0)))

        # Score digits are not needed for gameplay; zero log-penalty avoids
        # biasing Seeing's FLOOR threshold downward on every frame.
        flat_score = np.zeros(22, dtype=np.float64)
        return {
            "ball_x": ball_x,
            "ball_y": ball_y,
            "our_drawn": our_drawn,
            "theirs": theirs,
            "our_score": flat_score,
            "their_score": flat_score,
        }

    def read(self, world):
        if world.screen is None:
            return None
        return self.seeing.observe(self._pixel_logp(world.screen), self.knob)

    def acted(self, action: int) -> None:
        self.knob.press(action)
        self.seeing.acted(action)
