# Pong: the second domain

Pong (the Atari 2600 cartridge) is the second game the framework is to
play, after Super Mario Bros. The same rules hold as for Mario
([requirements.md](requirements.md)): the real game is used to train
seeing, to measure how the game behaves so that a fast practice world
behaves the same, and to score the finished system; the policy learns in
the practice world, Block Pong, alone.

## The real game

`retroagi/domains/pong/game.py` plays the cartridge in stable-retro's
emulator (game `Pong-Atari2600`). The agent plays the right-hand paddle
with three actions: nothing, knob up, knob down. The game's memory gives
the ball's left and top, each paddle's top, the knob reading and both
scores; it is read for measuring and scoring only.

The cartridge image comes from the Arcade Learning Environment's package
(`ale-py` on PyPI, which carries the Atari 2600 cartridges for research
use): its `pong.bin` matches stable-retro's checksum and is imported once
with `python -m retro.import FOLDER`.

## How the game behaves (measured 2026-11-15)

`scripts/dev/pong_measure.py` plays the game and reads its memory every
frame; the game's memory also holds the ball's direction across (0xBA), its
vertical speed (0xB8), our paddle where it is drawn (0xB3, a frame behind),
a frame count (0x88) and the frames left before a serve (0x8B). In the
game's units (pixels; heights grow downward; one step a frame), in the
order the game applies them each frame:

| Rule | Measured |
|---|---|
| The ball across | 1 pixel a frame, always |
| The ball up or down | its speed: 0, 1, 2 or 3 pixels a frame, up or down |
| The walls | going up at height 45 or less, or down at 206 or more, it turns, with a pixel more that frame |
| Our paddle | turns the ball while it is at x 188 to 192 and its height, rounded down to even (the game draws in two-scanline rows), is from 2 above the paddle's drawn top to 15 below (from 4 above for a ball falling 2 a frame from an odd height) |
| Their paddle | turns it at x 64 to 68, from 4 above its top to 14 below |
| The bounce | by the ball's height minus the paddle's top: 4 or more above sends it 3 a frame up, −3 to 0 two up, 1 to 4 one up, 5 to 8 level, 9 to 12 one down, 13 and below two down. A paddle that moves onto a ball still in its reach turns it there |
| The opponent | moves 2 pixels a frame toward lining its top up with the ball's height after the ball's move (toward 0 while the ball is out of play), except when the frame count is a multiple of 8: a ball moving 2 a frame up or down outruns it. At a serve it is first put at 128 |
| A point | the ball reaching x 205 (past us) or 52 (past them) scores; it stays there a frame, then is out of play 63 frames |
| The serve | toward the side that lost the point (toward them at the game's start), from x 127 (toward them) or 129 (toward us), one pixel a frame up from height 127 or down from 129, as the ball was going up or down (down if level) |
| Our paddle | on every frame whose count is odd, its top moves halfway to the knob's reading, rounded down: it stays between 38 and 219 |
| The knob | a hidden knob the buttons turn; the game reads it as 38 (top) to 220 (bottom), shown in memory (0x84) on alternate frames |

**The knob, exactly.** The emulator's own source (stable-retro's Stella
core, `Paddles.cxx` and `TIA.cxx`) says how it stands the buttons in for a
paddle, and the game agrees with it on every frame. Holding a button turns
a hidden charge (1 to 3855, 2048 at the start) by a step that grows while a
button is held: 0 on the very first frame, then 1, 2, 3, 4, 5, then 60 a
frame. The step stays at 60 from then on, released or not, so in play every
press moves the knob 60 a frame from its first frame. Up turns the charge
down; a turn that would pass an end is not made. The game times the knob's
capacitor two scanlines at a time: its reading is
`6 + 2 × ((cycles + 135) // 152)`, kept within 38 to 220, where `cycles` is
the emulator's charging time for the charge (its 262 scanlines and 59.92
frames a second). The charge goes on past where the reading stops (38 below
charge 376, 220 from 2472): a knob held past an end takes as many frames to
come back before the paddle moves. The knob is not part of the emulator's
saved state: every reset, and every saved state put back, starts it afresh
at 2048 with the step not yet grown, so our paddle heads for 181 until a
button is pressed.

## Block Pong

`retroagi/domains/pong/block_pong.py` is these rules in plain arithmetic
(`knob.py` the knob's), with nothing of the game loaded: one frame is a
few comparisons and additions, about 0.002 ms on one processor core (a
test keeps it under 0.1 ms).
Its state is a lookup: the ball's place, direction and speed, both
paddles, the knob, the frame count, the serve's wait and the score.

`scripts/dev/pong_compare.py` checks it against the game: before every
frame Block Pong is put in the game's state, both take the same action,
and every part of the state after is compared. Over 200,000 frames, with
the ball turned by our paddle 678 times:

| Part | Frames it disagrees on |
|---|---|
| Our paddle, as it is and as drawn | 0 |
| Their paddle | 0 |
| The serve's wait, the score | 0 |
| The ball's place, direction and speed | 17 |

The 17 are all a ball grazing our paddle's top pixel or two (or meeting
it at a wall), where what the game decides depends on how the hardware
draws the frame: about one paddle meeting in 40 at the rim. A test keeps
the agreement (`scripts/tests/test_pong_game.py`).

## The domain

`retroagi/domains/pong/domain.py` gives the framework what it asks of a
domain ([framework.md](framework.md)); nothing in the framework changed
for it but one thing a domain may now say: how long a choice may last
(`longest`).

**The choices.** While the ball comes toward us: return it with one of
five parts of our paddle (its top edge, upper part, middle, lower part,
bottom edge), which send it back steeply up, up, level, down or steeply
down. A return lasts until the ball comes back (or the point ends), so
what it leads to includes whether the opponent reaches it. Otherwise:
rest at one of three heights until the ball comes toward us.

**The controller** (`controller.py`), in plain arithmetic: it moves our
paddle by choosing the charge to turn the knob to. For a return it tries a
few plans in Block Pong's own rules from the present state (the ball's
flight, the knob, the paddle; the opponent plays no part in the ball's way
to us) and keeps the first that meets the ball with the chosen part: a
charge to turn to, or a charge and then its neighbour from a timed frame,
since a paddle at rest sits only every 5 or 6 pixels and a part is 4 tall.
Starting a return takes under half a millisecond as a rule (3 at the 90th
percentile), pressing on a few microseconds. Of 1,000 returns asked for in
random situations, 993 met the ball with the part chosen and 7 were
refused, 5 of them a part the paddle cannot bring to the ball's height.

**The practice worlds** (`world.py`): one point of Block Pong from a
situation drawn at random from the game's own ranges (a serve to come, or
a ball in flight anywhere, either way, at any of its speeds; the paddles
anywhere; our knob at rest or, as after the real game is reset, fresh),
and the "return" skill scene, passed once our paddle has turned the ball.
Losing the point is a death, winning it finishes the task; each return is
progress.

**The state** is Block Pong's own (a lookup); in the real game it is read
from the game's memory (`real.py`), the hidden knob followed from the
agent's own presses, or from the screen alone (below).

**What the hand-written chooser does** (`scripted_chooser.py`: every
return with the middle of the paddle). In 200 practice points it lost
none, won 24 and kept the other 176 rallies going until the 4,000-frame
limit: a level return comes straight back. In the real game, from its
memory, it returned the ball 250 times in 60,000 frames without a miss and
without a point either way. Sampling every candidate's outcome in 20
practice points (955 returns and rests, 3.5 seconds on one core) shows
what there is to learn: a return off the paddle's top or bottom edge won
the point 43% and 35% of the time, one off its other parts never. A rule
written by hand from that (always the bottom edge, the top edge where the
bottom cannot be done) wins the real game 21 to 0; the outcome network is
to find it in Block Pong alone.

## The outcome network

Learned from nothing in Block Pong alone, with the framework's commands
unchanged (`DOMAIN=pong scripts/learn_in_block_smb.sh pong1`, 2026-11-16):
three rounds of sampling every candidate's outcome in 300 random points
and 400 return scenes, training (40,000 steps) and the exam on 100 points
and 100 scenes not trained on; 45 minutes in all (kept as
`data/outcome/outcome_pong1.pt`). Each round's network won
all 100 exam points and passed all 100 scenes (the hand-written chooser
wins 5 of 20, the rest rallies that never end).

In the real game it won 21 to 0 in all 4 plays from the game's memory and
in all 4 from the screen, with 24 returns for the 21 points, about 8,670
frames (2.4 minutes) a game. What it chose: the paddle's top edge for most
returns (18 of 24), the bottom edge or the part above it where the top
edge could not reach, and a rest at the middle while the ball goes away.

Its chance of death has next to nothing to learn from, and needs nothing:
of the 27,665 choices sampled in the three rounds, 18 lost the point, all
in one practice point where the ball could not be reached at all and every
candidate lost alike. In Pong as the controller plays it, no choice ever
decides whether a point is lost.

## Seeing

The real game is played from the screen by two parts (`real.py`'s vision
source): a network that reads each frame, and a tracker that follows the
exact state from what it reads. The knob is the agent's own, followed from
its presses as with the memory.

**What the screen shows** (measured against the game's memory, 2026-11-16).
The ball is drawn at its left minus 49 and, as a rule, its top minus 14;
their paddle at its top minus 15 (it is always at an even height); our
paddle as it is drawn this frame (`drawn`, where it was a frame before),
but in two-line rows: a drawn top of 2k-1 or 2k looks the same. A paddle
near a wall is partly hidden behind it, as is a ball in a wall's rows. The
scores are drawn above the top wall, theirs on the left, ours on the right,
a frame after they change. Not drawn at all: the ball's speed and
direction, the game's frame count (their paddle rests every eighth frame,
ours moves every second), the serve's wait.

**The vision network** (`vision.py`) reads one screen and gives, for each
of the ball's left and top, our paddle's drawn top, their top and the two
scores, how likely each value is, in the game's own units. Three layers of
3x3 convolutions at full resolution make one map per placed thing; a left
is read from the map's strongest value in each column, a height from the
strongest in each row, and a coarse view of the whole screen adds to both
(a paddle half behind a wall is placed by what shows of it); each score is
read from its own half of the band above the walls (read from the whole
band, the network learned which scores come together and misread pairs it
had not seen). It learned from 200,000 frames of whole real games, in 8
parts of 25,000 frames, labelled from the memory. Each point was played
either by the agent on the game's memory, returning off a part of the
paddle drawn at random with the edges favoured, or by held random buttons,
the share of each drawn anew for each game, so the games end anywhere from
21-0 to 0-21 and both scores are seen through their whole range. 8,000
steps on the GPU. On the part it did not learn from (25,000 frames, every
score of both sides):

| | most likely value right | the true value given 1% or more |
|---|---|---|
| the ball's left | 99.8% | 99.95% |
| the ball's top | 99.0% | 99.9% |
| our paddle's drawn top | 67.9% (two values look alike) | 98.9% |
| their paddle's top | 98.3% | 99.8% |
| our score, theirs | 99.9% (every value at least 99.3%) | 99.9% |

**The tracker** (`seeing.py`, no network) keeps every exact Block Pong
state the screen allows. Each frame it steps each by Block Pong's own
rules with the button the agent pressed, weighs each by how likely the
network finds what it shows there (the weights add up over frames, older
ones fading, since the network's slight steady preference between two
heights drawn alike is no evidence), and drops those far behind the best.
When even the best no longer fits (the network or the rules went wrong
somewhere) it starts again from what the screen shows: every likely place,
both directions, every speed and every point in the opponent's eight-frame
rhythm, which the next frames thin out. It starts only while the ball is in
play, and gives a state only once the likely ones agree on the ball's
direction and speed; until then the agent waits. The returns are counted
from the states it gives (the ball turned from coming to going away on our
side), so starting again forgets none. On the same held-out games
(`scripts/dev/pong_seeing_check.py`), with the ball in play, it gave a
state in 99.7% of 20,795 frames, and was wrong in:

| | share of frames wrong |
|---|---|
| the ball's left | 0 |
| the ball's top | 0.08% |
| its direction across, its vertical speed | 0, 0.01% |
| our paddle (where it is, where it is drawn) | 1.5% |
| their paddle | 0.01% |
| the opponent's eight-frame rhythm | 3.0% |
| the score | 0 |

Our paddle at rest may sit on either of two heights the screen draws
alike (the knob holds it at its reading or one above), so there it is a
guess until it moves. The network takes 0.74 ms a frame on the GPU, the
tracker 0.02 ms on the processor.

With a stand-in for the network that sees exactly what the screen allows
(heights in two-line rows), the tracker settles on the exact state in
5,971 of 5,979 frames of Block Pong (`scripts/tests/test_pong_seeing.py`).

## Distilling Block Pong from interaction (2026-12-08)

Block Pong above was measured and written by hand. As the first end-to-end
proof of the two-stage distillation thesis ([roadmap.md](roadmap.md), Phase 4),
`retroagi/domains/pong/distill.py` now distills a complete, fast Block Pong
automatically from bounded exploratory play in the real emulator — with no
hand-written wall bounds, paddle zones, bounce table, opponent cadence, or
serve timing — and compiles the discovered rules into
`retroagi/domains/pong/distilled_world.py` (`--use world=distilled`).

**Stage 1: world distillation from bounded interaction.** Playing 16,000
exploratory frames in the emulator (about 13 seconds) recovers:

| Rule | Real game | Distilled (`artifacts/pong/distilled_world.json`) |
|---|---|---|
| Ball horizontal speed, walls, wall bounce nudge | `1`, `(45, 206)`, `1` | `1`, `(45, 206)`, `1` |
| Our paddle contact x-zone, height range, cadence | `(188, 192)`, `(38, 219)`, `2` | `(188, 192)`, `(38, 219)`, `2` |
| Opponent contact x-zone, step, hidden rest cadence | `(64, 68)`, `2`, `8` | `(64, 68)`, `2`, `8` |
| Scoring x-lines and serve wait | `205`, `52`, `63` | `205`, `52`, `63` |
| Bounce speed table (`-4` to `+16`, 21 offsets) | 6 bands (`-3` to `+2`) | **21 of 21 offsets exact** |

On 5,000 held-out frames of real Atari Pong, the distilled world agrees
exactly on **99.94%** of ball frames (**100.00%** within 2 pixels),
**100.00%** of our paddle frames, **99.94%** of opponent frames, and
**100.00%** of scores, while running in plain arithmetic at **310,000 to
702,000 frames a second** (5,100× to 11,700× real-time) with no emulator or
deep-learning imports. A companion unsupervised pixel mode (`--source pixels`)
also discovers the playfield walls, ball, agent paddle (by action-motion
correlation), opponent paddle, speeds, and period-8 rest cadence directly
from raw RGB screens with zero game-memory reads.

**Stage 2: policy training and zero-shot transfer.** Using the framework's
unchanged commands inside `--domain pong --use world=distilled` (where both
the practice world and the fast controller use only the distilled rules):

- Sampling 250 random points and 300 return scenes (14,533 choices) took 19
  seconds; training a fresh outcome network for 15,000 steps took about 3
  minutes (`artifacts/block_pong/outcome_distilled_1/outcome.pt`).
- On the distilled practice exam: **100 of 100** random points won and
  **100 of 100** return scenes passed.
- Deployed zero-shot to real Atari Pong (`--use world=distilled`): won
  **21 to 0** in **4 of 4** plays from game memory and **4 of 4** plays from
  the screen alone (8,658 to 8,676 frames a game, zero points conceded).
- **Zero-RAM, zero-vision-CNN deployment (`--source pixels`, 2026-12-09):**
  `PixelSource` (`retroagi/domains/pong/real.py`) runs the generic unsupervised
  raw-RGB entity discoverer (`retroagi/framework/world_distill.discover_pixel_layout`
  with unsupervised color-preserving bar masking and wall-clip handling) and
  feeds extracted entity coordinates directly into `Seeing` (stepped by
  `DistilledPongModel.step`), with **zero RAM reads and zero trained vision
  CNN**. On real Atari Pong it shuts out the opponent **21 to 0** in **4 of 4**
  plays (`8,658` to `8,676` frames a game, zero points conceded).
- **Zero-search compiled fast skill (`--use controller=distilled`, 2026-12-09):**
  `distill_pong_fast_skill()` compiles Pong's multi-frame rollout search planner
  into a tiny pure-NumPy 48×48 `CompiledSkillPolicy` (`artifacts/pong/fast_skill.json`,
  trained in `1.98s`, running in **`0.0093 ms/step`** with an exact `0.0 px`
  closed-form wall-bounce arrival formula and zero rollout search). Deployed
  zero-shot to real Atari Pong with `--use world=distilled --use controller=distilled`:
  wins **21 to 0** in **4 of 4** memory plays, **4 of 4** vision plays, and
  **4 of 4** raw-pixel plays (`--source pixels`, **`8,198` to `8,216` frames**,
  zero hand-coded physics, zero rollout search, zero RAM, zero vision CNN).

## Next

1. Extend unsupervised raw-pixel entity discovery from fixed-camera games like
   Pong to scrolling multi-entity scenes like Super Mario Bros.
