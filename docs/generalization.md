# How general is it? Measurements on levels nothing was tuned on

The agent's rules, its simulator and its constants were written while
watching two levels of the game, World 1-1 and World 5-1. This page
measures what that work is worth on levels nobody looked at.

## The rule (user, 2026-11-11)

The project stands in for a robot, which cannot be trained or debugged in
its real situation: a trained, working system must exist before it meets
the real environment. So the real game may be looked at for three things
only:

1. **to train seeing** (the vision network: there is no way around it);
2. **to make Block SMB behave as the game does** (measured from the game's
   memory: copying how a system behaves is a far simpler problem than
   learning to play in it). Its behaviour, not its graphics and not its
   levels: Block SMB is meant to be fast, cheap and drawn as plain blocks,
   and no model may learn a real level's layout;
3. **to score the finished system.**

All of the owner's requirements, word for word, are in
[requirements.md](requirements.md).

The policy, everything that decides and controls, is learned from Block
SMB alone. A failure in the real game may only be turned into the
question "what does Block SMB lack, or do differently?"; Block SMB is
corrected, the policy learns again there, and it is debugged on fresh
Block SMB levels.

**The first two rounds below broke this rule.** Deaths on real levels were
traced and the agent changed to answer them; a dynamics model was shaped
against recordings of real levels; "development levels" of the real game
were declared for the purpose. What they measured stands as measurement.
What they changed in the policy was put back the same day, each change
first scored where it should have been, on 100 fresh Block SMB levels
(plays finished of 200, network `outcome_20261109d`):

| The policy | Finished |
|---|---|
| As before the rounds (hand-written motion rules, one choice a frame) | 188 |
| The dynamics model fitted to what is seen | 187 |
| A refused choice answered in the same frame | 184 |
| Both | 185 |

None earns its place in Block SMB, so none is kept: the rules are the
default again, a choice is tried once a frame, and outcomes are sampled as
before (the "danger" answer, drawn from a death on a real level, is gone;
the resampling begun with it was stopped). The fitted model remains as a
named alternative (`--use dynamics=observed`), an experiment until Block
SMB gives it a reason. What stays from the rounds is what the rule allows:
the measuring tools, and corrections to Block SMB itself (its walkers fall
as the game's do, a standing enemy stands exactly, every thing has its
track). With those corrections the hand-written chooser finishes 192 of
the 200 plays and the network's 183: the network learned in the Block SMB
of before, and is due to learn again in this one.

The real-game numbers further down are of the policies of those rounds,
not of the present one.

## How far from a working agent

Three numbers, on the held-out levels (`scripts/dev/scorecard.py FOLDER`):

| | First contact | After the second round | Learned in Block SMB alone (2026-11-18) | A working agent |
|---|---|---|---|---|
| Whole levels finished from the screen alone | 0 of 32 plays | 0 of 32 | 2 of 32 | most |
| Tries at an obstacle that fail, from the screen alone | 47% | 41% | 17% | about 2% |
| The same with exact positions in place of seeing | 35% | 24% | 20% | about 2% |

(The first two columns are of policies changed by hand while watching real
levels, which the rule below forbids and which were put back. The third is
of the present policy: its deciding network learned in Block SMB alone,
`outcome_sided_20261117`.)

A level has about 35 obstacles, so half its plays finish only when about 2%
of tries at an obstacle fail (0.98 to the 35th is a half), and 9 in 10 at
about 0.3%. The agent now passes 5.9 obstacles between failures from the
screen and 5.0 with exact positions; it needs about 50. World 1-1, one of
the two levels it was built on, it finishes from the screen in 6 of its 8
plays.

"With exact positions" (elsewhere here: "from game memory") is a measuring
device, not the agent: the positions of Mario, the enemies and the ground
are read from the emulator's memory and handed to the agent in place of
what it would see. It shows what choosing and controlling lose by
themselves. The agent proper is given the screen's picture and nothing
else ("from vision").

## Learning from Block SMB alone: how it is set up (2026-11-11)

Each piece has its own data and its own test:

| Piece | Made or learned from | Tested by |
|---|---|---|
| Seeing (the vision network) | frames of the real game | frames of the real game not trained on |
| Block SMB (how it behaves) | the real game's memory | the same situation in both, compared (`nes/clone.py --check`, `nes/dynamics_check.py`) |
| Deciding (the outcome network) | every choice tried in Block SMB | the Block SMB exam, on worlds not trained on |
| The whole agent | nothing more | the Block SMB exam; then the real game, to score |

**Which real levels may be looked at.** Worlds 2-1, 3-1 and 5-1 are for
building Block SMB: what pieces they are made of is measured, and Block
SMB's behaviour is checked against them. Worlds 1-1, 4-1, 6-1, 7-1 and 8-1
are for scoring only: the agent is played on them and the score read, and
nothing of them goes into Block SMB. No level's layout, of either set, is
ever a practice world.

**Where the policy's data comes from** (`framework/sampling.py`): in Block
SMB every choice open at a decision is played out from a saved copy of that
moment and its outcome kept. The worlds are

- *skill scenes* (`sim/levels.skill_scene`): a short stretch calling for
  one skill, one piece of the game (a pipe, a pit, enemies, bricks, stairs,
  question blocks, a cannon) or two pieces side by side, with no flag;
- *whole random levels* of the same pieces, where skills follow one another.

Both are drawn at random from the game's pieces. (For a few hours on
2026-11-11 the three building levels, laid out in Block SMB, were a third
kind of practice world. The owner ruled it out the same day, "I don't want
the models learning the full SMB layout", and they were taken out before
any network had trained on them.)

The play that visits the states is an outcome network's own (`--driver`),
with a share of its decisions made at random: a policy learns from where
its own play takes it, and the hand-written chooser is out of the data (it
remains as a yardstick).

**The Block SMB exam** (`framework/practice.py --levels N --scenes N`):
worlds not trained on, counted by kind, so a weak skill shows by name.
Before any new training (100 levels, 100 scenes of each kind, both ways to
play):

| | Whole levels finished | Skill scenes passed |
|---|---|---|
| The hand-written chooser (the yardstick) | 192 of 200 | 1552 of 1600 |
| The outcome network `outcome_20261109d` | 183 of 200 | 1572 of 1600 |

Every scene failed was an enemy scene, and every one of those was the
scene's own fault: its enemy started on top of Mario (since put right: no
piece starts nearer than 5 tiles). Of scenes with a fair start both passed
all.

**What real levels have that Block SMB's generator did not**
(`scripts/dev/piece_catalogue.py`, on the three building levels): pipes 5
and 6 tiles tall (it drew 2 to 4), pieces side by side or one or two tiles
apart (it left 3 to 8 between them), a pit of 8 tiles under a bridge of
floating tiles, and Hammer Bros. The pair scenes now put pieces 0 to 2
tiles apart; the rest is still to be added to the generator, as pieces
drawn at random (a tall pipe with a way up beside it, a bridge of floating
tiles over a long pit, pieces touching in whole levels too).

**Checking that Block SMB behaves as the game does** (`nes/clone.py
--check`): a building level's layout is laid out in Block SMB's format,
Block SMB's Mario is put where the game's Mario is, moving as he moves, and
the same buttons pressed for 16 frames, at a few hundred moments along the
level. He ends within 2 pixels of the game's Mario in 93% (2-1), 96% (3-1)
and 92% (5-1) of them. The layouts lack lifts, what question blocks hold,
blocks that are invisible until hit, the last staircase's upper steps (the
game's memory could not be read once the castle is in view), and the two
Hammer Bros of 3-1. They are kept in `data/full_smb_layouts` for this check
alone.

**Round 1** (`outcome_20261111k`): 2.08 million choices tried in 4,800
skill scenes and 1,000 plays of random levels, the old network's play
visiting the states.

| The Block SMB exam (worlds not trained on; plays got through) | Random levels | Skill scenes |
|---|---|---|
| The hand-written chooser (the yardstick) | 192 of 200 | all with a fair start |
| The old network `outcome_20261109d` | 183 of 200 | all with a fair start |
| Round 1 | 185 of 200 | 1593 of 1600 |

Each count is of plays, not of worlds: 100 random levels played both ways
(for speed, for points) are 200 plays.

*Withdrawn.* While the three laid-out building levels were practice
worlds, the exam also had 200 plays on them: 100 starts, each one of the
three levels entered at its start or at a random spot along it, played
both ways. (Three levels, 200 plays: not 200 levels.) 13 of those plays
reached the flag with the hand-written chooser, 14 with the old network,
17 with round 1. It showed that the policy which passes Block SMB's random
levels does not pass arrangements real levels have, at 2-1's first
staircase, 3-1 before its bridge and 5-1's tall pipe. That is put right by
teaching Block SMB's generator those pieces, not by practising on the
levels: the exam on them is gone with them.

**Round 2 was stopped** (2026-11-11): it had begun to sample outcomes on
the laid-out levels. What it had sampled on them was deleted; what it had
sampled in random levels and skill scenes, with round 1's network playing,
is kept (`outcomes_20261111l`, unfinished).

**The generator widened** (2026-11-11, `sim/levels.py`). What the three
building levels are made of, beyond what the generator drew, was measured
and added as pieces drawn at random:

| In the building levels | Now drawn |
|---|---|
| Pipes 5 and 6 tiles tall, each with something lower to jump from before it | Pipes 2 to 6 tiles; one over 4 has a way up: a lower pipe, a step, or a ledge with a pit between |
| Staircases that only go up (to 5 and 6 tiles), Goombas standing on their steps, a pit at the foot | Staircases up and down, up only (3 to 6 tiles, Goombas on the steps, sometimes a pit at the foot), or a wall with steps down |
| Lone steps, and two of unlike heights side by side (3 then 6) | A step of 1 to 4 tiles, half the time with a second beside it |
| A walkway of floating tiles over a pit 8 tiles wide, five Goombas on it | A bridge: steps up to a walkway over a pit 5 to 8 tiles wide, up to three Goombas on it |
| Brick rows over pits; rows 5 tiles up; rows 11 tiles long; Koopas walking on rows | Pits roofed with bricks a quarter of the time; rows 4 or 5 tiles up and 1 to 11 long, an enemy on one in four |
| Koopas, Goombas and Paratroopas in twos and threes | Files of one to three |
| Pieces touching, or one or two tiles apart | 0 to 8 tiles of floor between pieces in whole levels (it was 3 to 8) |

Lifts and blocks invisible until hit came later (below).

**Hammer Bros** (2026-11-12, from World 3-1's memory: 116 throws, three
jumps, the walk). Block SMB's Hammer Bro has the game's 8 by 24 box (4 in
from each side of its 16 by 24 drawing), walks 8 pixels either way at a
quarter pixel a frame, jumps every 215 or 241 frames up to the floor 64
pixels above (starting 6.25 pixels a frame upward, through the row over
it) or down through what it stands on (3.25 upward), under 0.25 a frame,
and throws a hammer every 49 or 50 frames, now and then one left out. A
hammer is held 13 frames over its head, then thrown toward Mario at 1
pixel a frame, starting 2 upward and falling a sixteenth of a pixel a
frame faster each frame, through everything (in the game: 1 pixel a frame,
gravity 0.0625 within a thousandth, every throw toward Mario). The
generator has a piece of them (3-1's two rows of bricks 4 and 8 tiles up,
a Bro under them and perhaps one on the lower row) and a skill scene of
it. The planner predicts a hammer as a "thrown" thing (falling, through
solids); the game-memory state reads hammers from the game's loose-item
slots, and vision's already tells them (their own type). Never trained
on, the hand-written chooser passes 107 of 200 Hammer Bros scenes and
round 2's network 125.

**Can every world be passed at all?** `sim/passable.py` searches button
presses for a way through a world with its enemies taken out, knowing
nothing of the agent. All 3,000 skill scenes and all 100 whole levels
checked can be passed, so what the agent fails in them is the policy's to
learn, not an arrangement no player could pass.

**The exam on the widened worlds**, before any learning in them (100 random
levels and 100 scenes of each of the ten kinds, both ways to play; counts
are plays):

| | Random levels | Skill scenes | Weakest kind of scene |
|---|---|---|---|
| The hand-written chooser (the yardstick) | 83 of 200 | 1,868 of 2,000 | bridge, 105 of 200 |
| The old network `outcome_20261109d` | 151 of 200 | 1,962 of 2,000 | bridge, 173 of 200 |
| Round 1 | 153 of 200 | 1,987 of 2,000 | two pieces close together, 191 of 200 |

Two things show. The difficulty the real levels had is now in Block SMB's
own random worlds: whole levels fell from 185 of 200 to 153 for the same
network. And the learned chooser carries over to pieces neither it nor the
hand-written one had met far better than the hand-written one does (153
against 83).

**Round 2** (`outcome_20261111m`, 2026-11-11): 2.55 million choices tried in
600 plays of widened random levels and 4,000 skill scenes, round 1's
network playing; trained from nothing on rounds 1 and 2 together (and on
the 0.5 million choices of the stopped first attempt).

| The Block SMB exam on the widened worlds (plays) | Random levels | Skill scenes | Weakest kind of scene |
|---|---|---|---|
| Round 1 | 153 of 200 | 1,987 of 2,000 | two pieces close together, 191 of 200 |
| Round 2 | 170 of 200 | 1,993 of 2,000 | two pieces close together, 193 of 200 |

Bridges are passed every time (200 of 200, from 196). Of the 30 level
plays still failed, 28 are deaths, most where a pit stands by another piece
with enemies about. On outcomes of fresh worlds the network ranks a choice
that kills above one that does not 98% of the time.

Scored on the real game (nothing learned there, nothing looked into):

| | 1-1 from the screen: obstacles | 1-1 from the screen: whole plays | Held-out levels from the screen | Held-out, exact positions | Held-out whole plays from the screen |
|---|---|---|---|---|---|
| The old network | 0.95 | 4 of 8 | 0.59 | 0.74 | 1 of 32 |
| Round 1 | 0.97 | 6 of 8 | 0.59 | 0.68 | 1 of 32 |
| Round 2 | 0.88 | 4 of 8 | 0.66 | 0.65 | 1 of 32 |

On the building levels from the screen: 2-1 0.77 (round 1: 0.76), 3-1 0.51
(0.56), 5-1 0.86 (0.86), where 4 of 8 whole plays now finish (2 of 8).

What it says: learning in the widened worlds raised the score on levels
nobody looked at, from the screen, for the first time (41% of tries at an
obstacle failing, now 34%; a working agent about 2%), and lowered it on
1-1 (3% failing, now 12%). The score with exact positions has not risen
with it and is now no better than from the screen. Three trainings have
given 4, 6 and 4 whole plays of 1-1 out of 8: a retraining does not yet
pass 1-1 reliably.

**Round 3** (`outcome_20261112n`, 2026-11-12): 1.38 million more choices
in the widened worlds, round 2's network playing; trained on rounds 1 to 3.
In Block SMB no better than round 2 (165 of 200 level plays, 1,990 of
2,000 scenes; round 2: 170 and 1,993), in the real game the best so far:

| Scored on the real game | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Tries at an obstacle failing, held-out levels, from the screen | 41% | 34% | 29% |
| The same with exact positions | 32% | 35% | 23% |
| Whole held-out levels finished from the screen | 1 of 32 | 1 of 32 | 1 of 32 |
| 1-1 whole plays finished, from the screen / exact positions | 6 / 0 of 8 | 4 / 4 of 8 | 6 / 8 of 8 |
| 4-1 whole plays finished with exact positions | 1 of 8 | 0 of 8 | 6 of 8 |

**From nothing, in one run** (`outcome_scratch_20261112`, 2026-11-12):
`scripts/learn_in_block_smb.sh` with the larger network below, three rounds
of sampling, training and the exam in today's Block SMB (Hammer Bros among
the pieces), nothing carried over from earlier networks; the choices
without the care variants (the baseline the care run is compared with).
About 7.7 hours. In Block SMB: 159 of 200 level plays finished, 2,170 of
2,200 skill scenes passed, 174 of 200 Hammer Bros scenes (round 2: 148).
On the real game, against round 3 (built up over three runs):

| Scored on the real game | Round 3 | From nothing |
|---|---|---|
| Tries at an obstacle failing, held-out levels, from the screen | 29% | 36% |
| The same with exact positions | 23% | 25% |
| Whole held-out levels finished from the screen | 1 of 32 | 2 of 32 |
| 1-1 whole plays finished, from the screen / exact positions | 6 / 8 of 8 | 4 / 8 of 8 |
| 4-1 whole plays finished with exact positions | 6 of 8 | 2 of 8 |

One run from nothing comes near three rounds built up, with exact
positions; from the screen it loses more (36% against 29%), and it passes
1-1 from the screen in half its plays. Not yet a system that passes 1-1
reliably.

**From nothing with the care variants** (`outcome_care_20261112`,
2026-11-13): the same run with each choice in its three variants (bold,
usual, careful: the controller's berth around enemies, how long a landing
must stay clear, how soon a coming enemy ends a run), the outcome network
picking among them. In Block SMB: 152 of 200 level plays finished (round
2 had 162; the last round's network is not always the best), 2,152 of
2,200 skill scenes, 175 of 200 Hammer Bros scenes. On the real game:

| Scored on the real game | From nothing | With the care variants |
|---|---|---|
| Tries at an obstacle failing, held-out levels, from the screen | 36% | 38% |
| The same with exact positions | 25% | 26% |
| Whole held-out levels finished from the screen | 2 of 32 | 1 of 32 |
| 1-1 whole plays finished, from the screen / exact positions | 4 / 8 of 8 | 7 / 8 of 8 |
| 4-1 whole plays finished with exact positions | 2 of 8 | 0 of 8 |

Obstacle by obstacle with exact positions it does better on 1-1, 2-1, 3-1
and 6-1 and worse on 4-1, 5-1 and 8-1. Taken together the care variants
change nothing measurable yet: the difference between the two runs is
within what one training to the next gives. The three sets are still
written by hand; learning the settings themselves is the next step for
the controller.

**From nothing in the widened Block SMB** (`outcome_widened_20261113`,
2026-11-14): the same command, care variants included, after Block SMB
gained everything the levels not scored on hold except water (red Koopas,
Lakitu, flying Paratroopas, frenzies, lifts of every kind, springboards,
fire bars, lava, Bowser with his flames and hammers, blocks invisible until
hit). About 18.7 hours: the widened levels are longer, so round 1's
sampling alone took 5.7 hours (9.1 million choices tried). Examined on the
same 100 random levels and 4,200 skill scenes, none trained on:

| Round | Speed runs finished | Points runs finished | Skill scenes passed | Hammer Bros scenes |
|---|---|---|---|---|
| 1 | 60 of 100 | 54 of 100 | 4,076 of 4,200 | 166 of 200 |
| 2 | 66 of 100 | 67 of 100 | 4,092 of 4,200 | 166 of 200 |
| 3 | 66 of 100 | 68 of 100 | 4,106 of 4,200 | 171 of 200 |

The hand-written chooser finishes 7 of 30 speed runs on such levels. The
scenes still failed most are Hammer Bros (171 of 200), two obstacles
together (186), ledges (187), looping lifts (187) and bridges (192); almost
every level not finished ends in a death. Scored on the real game
(score only), against the care run:

| Scored on the real game | With the care variants | Widened Block SMB |
|---|---|---|
| Tries at an obstacle failing, held-out levels, from the screen | 38% | 46% |
| The same with exact positions | 26% | 25% |
| Whole plays finished with exact positions, held-out levels | 2 of 32 | 15 of 32 |
| Whole plays finished with exact positions, all eight levels | 11 of 64 | 33 of 64 |
| Whole plays finished from the screen, all eight levels | 9 of 64 | 5 of 64 |
| 1-1 whole plays finished, from the screen / exact positions | 7 / 8 of 8 | 5 / 6 of 8 |

With exact positions the agent now finishes whole levels it never
finished before: 4-1 and 6-1 in 7 of 8 plays, 5-1 in 5, 2-1 in 4, 3-1
in 3 (8-1 in none). Choosing and controlling learned in the widened
Block SMB carry over to the real game's levels far better. From the
screen it does worse than before (46% of tries failing against 38%):
what the vision network reports is not what the network learned from,
and that gap is now the larger loss. By the rule, that is seeing's
problem, worked on with seeing's own data.

**A larger network learns more of the same data.** Trained on rounds 1 and
2's outcomes, a network twice as wide (192 numbers a token), one layer
deeper (4) and trained twice as long (40,000 steps) against round 2's
(96, 3, 20,000), both examined in today's Block SMB (Hammer Bros among the
random levels' pieces, met by neither in training):

| | Random levels | Skill scenes | Hammer Bros scenes |
|---|---|---|---|
| Round 2's size | 140 of 200 | 2,115 of 2,200 | 125 of 200 |
| The larger network | 162 of 200 | 2,138 of 2,200 | 149 of 200 |

The from-nothing run (`scripts/learn_in_block_smb.sh`) is made with the
larger network.

**What still fails in Block SMB** (round 2's 30 failed level plays of
200, each played again in Block SMB, 2026-11-12):

| What happened | Plays |
|---|---|
| Trapped: the choice before, rated safe, left Mario where every choice was rated likely to kill (Goombas coming down a staircase onto him, enemies on both sides); the least bad, running back, killed him | 14 |
| A pass or a landing rated under 3% likely to kill ended in a pit | 8 |
| Waiting or landing by a plant | 5 |
| Out of time | 2 |

The outcome network already has the answer for a trap: a choice after
which no choice gets Mario on safely is "stuck", and the chooser avoids
it. On these fresh levels it did not see it. Every group is the network's
prediction wrong on a world it had not met, which more data and a larger
network address, not a change by hand.

**Tried and not kept: the controller's enemy rules made to match Block SMB.**
Measured in Block SMB alone, the rules the controller plans with put a
falling Goomba within 4 pixels of where Block SMB put it 16 frames later
only 39% of the time (a walker already in the air was kept at its speed,
without gravity or landing) and a hopping Paratroopa 86% (it hopped
before it had landed, and rose through brick rows). Corrected, 100% and
99%. Block SMB play did not gain (round 2's network: 166 of 200 level
plays, 170 before; the hand-written chooser 81, 83 before), so the
correction is not kept. Seen on the way, measured in the game's memory on
the building levels: the game's hopping Paratroopa hops as Block SMB's
does (about 44 pixels up every 56 frames; Block SMB's 44 every 54), and in
the game's state an enemy often hides the ground under it (a fifth of the
still Goombas had no solid under them), which Block SMB's state never
does.

**One command** learns the deciding network from nothing in Block SMB,
round after round (`scripts/learn_in_block_smb.sh NAME`): sample, train,
take the exam, and let the new network's play visit the next round's
situations. Seeing is trained apart, on real frames. A full run from
nothing was made on 2026-11-12 (above: "From nothing, in one run"). A sampled play is now given up after 900 frames
without progress (`framework/sampling.py`): in the widened worlds the
hand-written chooser, whose play the first round samples, stalls in a
third of the levels, and a stalled play took over four minutes to sample.

Scored on the real game (nothing learned there), obstacles passed and whole
levels finished:

| | 1-1, from the screen | 1-1, whole level from the screen | Held-out levels, from the screen | Held-out, exact positions |
|---|---|---|---|---|
| The old network | 0.95 | 4 of 8 plays | 0.59 | 0.74 |
| Round 1 | 0.97 | 6 of 8 plays | 0.59 | 0.68 |

## Every kind of thing the game has (2026-11-13)

Block SMB had been measured in four levels. To find what else the game
holds, `scripts/dev/game_catalogue.py` flies Mario through every level not
scored on (27 of 32: 1-1, 4-1, 6-1, 7-1 and 8-1 are not read) and reads
the game's memory as he goes. He gets to a level by writing its numbers
into memory and letting the timer run out, is held near the top of the
screen, made invincible and pushed through walls. Every frame it records
which kind of thing is in each of the game's enemy slots (what the level
lists place and what the game makes as it goes: Cheep Cheeps, a Lakitu's
Spinies, frenzies), the level's blocks and its area type. The three
castles whose corridors loop (4-4, 7-4, 8-4) are not flown to their ends.
`scripts/dev/measure_enemy.py` then reads how one kind moves: Mario is
held still or at a set speed, unhurtable, or set down to ride a lift, and
the thing's place, speed and box are read every frame.
`scripts/dev/level_shapes.py` measures the levels' shapes from the block
maps.

The game has 34 kinds of things in those levels; Block SMB had 6. Added,
each measured in a level not scored on:

| Kind | Measured in | What Block SMB now does |
|---|---|---|
| Buzzy Beetle | 4-2, 5-2, 6-2 | Walks at half a pixel a frame and leaves a shell, as a Koopa: to an agent without fireballs it is one |
| Red Koopa | 1-3, 3-3 | A Koopa turned back where the floor under its middle would end; red Koopas in enemy files and on brick rows and ledges. A new kind for the planner (a pacer) |
| Lakitu and Spinies | 8-2 | Flies 40 from the top at a base speed less a quarter of his distance from Mario (base 20, 47 or 63 by how Mario scrolls the screen), turns back 60 past him, throws an egg every 128 frames while there is room, leaves at the end of his stretch; an egg rises at 3.06, falls under 0.125 and hatches into a Spiny walking at Mario, which cannot be stomped. A new kind for the planner (an egg) |
| Flying Paratroopas | 1-3 (red), 7-3 (green) | The red one swings 104 down and back every 400 frames, the green one 95 across every 320, bobbing 8 (sines, 1 to 3 pixels off the game's); stomped, a walking Koopa of its colour |
| Bullet Bill frenzy | 5-3 | A Bill from the right every 240 frames at three heights in turn |
| Leaping Cheep Cheeps | 2-3 | From below near Mario, up at 4.97 under 0.052, across at one of four speeds; over some bridges. A new kind for the planner (a leaper) |
| Lifts | 1-3, 3-3 (Mario riding) | 48 wide; across (53 pixels, 240 frames), up and down (137, 340), falling while stood on (2.25 a frame); they carry Mario both ways |
| Springboards | 2-1 (Mario set down on it, and walked into it) | On a half block that stops a walking Mario (one solid with it in Block SMB), its top 20 over the block. Standing on it presses him down 20 and lets him up over 19 frames, then throws him up at 7 pixels a frame, or at 12 if the jump button is held on the 16th to 18th of those frames (the game takes no other press there); gravity in the throw is 40/256. The plain throw is within a pixel of the game's all the way up; the strong one goes 457 up, as the game's. A piece: one at the floor's end before a wall 10 tiles tall (2-1) or a pit (3-1, 5-2, 8-2). The planner throws Mario over the wall from it (standing still to the throw, then steering), and the simulator lands him where it planned |
| Fire bars | 1-4, 5-4 (the bar's turn from memory, its fireballs as drawn) | Six fireballs (twelve on a long bar) 8 apart out from the middle of a block, turning a 32-step circle once in 205 frames (5-4's fast one in 146: the game's turns, 40/256 and 56/256 of a step a frame, read from its program), the fireballs at the whole step reached (within a pixel of where the game draws them); they hurt, cannot be stomped, and shells pass them. A piece: one to three bars on blocks at the heights of the game's 47 (in the floor, on it, or 2, 3, 4, 6 or 8 tiles over it), a quarter turning clockwise, one in fifty fast (the game's one of 46). A new kind for the planner (a turner: it goes round its hub at its turn, which the state gives with it). The hand-written chooser passes 58 of 80 fire bar scenes |
| Lava fireballs | 2-4 | Jumps out of its pit from under the screen at 5.95 to 6.35 pixels a frame (peaking 70 to 92 from the top: the game's two measured leaps peaked at 73 and 90), under 28/256, falling at most 3.25, and jumps again 21 times 6 to 15 frames later; the game's 10 by 6 box; it hurts and cannot be stomped. A piece: one to three lava pits 1 to 3 tiles wide (the castles'), a fireball in each; one under a fifth of the bridges. A new kind for the planner (a fountain). The hand-written chooser passes 74 of 80 lava scenes |
| Bowser and his flames | 1-4, 6-4 (his place, his flames', the lift over him), and his routine in the game's program | He paces about where he starts at a quarter of a pixel a frame (two at first and while following), turning back 17, 33, 49 or 65 either way (drawn each time he passes his start); he jumps 17, 33, 49 or 65 frames after landing, 2 a frame up under 15/256, 37 pixels high and 70 frames in the air (takeoff to takeoff 86, 102, 118 or 134 frames, the game's); 223 frames after he comes on screen his mouth opens for 32 frames (he stands still) and as it shuts he breathes a flame, then again after 191 or 64 frames in the game's order (16 fewer, and faster flames, in the hard castles of worlds 5 to 8); once Mario is behind him he turns, follows at half a pixel a frame and stops 89 right of his start, neither jumping nor breathing. His two halves are one box here, 32 by 27; he cannot be stomped. A flame flies left at 1.25 (1.375) and a pixel a frame up or down until level with 112, 128 or 144 from the top of a castle (Block SMB: 160, 176, 192), its box the game's 4 by 4. Free flames come from the right before he is on screen (36 to 42 tiles before his bridge, every 223 or 96 frames, level at once) and stop when he comes. A piece: the castles' bridge, 13 tiles level with the floor over lava, Bowser 7 tiles in, a lift 32 wide swinging across 4 tiles over it (the game's, 53 pixels every 240 frames, in all five castles read), a lava fireball under it two times in five, and the axe's step after it. Two new kinds for the planner: a jumper (walking; in the air, falling to a top: when he will jump is not known) and a flame (to its level, which the state gives with it). Every Bowser scene checked can be passed; the hand-written chooser passes 56 of 80 (Bowser coming down on Mario as he runs under is most of the rest). Not here: the axe |
| Bowser's hammers | 6-4 (the game's nine loose-item places read every frame) and his routine in the game's program | In worlds 6 to 8, while he is in the air, once in 4 frames he tries to throw: one of nine places is drawn (two of them half as often as the others), and if no hammer of his is in it and its place is on screen, a hammer appears 2 right of his place and 10 up. It is held there 15 frames, moving with him, then thrown the way he faces, 1 pixel a frame sideways and 2 up, falling as a Hammer Bro's does. Its hurt box is the game's for a hammer, 8 by 8 from its place. In 6-4 he threw 6 to 9 a jump (Mario was mostly behind him, so he jumped less often); the same draw with as many jumps gives 7.5, and in front of Mario about 6. The castle a Bowser piece stands for is now one of the game's eight, each as often: from world 5 the hard castles' flames, from world 6 hammers, in worlds 6 and 7 no flames of his own. Every hammer castle checked can be passed; the hand-written chooser passes 17 of 30 (31 of 50 castles without hammers) |
| Looping lifts | 1-2 and 2-4 (each lift's place every frame) | Lifts going up or down 15/16 of a pixel a frame without end (still one frame in sixteen), coming round from the other end of the game's 256 rows every 273 frames; they carry Mario, but not round. The large ones are 48 wide (1-2, 4-2), the castles' short ones 24 (2-4, 5-4): the game's boxes. A piece: a bottomless pit 6 or 7 tiles wide with a column of one or two lifts (96 to 128 pixels apart) all going up or all down, 12 to 28 pixels in from its near edge; or, a third of the time, a castle's 8-tile pit with a short lift going up and one going down. Every scene checked can be passed; the hand-written chooser passes 28 of 40 |
| Balance lifts | 3-3 (Mario riding one), their routine in the game's program, and the nine pairs of 3-3, 4-3 and 6-3 | Two lifts on one rope: the one Mario stands on sinks and the other rises as much, 5/256 of a pixel a frame faster each frame to at most 3 (the game's: 82 pixels in the first 91 frames); left alone they slow by as much to a stop. A lift that rises to 45 from the screen's top stops there, unless Mario is on the other: then the rope breaks and both fall, an eighth of a pixel a frame faster each frame to 3 (92 frames after Mario stepped on here, about 91 in the game). A piece: a bottomless pit with the higher lift (its top 78 or 94 from the screen's top) and the lower one (126 or 142) 48 to 128 to its right; Mario comes to the higher lift as in the game, from about its height: a ledge 48 or 64 below it, 16 to 48 before it (with a way up when it is taller than a jump). Every scene checked can be passed; the hand-written chooser passes 39 of 40. The game's 1000 points for breaking the rope are not counted |
| Blocks invisible until hit | 2-1, 3-1, 4-2, 5-1, 5-2, 6-2 and 1-4's last room (the block maps), and the game's program | Until Mario's head hits one from below it is not seen and nothing else meets it: he falls and walks through it, enemies and mushrooms too (the game's code leaves them out of every other test). Hit, it shows as a used block, solid all round, and gives its coin or lets out a 1-up (worth nothing here: Block SMB has one life). A piece, each way as often as the game has it: one alone 4 tiles up (a 1-up one time in five), a 1-up 7 tiles up over a brick or a hidden coin, four side by side 4 to 6 up (4-2), or 1-4's six in a zigzag. The state does not show it until it is hit, as vision cannot. Every scene checked can be passed; the hand-written chooser passes 40 of 40 |

With the castles and the lifts, a random level is much harder than it was:
the hand-written chooser finishes 7 of 30 as speed runs (seeds 0 to 29).
The search that tells whether a world can be passed counts a lift as part
of a situation only within 128 pixels of Mario: a lift going round without
end would otherwise make every later situation new, and long levels ran
out of tries.

The levels' shapes, from the block maps:

| In the game | Block SMB before | Now |
|---|---|---|
| Sky levels (1-3, 3-3, 4-3, 5-3, 6-3): stretches of 24 to 51 tiles with no floor, crossed on 16 to 20 ledges each, 1 to 12 tiles wide, 1 to 10 up, 0 to 8 apart | None | A piece of 3 to 8 ledges over a stretch with no floor, of the game's widths, heights and gaps, each within a jump of the one before; red Koopas on some, red Paratroopas and lifts in some gaps |
| Pits 1 tile wide (25, 14 of them in 8-2) | 2 to 4 | 1 to 4 |
| Brick rows 3 tiles up (36) | 4 or 5 | 3 to 5 |
| Bridges over pits of 8 to 15 (2-3, 7-3) | to 8 | to 15 |

The planner now takes each solid's box frame by frame: a lift moves at
its speed and carries Mario standing on it; still solids plan exactly as
before. From a springboard it plays the squash and the throw (looking 160
frames ahead, not 96: a throw comes down to the floor's height in about
120). A jump none of its plans meets is tried once more pressed toward
the goal for a while and then released (dropping from the top of 2-1's
wall with speed, every jump pressed on overshot the floor in sight). Every
new skill scene checked can be passed (the passability search counts
where the lifts are, and a springboard's point of its squash, as part of a
situation). The hand-written chooser, never trained on them, passes in 80
plays of each kind (40 scenes, both ways of playing): 62 Lakitu scenes,
44 ledge scenes, 78 springboard scenes; the released jumps raised the
bridges from 52 to 67, and the scenes both Block SMBs have are otherwise
the same as before.

Still missing: in the castles, the game's own test of a fire bar's touch (Block SMB
takes the fireballs' drawn 8 by 8); water levels (swimming, Bloopers,
swimming Cheep Cheeps). In the real game, the
state from memory and from vision show lifts without their speed, and
show no springboard, no fire bar going round, no lava fireball and no
Bowser. None of the networks has learned from the widened Block SMB yet:
that is the next run from nothing.

## The measure

- **Three sets of levels.** *Tuned*: 1-1 and 5-1. *Development*: 2-1 and
  3-1, where single failures may be looked at to understand a kind of
  failure. *Held out*: 4-1, 6-1, 7-1 and 8-1, where only totals and counts
  by cause are read, never a single failure, and for which nothing is
  written. A fix that only helps the levels it was found on shows as a gap
  between the last two sets.
- **Obstacle benches** (`framework/bench.py`): each level's obstacles with
  a saved state shortly before each
  (`python -m retroagi.domains.smb.nes.obstacles --level Level2-1`). A
  bench covers the part of a level that a random player, set back after
  each death, reached while mapping it: all of 3-1, 4-1, 6-1 and 7-1, 2-1
  to x 2077 and 8-1 to x 3806.
- **Tries that differ.** Play is deterministic: the four tries of an
  obstacle used to be the same play four times. Each further try now lets
  the world run 6 frames longer before the agent acts
  (`agent.START_WAITS`), so the enemies are elsewhere in their walks.
  Obstacles that share a saved state are scored in one play, and results
  are also given by distinct start state (in brackets below): obstacles
  sharing a start are not independent. An obstacle not passed within 900
  frames has stalled (from the second round on, 900 frames after the
  obstacle before it in the play was passed).
- **Whole levels** (`framework/play.py --runs 4`): from the level's start,
  in both ways to play. One death anywhere ends a play, so this is far
  harder than the bench.
- **Three agents**: the outcome network's chooser with the state from game
  memory (perfect perception: what the controller and chooser are worth),
  the hand-written chooser from game memory (what the network adds), and
  the network's chooser from vision alone (the agent proper).

`scripts/dev/generalization_table.py FOLDER` makes the tables below from a
folder of results; `scripts/dev/bench_table.py` gives one result with an
interval.

## First contact, 2026-11-11

Network `outcome_20261109d`, the hand-written dynamics rules. Share of
obstacles passed (and of the plays from distinct starts); whole levels as
plays finished of 8 and the middle play's furthest point.

| Level | memory, network | memory, scripted | vision, network | whole level, memory | whole level, vision |
|---|---|---|---|---|---|
| 1-1 (tuned) | 0.98 (0.99) | 0.98 (0.97) | 0.95 (0.96) | 8/8, x 3161 | 4/8, x 3161 |
| 5-1 (tuned) | 0.94 (0.93) | 0.70 (0.72) | 0.74 (0.80) | 0/8, x 1816 | 2/8, x 1840 |
| 2-1 | 0.52 (0.61) | 0.60 (0.84) | 0.43 (0.57) | 0/8, x 345 | 0/8, x 466 |
| 3-1 | 0.70 (0.77) | 0.45 (0.54) | 0.39 (0.47) | 0/8, x 1800 | 0/8, x 371 |
| 4-1 | 0.69 (0.60) | 0.85 (0.80) | 0.48 (0.80) | 4/8, x 3593 | 0/8, x 1830 |
| 6-1 | 0.53 (0.72) | 0.19 (0.44) | 0.34 (0.42) | 0/8, x 1378 | 0/8, x 506 |
| 7-1 | 0.69 (0.65) | 0.45 (0.53) | 0.42 (0.53) | 0/8, x 637 | 0/8, x 998 |
| 8-1 | 0.68 (0.80) | 0.35 (0.51) | 0.75 (0.78) | 0/8, x 1217 | 0/8, x 1732 |
| **tuned, all obstacles** | **0.96** | **0.82** | **0.83** | | |
| **untouched, all obstacles** | **0.65** | **0.47** | **0.49** | | |

What it says:

- **The agent is tuned to its two levels.** With perfect perception it
  passes 96% of the obstacles it was built on and 65% of those it was
  not; from vision, 83% and 49%.
- **Almost every failure is a death, not a stall**, and perception is not
  the main cause: two thirds of the gap is there with the state read from
  game memory.
- **The earlier numbers flattered it.** With tries that differ, 5-1 from
  vision is 0.74, not the 0.87 measured when all four tries were the same
  play. From its start, 5-1 is finished in 2 of 16 plays; only 1-1 is
  finished reliably (and from vision only in a speed run).
- **The outcome network helps where the hand-written chooser was not
  tuned** (0.65 against 0.47), though not on every level.

### What kills it

`scripts/dev/bench_deaths.py` replays the bench and reads the game's own
account of each death. With game memory and the network's chooser, on the
six untouched levels: 114 deaths in 496 plays.

| What Mario met | Deaths | Where |
|---|---|---|
| Piranha Plant | 34 | 2-1, 3-1, 4-1, 7-1, 8-1 |
| Spiny (thrown by Lakitu) | 19 | 4-1, 6-1 |
| Green Koopa | 16 | 2-1, 3-1, 7-1 |
| Goomba | 14 | 2-1, 3-1, 8-1 |
| A fall | 11 | 3-1, 8-1 |
| Buzzy Beetle | 10 | 7-1 |
| Hopping Paratroopa | 5 | 3-1, 7-1 |
| Bullet Bill | 3 | 7-1 |
| Something in no enemy slot (a hammer) | 2 | 3-1, 7-1 |

On the development levels, where single deaths may be read
(`scripts/dev/trace_obstacle.py`):

- **A plant the agent could not see.** In 2-1 the agent stood by a pipe
  whose plant was down inside it, jumped onto the pipe and met the plant
  coming up. A plant in its pipe is in no state the controller is given,
  and nothing remembers that one went down there a moment ago.
- **A Goomba walking down a staircase** (2-1's first steps, every try): it
  dropped from step to step into Mario's jump. The rules had enemies
  falling three times faster than the game's do.
- **A Koopa falling from above** onto where Mario had just landed (3-1):
  every choice was infeasible, the chooser tried one a frame for 17 frames
  while Mario slid on, and turning back came too late.

## How well the controller's dynamics model predicts

A controller is as good as its model of how the other things move.
`python -m retroagi.domains.smb.nes.dynamics_check --bench DIR` scores a
model apart from the agent's play: at every frame of recorded play it
predicts each enemy's box 8, 16, 32 and 48 frames ahead from what the
controller was given then, and compares with where the game had put that
enemy. Below, the share of predictions within 4 pixels of the truth.

The hand-written rules (`planner.RULES`), 16 frames ahead: **0.91 on the
two levels they were written on, 0.68 on the four held-out ones.** Where
they have no rule for a kind (a Spiny 0.34, a Buzzy Beetle 0.48, Lakitu
0.51) or a rough one (a hopping Paratroopa 0.54), they are wrong half the
time. And one rule was simply wrong: a Goomba falling off a ledge gains
0.15 to 0.2 pixels a frame each frame up to about 3.2, not the 0.5 up to
4.5 written in the rules and in the simulator the outcome network learns
in.

## Step: a dynamics model identified from what is seen

`framework/observed_dynamics.py` (`--use dynamics=observed`) is told
nothing of what any thing is. It fits each thing's motion to its own track
(still, steady, or speeding up downward), reads from the solids whether it
rests on a top, is inside a solid or is in the air, and remembers by the
type label the state source gives what things of that type have been seen
to do: how hard they fall and how fast at most, how fast they leave the
ground when they bounce, how far below their box their feet are, how far
out of a solid they come and at what pace, whether they pace to and fro.
Its memory starts empty at each play.

It was developed on 1-1, 5-1, 2-1 and 3-1 only. Share of predictions within
4 pixels, at 8 / 16 / 32 / 48 frames ahead, a new model each play:

| Kind (predictions) | rules | observed |
|---|---|---|
| **Development levels, all (31,731)** | 0.94 / 0.87 / 0.83 / 0.79 | 0.93 / **0.90** / 0.85 / 0.81 |
| **Held-out levels, all (28,600)** | 0.81 / 0.68 / 0.57 / 0.51 | 0.86 / **0.74** / 0.62 / 0.56 |
| Held out: hopping Paratroopa (2,874) | 0.87 / 0.54 / 0.40 / 0.42 | 0.87 / **0.80** / 0.69 / 0.66 |
| Held out: Spiny (5,087), never met in development | 0.43 / 0.34 / 0.23 / 0.17 | 0.67 / **0.51** / 0.31 / 0.24 |
| Held out: Buzzy Beetle (898), never met in development | 0.64 / 0.48 / 0.31 / 0.32 | 0.70 / **0.71** / 0.65 / 0.58 |
| Held out: Goomba (3,784) | 0.97 / 0.95 / 0.91 / 0.86 | 0.98 / 0.94 / 0.91 / 0.86 |
| Held out: green Koopa (3,498) | 0.97 / 0.94 / 0.91 / 0.86 | 0.97 / 0.95 / 0.93 / 0.89 |
| Held out: Bullet Bill (4,263) | 0.95 / 0.95 / 0.94 / 0.94 | 0.96 / 0.95 / 0.95 / 0.95 |
| Held out: Piranha Plant (1,950) | 1.00 / 0.88 / 0.79 / 0.74 | 0.94 / 0.86 / 0.79 / 0.74 |
| Held out: Hammer Bro (913) | 0.85 / 0.67 / 0.39 / 0.16 | 0.88 / 0.67 / 0.37 / 0.15 |
| Held out: Lakitu (5,333) | 0.74 / 0.51 / 0.27 / 0.19 | 0.77 / 0.47 / 0.25 / 0.19 |

It predicts better than the rules on levels neither was written on, most
where the rules had none, and no worse than them where they were tuned. It
learned the Goomba's true fall and the Paratroopa's hop from watching one.
What it cannot predict is what nothing seen so far predicts: Lakitu and
the Hammer Bro move by what Mario does, and a plant's stay at the top of
its pipe has a length the model has not been given a way to learn.

### Playing with it

The same benches and whole-level plays as at first contact, the observed
model in the controller's place of the rules (the outcome network is the
same, though its outcomes were sampled with the rules). Share of obstacles
passed (and of the plays from distinct starts):

| Level | memory, network | vision, network | whole level, memory | whole level, vision |
|---|---|---|---|---|
| 1-1 (tuned) | 1.00 (1.00) | 0.98 (0.98) | 8/8, x 3161 | 7/8, x 3161 |
| 5-1 (tuned) | 0.94 (0.93) | 0.86 (0.82) | 0/8, x 1818 | 1/8, x 1904 |
| 2-1 | 0.51 (0.66) | 0.57 (0.73) | 0/8, x 337 | 0/8, x 1730 |
| 3-1 | 0.70 (0.79) | 0.54 (0.61) | 0/8, x 2429 | 0/8, x 1474 |
| 4-1 | 0.73 (0.60) | 0.45 (0.75) | 4/8, x 3593 | 0/8, x 1836 |
| 6-1 | 0.53 (0.70) | 0.44 (0.44) | 4/8, x 2969 | 0/8, x 1081 |
| 7-1 | 0.74 (0.74) | 0.39 (0.60) | 0/8, x 645 | 0/8, x 985 |
| 8-1 | 0.69 (0.78) | 0.81 (0.84) | 0/8, x 2516 | 0/8, x 1914 |
| **tuned, all obstacles** | **0.96** | **0.91** | | |
| **untouched, all obstacles** | **0.66** | **0.55** | | |

Against the rules, by set of levels (obstacles passed; by distinct start
with its 90% interval):

| State | Levels | rules | observed |
|---|---|---|---|
| Game memory | tuned | 0.96 (0.96, 0.94-0.99) | 0.96 (0.97, 0.94-0.99) |
| Game memory | development | 0.63 (0.71, 0.56-0.85) | 0.63 (0.74, 0.60-0.88) |
| Game memory | held out | 0.65 (0.73, 0.63-0.83) | 0.68 (0.73, 0.64-0.82) |
| Vision | tuned | 0.83 (0.89, 0.81-0.95) | **0.91** (0.91, 0.84-0.97) |
| Vision | development | 0.41 (0.51, 0.36-0.65) | **0.55** (0.65, 0.52-0.77) |
| Vision | held out | 0.53 (0.66, 0.56-0.75) | 0.55 (0.70, 0.61-0.78) |

- **From vision the agent plays better with it**: 8 points on the tuned
  levels and 14 on the development ones. Fitting a thing's motion to its
  whole track serves noisy boxes better than a rule picked by vision's
  guess of the thing's kind. On the held-out levels the gain is 2 points,
  inside the interval: not shown.
- **From game memory nothing changes** (114 deaths at first contact, 109
  with it): the better predictions are of things that were not what was
  killing the agent. Some obstacles are won (2-1's staircase Goomba: 0 of
  8 tries to 4) and others lost.
- **Whole levels**: 24 of 128 plays finished against 18 (6-1 is finished
  in 4 of 8 plays from game memory, where none was), and the middle play
  goes further on most levels.

(That was so when this was measured; the second round below gave the
simulator tracks and made this model the default.)

## Second round, 2026-11-11: following the deaths

Each step below was measured on its own, with the state from game memory
(the benches take two minutes that way) and the same network; the table
after them has the whole of it from vision too.

**The bench's frame limit counts again from each obstacle passed.** A play
that covers a dozen obstacles from one saved state had 900 frames for all
of them, so a patient wait at one pipe "stalled" every obstacle after it.
With the limit counted from the last obstacle passed, the first-contact
agent scores 0.96 on the tuned levels and 0.66 on the untouched ones (0.65
before), with 118 deaths in 496 plays there. The steps are measured against
that.

| Step (state from game memory) | Tuned | Untouched | Deaths in 496 plays on the untouched levels |
|---|---|---|---|
| The first-contact agent | 0.96 | 0.66 | 118 |
| The dynamics model fitted to what is seen | 0.97 | 0.68 | 110 |
| A refused choice answered in the same frame | 0.97 | 0.72 | 77 |
| A plant shown when its head shows, as vision sees it | 0.97 | **0.77** | **70** |
| (remembering what went out of sight: not kept) | 0.97 | 0.69 | 68 |
| The hand-written rules with the same fixes, for comparison | 0.94 | 0.73 | 85 |

- **A refused choice is answered in the same frame.** The chooser offered
  one choice a frame, and while the controller refused them the agent went
  on as it was: Mario slid into a pit of 5-1 past seven refused landings.
  The agent now asks for the next choice at once, up to 8 a frame
  (`agent.TRIES`). A third of the deaths on the untouched levels went with
  it.
- **Perfect perception was blinder than vision about plants.** The
  game-memory state source showed a piranha plant only once the box the
  game collides with (14 pixels below the plant's head) had cleared the
  pipe: 2 frames before it reached a Mario landing there. Vision sees the
  head 28 frames sooner, and the simulator shows it then too. Shown when
  its head shows, a plant coming up is seen in time to steer the jump
  away: plant deaths fell from 26 to 9. Most of what looked like a need
  to remember hidden plants was this.
- **Remembering what went out of sight was tried and not kept.** The model
  kept each thing last seen going into a solid, learned from the first one
  seen to return how long its type stays away, and gave the planner its
  return as a thing to keep clear of. It did what it was built to (a plant
  is away 120 frames, and the model found that), but the agent then stood
  beside the pipe waiting for a plant that, in this game, stays down as
  long as Mario stands there: 10% of its tries stalled, and no fewer died.
  Dropping the expectation after a long wait only moved the deaths (the
  plant comes up the moment Mario steps back for a run-up). To use such a
  memory the model must also learn what keeps a thing away. The experiment
  is kept as a patch outside the tree, not in the code.
- **The simulator gives tracks, and falls as the game does.** Each enemy's
  and mushroom's places while in sight are kept in the simulator's own
  state (so they are saved and put back with it), and outcome sampling
  plays each candidate with a controller that knows what the playing
  agent's model has learned. Under the game's rules the simulator's
  walkers and mushrooms now fall off a ledge as the game's do (0.2 pixels a
  frame gained each frame up to 3.4, fitted to Goombas and Koopas falling
  in the game: 1.6 pixels off on average, where the 0.5 up to 4.5 written
  first was 11 off). On 30 fresh random levels the hand-written chooser
  finishes 47 of 60 plays with the fitted model and 42 with the rules; the
  network's chooser 53 and 52.
- **The fitted model is the default** (`--use dynamics=rules` for the
  rules). The rules were corrected on the way (the fall, and the pipe of a
  plant whose box is still inside it), which is most of why they are now
  closer to it than at first contact.

### Where it stands

Network `outcome_20261109d` (its outcomes were sampled with the rules and
one choice a frame: a network sampled with the present agent is being
trained). Share of obstacles passed (and of the plays from distinct starts,
with its 90% interval):

| State | Levels | First contact | The rules, now | The default, now |
|---|---|---|---|---|
| Game memory | tuned | 0.96 (0.97, 0.94-0.99) | 0.94 (0.95, 0.91-0.98) | 0.97 (0.97, 0.94-0.99) |
| Game memory | development | 0.64 (0.71, 0.56-0.85) | 0.72 (0.71, 0.57-0.85) | **0.78** (0.83, 0.71-0.93) |
| Game memory | held out | 0.67 (0.75, 0.66-0.84) | 0.74 (0.79, 0.71-0.87) | **0.76** (0.80, 0.73-0.88) |
| Vision | tuned | 0.83 | 0.87 (0.92, 0.85-0.97) | 0.85 (0.89, 0.82-0.94) |
| Vision | development | 0.41 | 0.56 (0.64, 0.48-0.77) | **0.58** (0.69, 0.57-0.81) |
| Vision | held out | 0.53 | 0.57 (0.71, 0.61-0.80) | **0.59** (0.72, 0.63-0.80) |

(First contact from vision was measured under the old frame limit.)

| Level | memory | vision | whole level, memory | whole level, vision |
|---|---|---|---|---|
| 1-1 (tuned) | 1.00 (1.00) | 0.95 (0.95) | 8/8, x 3161 | 8/8, x 3161 |
| 5-1 (tuned) | 0.96 (0.93) | 0.78 (0.82) | 3/8, x 1905 | 0/8, x 1906 |
| 2-1 | 0.88 (0.93) | 0.60 (0.79) | 4/8, x 3193 | 0/8, x 1731 |
| 3-1 | 0.71 (0.78) | 0.56 (0.64) | 0/8, x 1963 | 0/8, x 1471 |
| 4-1 | 0.86 (0.80) | 0.52 (0.78) | 2/8, x 2408 | 0/8, x 1911 |
| 6-1 | 0.54 (0.67) | 0.42 (0.48) | 2/8, x 2290 | 0/8, x 509 |
| 7-1 | 0.87 (0.86) | 0.55 (0.62) | 0/8, x 647 | 0/8, x 1365 |
| 8-1 | 0.75 (0.83) | 0.77 (0.84) | 0/8, x 2703 | 0/8, x 2491 |
| **tuned, all obstacles** | **0.97** | **0.85** | | |
| **untouched, all obstacles** | **0.77** | **0.58** | | |

- **With perfect perception the gap between tuned and untouched levels has
  gone from 0.96 against 0.66 to 0.97 against 0.77**, on the held-out
  levels as on the development ones, and the deaths there from 118 to 70.
  Whole levels finished: 27 of 128 plays (18 at first contact), 1-1 in all
  16, and 2-1, 4-1 and 6-1 for the first time (from game memory).
- **Perception is now the larger loss**: 0.77 with the state from game
  memory, 0.58 from vision, and from vision twice as many tries end in a
  death (38% against 18%). Nothing in this round was aimed at it.
- **From vision, the fitted model and the corrected rules are level**
  (0.58 and 0.57 on the untouched levels, the tuned levels within their
  intervals); with perfect perception the fitted model is ahead (0.77
  against 0.73, 70 deaths against 85).
- **What kills it now** (70 deaths on the untouched levels, game memory):
  Lakitu's Spinies 25 (all in 6-1 and 4-1), Goombas 10, piranha plants 9,
  Koopas 7, hopping Paratroopas 7.

How well each model predicts, re-measured with plants shown from their
heads (within 4 pixels at 8 / 16 / 32 / 48 frames ahead): on the tuned
levels the rules 0.95 / 0.90 / 0.85 / 0.81 and the fitted model 0.94 / 0.91
/ 0.86 / 0.81; on the held-out levels 0.83 / 0.69 / 0.56 / 0.51 and 0.87 /
**0.76** / 0.63 / 0.56 (hopping Paratroopas 0.53 and 0.80 at 16 frames,
Spinies 0.41 and 0.58, Buzzy Beetles 0.68 and 0.80, plants 0.80 and 0.88).

## What seeing costs, 2026-11-11

Vision was trained on frames of all eight levels, and it is about as
accurate on the untouched ones as on 1-1
(`python -m retroagi.domains.smb.nes.perception_check --bench DIR` lays its
state over the exact one on the same frames): Mario within 2 pixels at the
median and 5 at the 90th percentile, 85% to 99% of each kind of enemy
given, within 1 to 2 pixels (3 to 8 at the 90th percentile), the ground
agreed in 96% to 98% of 8-pixel columns around Mario. Small errors, yet
from the screen the agent fails 41% of its tries where with exact
positions it fails 24%.

`scripts/dev/perception_parts.py` plays the bench from the screen with some
parts of the state replaced by the exact ones:

| Exact in place of seen | Tuned | Untouched |
|---|---|---|
| Nothing (the agent proper) | 0.85 | 0.58 |
| Mario's own body and motion | 0.89 | 0.65 |
| The enemies and items | 0.89 | 0.67 |
| The ground, pipes and blocks | 0.80 | 0.55 |
| All three | 0.95 | 0.78 |

What vision loses is in Mario's own position and motion and in the
enemies, about equally, and not in the ground. (Exact ground under a
Mario placed a few pixels off is no better than seen ground.)

### What seeing cost the widened network, and the fall that never stopped (2026-11-15)

The network learned in the widened Block SMB (`outcome_widened_20261113`)
passed 0.74 of tries at obstacles on the six untouched levels with exact
positions and only 0.53 from the screen. The same bench played from the
screen with one part of the state exact at a time
(`scripts/dev/perception_parts.py`):

| Exact in place of seen | Untouched levels |
|---|---|
| Nothing (vision) | 0.53 |
| Where Mario's body is | 0.54 |
| Whether he stands | 0.59 |
| How he moves | 0.66 |
| All of Mario | 0.78 |
| The enemies | 0.60 |
| The ground, pipes and blocks | 0.60 |
| Mario, enemies and ground | 0.76 |

Nearly all the loss was in Mario's own motion. Compared field by field
with the game's (`scripts/dev/motion_check.py`), vision's motion model
held Mario's vertical speed at 4 pixels a frame, the fastest fall, in
most frames he stood: the model's own movement rules never stop a fall,
the game's landing does, and Block SMB copies the landing every frame he
stands. The outcome network reads his vertical speed, so from the screen
a standing Mario looked to it like one falling fast, in every situation
it decided in. Vision's estimate now stops the fall when Mario is seen
standing and the model has him falling or level (a jump just started is
kept: the screen shows the takeoff a frame late). With the same network:

| Share of tries passed, from the screen | Before | Fall stopped | Exact positions |
|---|---|---|---|
| 1-1 and 5-1 (tuned) | 0.77 | 0.79 | 0.98 |
| The six untouched levels | 0.53 | 0.71 | 0.74 |

1-1 went from 0.82 to 0.96, 4-1 from 0.46 to 0.67, 7-1 from 0.50 to 0.81.
5-1 fell from 0.73 to 0.67: one start, where Mario jumps into a Piranha
Plant rising from the next pipe, is shared by nine of the bench's
obstacles and counted in each.

The next error the field-by-field check showed: run into a wall, Mario
is stopped by the game (speed 0, pushed back a pixel a frame) while
vision's model ran on at full speed, because each change in his running
sprite's width threw away its speed samples before they could correct
it. The estimate now stops him as the game's wall contact does when, over
four frames, his leading edge has moved on at most a pixel while the
model has him running, and a seen solid's side is just ahead (without
that condition a scroll measured wrong stopped him in open running, in 8
of 46 stops on 2-1 and 7-1; with it, in none). On the ground of 6-1 his
speed now agrees with the game's in 1,636 frames of about 1,720 (1,593
before). In play it changes little: 0.82 of tries passed on the tuned
levels (0.79) and 0.70 on the untouched ones (0.71), within what one
bench to the next varies.

Scored again with both corrections (same network, score only):

| On the real game | Before | Both corrections | Exact positions |
|---|---|---|---|
| Tries at an obstacle failing, held-out levels, from the screen | 46% | 24% | 25% |
| Whole held-out levels finished from the screen | 0 of 32 | 3 of 32 | 15 of 32 |
| Whole plays finished from the screen, all eight levels | 5 of 64 | 8 of 64 | 33 of 64 |
| 1-1 whole plays finished from the screen | 5 of 8 | 4 of 8 | 6 of 8 |

Obstacle by obstacle, seeing now costs the agent almost nothing on the
held-out levels. Whole levels still finish far less often from the
screen than with exact positions: a level is about 35 obstacles in a row,
and what vision gets wrong now is rarer but still enough to end most
plays somewhere.

## What ends plays in Block SMB itself (2026-11-16)

Since the corrections to vision, an obstacle tried from the screen fails
about as often as with exact positions; what is left is in choosing and
controlling, and those are worked on in Block SMB only (requirements.md,
section 3). The widened network (`outcome_widened_20261113`) finished 134
of 200 plays of the exam's 100 fresh random levels (both modes) and died in
65. What killed Mario (`scripts/dev/block_smb_deaths.py`): pits 24, Hammer
Bros and their hammers 13, fire bars, lava, Spinies, Bullet Bills and the
rest fewer each; in 44 of the 65 deaths the network had given the fatal
choice less than a 5% chance of death.

**The jump planner against Block SMB.** Every jump in those plays, the
plan in force as Mario left the ground against what then happened
(`scripts/dev/jump_check.py`): of 5,832 jumps, 91.5% landed where planned,
4.1% elsewhere on the planned solid (some by a correction in the air as an
enemy moved), 3.1% on another solid, and 37 (0.6%) died where a landing had
been planned; at about 29 jumps a level, those alone end one level in six.
The landings planned with only a pixel or three of Mario's 12-pixel width on
the solid failed to happen as planned 37% of the time (2.4% with all of him
on it): a pixel of drift in the air, a wall's corner, a lift. The planner
now prefers a **firm** landing, with at least 4 pixels of him on the solid
(all of a narrower one), at takeoff and among its corrections in the air
(planner.FOOTING).

**A one-tile pit, as the game has it.** Runs ended in pits too: Mario ran
at a one-tile pit, dipped a pixel over it, met the far ledge's side and was
stopped by it as by a wall, and fell. Measured in the game (World 1-1 with
one column of its floor blocks cleared in the game's memory,
`scripts/dev/gap_rule.py`): walking or running, Mario crosses a one-tile pit;
the game sets him on top of a block he meets with his feet up to 3 pixels
below its top, and stops him at 4; stopped over the pit, he falls in; a
two-tile pit he falls into. Block SMB stopped him at any overlap, the
planner at 3 pixels. Both now follow the game (sim/env.py STEP_UP, for
blocks; lifts, the game's objects, were not measured so and keep their
sides; planner.WALL_DEPTH).

With the same network, unchanged:

| Fresh Block SMB levels (200 plays) | Before | Firm landings | And the game's step onto a ledge |
|---|---|---|---|
| Finished | 134 | 141 | 144 |
| Died | 65 | 59 | 56 |
| ... in a pit | 24 | 22 | 13 |
| Jumps dying where a landing was planned | 37 | 33 | 32 |

**Hammers still held.** Of the 15 deaths by Hammer Bros, 6 were hammers,
and 4 of those had been in sight when the fatal jump was chosen, most still
held over the Bro's head: the planner took a held hammer for one already
thrown and foresaw it falling from there. It now tells a held one by what
is seen (it has moved only with the Bro, never up or down) and foresees it
kept there until the game's 14 frames of hold are up, then thrown toward
Mario (planner.held): 32 of 36 held hammers in Hammer Bro scenes are then
foreseen to the pixel for 60 frames. It changes little by itself (144
levels finished; Hammer Bro scenes 169 of 200 passed against 171): most of
those deaths are Mario touching the Bro himself, as it jumps up to a ledge
he stands on or as a run starts beside it, and when a Bro will next jump is
not seen.

Scored on the real game with these corrections (score only; the network
unchanged), World 1-1's four starts in each of the two modes finish in 8 of
8 plays with exact positions (6 of 8 before) and in 5 of 8 from the screen
(4 of 8 before).

**Things falling through the air.** The planner kept a walker already in
the air (a Paratroopa stomped out of the air, a Goomba, a Koopa or a Spiny
falling, a Hammer Bro jumping) at the speed it was falling at, and planned a
second bounce off a stomped Paratroopa that never came. It now lets one fall
as the game's do, faster each frame to the same limit as Block SMB, onto
the first top under it (planner.enemy_paths). Measured against Block SMB in
25 fresh levels, the place it foresees for a falling Goomba, Koopa or Spiny
16 frames on is now at the pixel at the median (12 to 16 pixels off before);
a Hammer Bro's still drifts (7 pixels at 16 frames, 22 before: it falls a little
faster, and when it jumps is not seen). On 400 plays of 200 fresh levels the
network unchanged finishes 286 against 280.

**Lifts, as the game has them.** A lift coming down onto a rising Mario
pushed him aside in Block SMB (13 pixels, off the jump), and one he fell
into from below, deeper than its top, set him on it. Measured in the game
(World 1-3's lift going up and down, Mario put beside, under and over it in
memory, `scripts/dev/lift_contact.py`): rising into its underside, he falls
from where he is, neither pushed down nor aside, his run kept; falling, he
is set on it only with his feet at most 4 pixels into its top, and passes
through it deeper; met from beside, it stops him as a wall. Block SMB and
the planner now follow (sim/env.py and planner.py LIFT_*; met from beside near its top, as measured
afterwards: below). With both, the
same 400 plays finish 284 (286 with the first alone: no change beyond what
a different course through a level gives); the network learned with the
old lifts.

## Learned again in the corrected Block SMB (2026-11-17)

The deciding network learned from nothing again (`scripts/learn_in_block_smb.sh
corrected_20261116`, three rounds, 7.8 hours) in Block SMB with the firm
landings, the game's step onto a ledge and held hammers above, but not yet
the falling and the lifts, which came while it ran. The network is kept as
`data/outcome/outcome_corrected_20261116.pt`. The exam after each round
(100 fresh random levels, both modes, and 4,200 skill scenes):

| Round | Fresh levels finished (of 200) | Skill scenes passed | The widened run's round |
|---|---|---|---|
| 1 | 114 | 96.9% | 114 |
| 2 | 142 | 98.2% | 133 |
| 3 | 142 | 97.6% | 134 (144 with the corrected controller) |

Both networks played with the present code: in Block SMB, 400 plays of 200
fresh levels (`scripts/dev/block_smb_deaths.py`, first seeds 100000 and
100100), and on the real game (score only), every bench in both ways to
play and every level whole, from four starts in each of the two modes:

| | The widened network | Learned again |
|---|---|---|
| Fresh Block SMB levels finished (of 400 plays) | 284 | 291 |
| ... died in a pit | 32 | 38 |
| ... by Hammer Bros and their hammers | 23 | 26 |
| ... in lava or by fire bars | 22 | 16 |
| Held-out real levels: tries at an obstacle that fail, exact positions | 26% | 18% |
| ... from the screen | 27% | 30% |
| Held-out real levels finished, exact positions (of 32) | 10 | 2 |
| ... from the screen | 2 | 4 |
| World 1-1 finished (of 8), exact positions / from the screen | 8 / 7 | 8 / 7 |
| All eight scored levels finished (of 64), exact positions / from the screen | 27 / 9 | 16 / 12 |

Per level (share of tries at an obstacle that fail, and whole plays
finished of 8; W the widened network, A the one learned again):

| Level | Exact positions, W | A | From the screen, W | A | Whole, exact, W | A | Whole, screen, W | A |
|---|---|---|---|---|---|---|---|---|
| 1-1 | 2% | 5% | 6% | 8% | 8 | 8 | 7 | 7 |
| 5-1 | 3% | 4% | 29% | 31% | 2 | 6 | 0 | 1 |
| 2-1 | 16% | 40% | 35% | 35% | 7 | 0 | 0 | 0 |
| 3-1 | 29% | 31% | 42% | 44% | 0 | 0 | 0 | 0 |
| 4-1 | 15% | 15% | 36% | 18% | 3 | 2 | 2 | 2 |
| 6-1 | 50% | 28% | 32% | 48% | 5 | 0 | 0 | 2 |
| 7-1 | 32% | 28% | 37% | 34% | 2 | 0 | 0 | 0 |
| 8-1 | 13% | 6% | 12% | 24% | 0 | 0 | 0 | 0 |

Learning again in the corrected Block SMB made no clear difference. In
Block SMB it finishes 7 more plays of 400, about what a different course
through the levels gives. On the real game the two differ level by level
in both directions. A whole play is deterministic and the four starts
differ by a few frames only, so each level's eight whole plays are close
to two samples, one for each mode: one change of course swings a level
from 7 of 8 to 0. The benches, which try each obstacle from its own
start, are the finer measure. With exact positions the network learned
again fails 18% of its tries on the held-out levels, against 26%; from
the screen it fails 30%, against 27%. What seeing costs it is that
difference, largest on 6-1 and 8-1, and is worked on with seeing's own
data. Its deaths in Block SMB are those of before: pits first, then Hammer
Bros, and in 73 of its 108 deaths the network had given the fatal choice
less than a 5% chance of death.

### Pits, traced again (2026-11-17)

Pits were still the first killer of the network learned again (38 of 109
deaths in the 400 plays). Three causes were found by replaying them, each
where the planner or the controller and what Mario then did came apart.
With all three, the network unchanged finishes 588 of 800 plays (from first
seeds 100000 and 100200) against 567 with the lifts' first correction alone,
and 57 of them end in pits against 77.

**Lifts and ledges met from beside.** Jumping up to a balance lift, Mario
reached its side still rising with his feet 2 pixels below its top; Block
SMB stopped him there and he fell past it into the pit, while the plan had
him land on it. Measured in the game (World 1-3's lift, Mario run right into
its side at every depth and vertical speed, `scripts/dev/lift_contact.py
--side`), by where his feet are after the frame's moves of Mario and lift:
from 1 pixel above its top to 4 into it, falling or level, he is set on it;
rising with them there or deeper, or falling with them deeper than 4, his
run is stopped; higher, he passes clear. Block SMB stopped him at any depth
(wrong when falling); the planner let him through whenever his feet were
within 3 pixels of the top (wrong when rising), and when falling let him
through a lift's side, or a block's within its 3-pixel step, and on down to
the floor under it. Both now follow the game, and from the same standing
starts the planner foresees every jump at a raised block or lift where
Block SMB lands him (`scripts/tests/test_lifts.py`). The same 400 plays:
295 finished against 291, 32 deaths in pits against 38.

**Letting go once down.** An in-flight correction kept Mario clear of a
piranha plant rising out of the pipe he was to land on by landing him on
its last pixel; the planner allowed it because, buttons released, he would
slide off onto the ground beside it. The controller instead kept pressing
on, as it does after a plan's last button until it has seen him stand two
frames, and carried him over that ground into a pit. Now, once Mario has
been down on something after the plan's buttons are done, it lets go, as
the planner foresees. Over 800 plays (the 400 and another 400 from first
seed 100200) it finishes 571 against 567, 72 deaths in pits against 77: no
clear difference, kept because the controller now does what the planner
expects of it.

**A gap before a step up.** A run ended where Mario could still stop, asked
only of the spot where he would stop: beyond the end of the ground there was
a one-tile gap and then a ledge 16 pixels higher, and the run took the
ledge for a wall that would stop him, as a pipe does. He ran off the ground,
met the ledge's side over the gap and fell in. A run now asks of the whole
stretch to where he would stop: a gap he would fall into (as wide as he is
or wider, and not a one-tile gap whose far side is at most a step above his
feet, which he crosses as in the game) is a pit (controller.pit_ahead). Over
the same 800 plays: 588 finished against 571, 57 deaths in pits against 72.

**A springboard springing back.** Thrown up by a springboard with his run
held, Mario was shoved a whole width back off it: the springboard snaps back
to its rest in a frame, into his feet as he rises, and Block SMB took its
side for a wall. It now meets a Mario already over it only by his feet, and
not at all as he rises off it, as the game throws him straight up
(`scripts/tests/test_springboards.py`). On the 800 plays it changes little
(583 finished against 588, 56 deaths in pits against 57); it is kept as a
correction of Block SMB to the game.

**Hammers not yet thrown.** Hammer Bros and their hammers became the next
killer (51 of the 800 plays). Of the deaths by hammers during a jump, nearly
all were by a hammer that did not exist when the jump was chosen: it
appeared over the Bro's head as Mario jumped over or onto it and met him
while still held, 6 to 15 frames old. A Hammer Bro throws on a beat (one
every 49 frames, measured in the game), so the planner now foresees each
one's next hammers from the last one seen of it (its age is how long it has
been in sight), held over its head as the Bro moves and then thrown toward
Mario; one with none of its hammers in sight keeps one over its head all
the while, as a hammer may appear any frame (planner.coming_throws; a
Hammer Bro is told by the state, Block SMB's record or vision's type). The
800 plays: 584 finished against 583, deaths by hammers 25 against 30; the
Hammer Bro scenes: 187 of 200 passed against 182.

**A Paratroopa just stomped.** In a quarter of the deaths by Koopas, Mario
had stomped the Koopa out of its wings the frame before: bounced up but
still touching it, Block SMB had it hurt him. Measured in the game (World
1-3's red Paratroopas, big Mario dropped onto one from a range of heights
and speeds, `scripts/dev/stomp_contact.py`): stomped deep, he still touches
it one or two frames after, and is never hurt. Block SMB now leaves a Koopa
just stomped out of its wings harmless while he still touches it (the
planner already took a stomped enemy for harmless). The 800 plays: 587
finished against 584, 16 deaths by Koopas against 21.

**A choice refused, answered in the same frame.** Mario landed on a
springboard, and the network, wrong about what could be done from it (it
called landing back on the springboard possible and the lands beyond the
wall it serves impossible, the reverse of the planner), picked one landing
after another that the controller could not plan. Each refusal left its
frame idle, the springboard's squash ran out with nothing pressed, and it
threw him up drifting back into the pit behind. The agent now answers a
choice refused as it starts with the chooser's next in the same frame, up to
eight (framework/agent.py; it did so before 2026-11-11, and was put back
then only because it had come from tracing a death in the real game). The
800 plays: 607 finished against 587, 45 deaths in pits against 55.

**A Hammer Bro's own path.** The planner foresaw a Hammer Bro as a walker,
which walls turn back: one dropping through the brick row it had stood on
was turned by the row every frame, foreseen 1.5 pixels from where it fell,
and the jump past it grazed it. A Hammer Bro (Block SMB's, as measured in
the game) meets no walls, stays at its height while it stands, falls under
its own gravity (0.25 a frame, not a walker's 0.2) and passes through the
top it drops from. The planner now gives it that path, the top dropped from
told by its speed: a drop starts with a hop up at 3.25 pixels a frame, so
the top under it where such a hop would have started is passed through
(planner.BRO; the chooser still sees it as a walker, so the network's inputs
are unchanged). Over every flight of a Bro jumping between floors its
foreseen height is Block SMB's exactly (`scripts/tests/test_hammer_bros.py`).
The 800 plays: 610 finished against 607, 13 deaths by Hammer Bros against
26; the Hammer Bro scenes: 185 of 200 passed against 181.

Tried and not kept: a run that asks whether Mario could still stop short of
a pit after this frame's press, not as if released now (a run chosen again
each frame pressed on a frame and braked the next, and slid off a ledge):
574 of the 800 finished, but 90 deaths in pits against 72. Nor: each foreseen
fireball's box kept wider by how far off it may be (half a step of its
bar's turn at its distance from the hub): 593 finished against 587 and the
fire bar scenes 190 of 200 against 186, but as many deaths by fire bars (23
against 21), so not what kills Mario at them. Nor: a jump's re-plans (every
4 frames of its run-up) kept able to carry on the plan they replace. A step
down from a block, pressed 4 frames then let go, could not be re-planned:
walking off was no longer allowed once the plan's takeoff (never, for a
walk-off) was counted down, and letting go at once was not among the
pressings tried (4 to 32 frames); the plan put in its place overshot onto
the last pixels of the next step, and Mario slid into a pit. With walking
off still allowed and every pressing from 0 to 32 frames in fours, 596 of
the 800 finished against 610 (602 with the first alone, 606 with the
second): no better, so neither is kept.

## Learned again with the day's corrections (2026-11-18)

The deciding network learned from nothing once more (`scripts/learn_in_block_smb.sh
sided_20261117`, three rounds, 22 hours with Block SMB tracing at its side)
in Block SMB with the lifts and ledges met from beside, the controller
letting go once down, the gap before a step up, and the springboard
springing back. Its rounds 2 and 3 sampled with the code merged during the
run too (a Hammer Bro's hammers and its path foreseen, the Paratroopa just
stomped, a refused choice answered in the same frame): what it learned from
is two versions' play. The exam after each round (100 fresh random levels,
both modes, and 4,200 skill scenes):

| Round | Fresh levels finished (of 200) | Skill scenes passed |
|---|---|---|
| 1 | 156 | 97.7% |
| 2 | 161 | 98.1% |
| 3 | 152 | 98.0% |

The third round is kept, as `data/outcome/outcome_sided_20261117.pt`, by
Block SMB alone: on 800 fresh plays (first seeds 100000 and 100200) with the
present code it finishes 618 against the earlier network's 610 (the second
round, measured with the re-plan change tried above, finished 599 where the
third finished 617 and the earlier network 596). Both networks played with
the present code, on Block SMB and then on the real game (score only):

| | The earlier network | Learned again |
|---|---|---|
| Fresh Block SMB plays finished (of 800) | 610 | 618 |
| ... died in a pit | 46 | 38 |
| ... by Hammer Bros and their hammers | 34 | 41 |
| ... by Spinies | 22 | 8 |
| ... in lava or by fire bars | 32 | 30 |
| Held-out real levels: tries at an obstacle that fail, exact positions | 13% | 20% |
| ... from the screen | 31% | 17% |
| Held-out real levels finished, exact positions (of 32) | 5 | 7 |
| ... from the screen | 1 | 2 |
| World 1-1 finished (of 8), exact positions / from the screen | 8 / 5 | 8 / 6 |
| All eight scored levels finished (of 64), exact positions / from the screen | 16 / 8 | 20 / 10 |

Per level (share of tries at an obstacle that fail, and whole plays
finished of 8; E the earlier network, A the one learned again):

| Level | Exact positions, E | A | From the screen, E | A | Whole, exact, E | A | Whole, screen, E | A |
|---|---|---|---|---|---|---|---|---|
| 1-1 | 0% | 2% | 5% | 6% | 8 | 8 | 5 | 6 |
| 5-1 | 13% | 6% | 25% | 11% | 3 | 3 | 2 | 2 |
| 2-1 | 8% | 2% | 34% | 30% | 0 | 2 | 0 | 0 |
| 3-1 | 28% | 31% | 54% | 40% | 0 | 0 | 0 | 0 |
| 4-1 | 3% | 0% | 32% | 7% | 4 | 5 | 0 | 1 |
| 6-1 | 18% | 25% | 41% | 23% | 1 | 0 | 0 | 1 |
| 7-1 | 25% | 36% | 35% | 17% | 0 | 2 | 1 | 0 |
| 8-1 | 10% | 20% | 21% | 20% | 0 | 0 | 0 | 0 |

The new network plays from the screen about as well as from exact
positions: on the held-out levels it fails 17% of its tries from the
screen against the earlier one's 31%, though 20% with exact positions
against 13%. Each level's eight whole plays are still close to two
samples, so the benches are the finer measure. In Block SMB it falls into
fewer pits and is caught by fewer Spinies, and dies more often by hammers;
in 102 of its 175 deaths it had given the fatal choice less than a 5% chance.

What is left, by what the deaths show:

- **Lava pits.** In 10 of 14 deaths by lava fireballs (the earlier network,
  800 plays) the fireball had never been seen before the fatal choice: it
  leapt from a pit no one could tell from a plain one, as nothing in the
  state marked a pit as lava. Now (2026-11-18) Block SMB's pits that hold
  lava (those a lava fireball jumps from, and the one under Bowser's bridge)
  are seen: the state gives each as a surface of kind "lava" across the
  pit, its top where the game draws lava, which the network reads and the
  planner never stands on (State.lava). A network trained before reads the
  surfaces' numbers it knew and plays on. The network learned again with
  it does not die there less ([below](#learned-again-with-lava-pits-seen-2026-11-19)). Vision does not yet see lava in the real game (none
  of the eight scored levels has any); teaching it is seeing's own work.
- **Springboards.** The network is about 90% right on what can be done
  from one, but Mario stands on one in 1% of the sampled states, and the
  rest of its errors there are costly (a run chosen as the springboard
  throws him, landings named that cannot be planned).
- **Choices rated safe that are not**: caught between two Spinies, each
  run toward one was given under 4%.
- **Cannons.** Half of the deaths by Bullet Bills (6 of 12, the kept
  network, 800 plays) are by one fired as the choice was made or just
  after, from a cannon the state gives as ground (as the game's labels call
  it). Told apart (a cannon surface kind, from Block SMB's record and from
  vision), the network could learn what stands by one and the planner
  could foresee its shots by their beat; as with lava, it changes the
  network's inputs and so goes with a retraining.

Hammers, traced with the kept network (2026-11-18). Of its deaths by
hammers, a third were by one not yet thrown when the choice was made, and
others by one held when it was made. Two errors of foresight were behind
them:

- **A hammer's age past what tracks keep.** The planner tells when a
  Hammer Bro throws next from the age of its last hammer, the time it has
  been in sight; every source keeps a thing's places 32 frames
  (planner.TRACK_FRAMES, now one value for all), so a hammer 47 frames old
  read as 31, and the next throw was foreseen 16 frames late. A thrown
  thing seen that long now tells neither its age nor its thrower, and a
  Bro with no hammer of known age in sight holds one over its head all the
  while.
- **A hammer still held.** One counted as held only if it had never moved
  up or down, so a hammer over Bowser jumping, or over a Hammer Bro
  jumping, was taken for thrown and foreseen falling, 56 pixels below where
  it went. A held thing is now told by its holder: a Hammer Bro or Bowser
  near it whose last moves it has made exactly; it is foreseen going where
  its holder goes until thrown (planner.holder). Over every hammer held by a
  Bro jumping between floors its foreseen height is now Block SMB's exactly
  (`scripts/tests/test_hammer_bros.py`; when a standing Bro will jump is not
  known).

The 800 plays with the kept network: 621 finished against 618, 21 deaths by
hammers against 29.

**A Paratroopa hopping under bricks.** Block SMB stops anything rising
into a solid there (not yet checked against the game); the planner's hop
did not, and foresaw a Paratroopa hopping on up through the brick row over
it, while it fell back early into Mario's jump. Nor did it wait for one
falling the last pixels onto the floor: taken for standing, it hopped a
frame early from where it was. Both now as Block SMB has them: from every
frame of a Paratroopa hopping under bricks its foreseen height is Block
SMB's exactly (`scripts/tests/test_flying_paratroopas.py`). The 800 plays:
621 finished, as before, 15 deaths by Koopas against 16; kept as the
planner foreseeing what Block SMB does.

**Fire bars.** The fireballs that killed Mario were foreseen within a few
pixels, but two things came apart:

- **A slide off a step, unwatched.** Landed on a step's last pixel with
  speed, Mario slides off onto the floor below; the planner allowed it, as
  there was floor to catch him, but stopped watching the enemies as soon
  as he was off the step, and he dropped through a fire bar's sweep beside
  it. He is now watched on the way down too, falling released until he
  lands (`scripts/tests/test_smb_planner.py`).
- **Fireballs step.** Block SMB, as the game, puts a fire bar's balls at
  the whole step of its turn reached (32 a round, one every 4.6 or 6.4
  frames); the planner foresaw them turning smoothly from half a step on,
  half a step off either way (8 pixels a step far out on a bar), and half a
  step more for a bar turning anticlockwise. How far into its step a ball
  is shows when it last stepped (its track), so it is now foreseen at the
  whole steps from there: forecasts up to 40 frames ahead in the fire bar
  scenes are exact 94% of the time, against 41% (`scripts/tests/test_fire_bars.py`;
  a ball not yet seen stepping is foreseen as before).

The 800 plays: 623 finished against 621, 10 deaths by fire bars against 17.

**A slide off a step, followed down.** Watched on the way down, the slide
was still taken for caught once the watch ended (12 frames) with Mario in
the air: under a step's end a one-tile column three tiles lower caught him
only if he was still over it when he got down to it, and landed slowly he
slid off past it into the pit beyond (fast, he is carried over the pit:
Block SMB has both so). His fall is now followed down to what catches him,
or off the screen, a fall (`scripts/tests/test_smb_planner.py`). The 800
plays: 617 finished against 623, 34 deaths in pits against 40: no clear
difference, kept as the planner foreseeing what Block SMB does.

**A springboard landing, watched until the throw.** Landed on a
springboard, Mario is held where he is and pressed down with it until it
throws him (18 frames); no choice can do anything before then. The
planner watched such a landing for the chosen care's window only (a few
frames bold, 12 usual), with Mario's box where he landed, and a Bullet Bill
low enough to meet him only once pressed down, or coming a little after
the window, was taken for a safe landing. A springboard landing is now
watched until the throw, his box pressed down with the springboard frame by
frame as Block SMB has it (`scripts/tests/test_springboards.py`). The 800
plays: 621 finished against 617, 9 deaths by Bullet Bills against 14. Of
the rest, half are shots just fired from a cannon, which the network
cannot see coming (proposed above: cannons told from ground), and one is a
wait on a springboard whose throw carried Mario into a Bullet: the network
took that wait for safe.

Tried and not kept: following every landing's slide until Mario stops
(up to 64 frames, released), whatever the window, to catch a slide off a
lift's end after a bold landing's short window. The agent chooses again
within a few frames of landing, so a landing that would slide to an edge
60 pixels on was refused for nothing: 515 of the 800 finished, 77 deaths
in pits against 34.

**A stomp's bounce.** Hopping Paratroopas killed Mario 9 times in the 800
plays, Koopas of every other kind 9. In one, the planner foresaw the
Paratroopas' hops exactly, a stomp on the first and the second passed
under, and Block SMB's bounce off the first carried him into the second.
Block SMB's bounce (as the game's) sets Mario's upward speed and keeps the
fraction of speed he was carrying; the planner dropped that fraction and
foresaw him bouncing up to a pixel a frame higher, 5 to 12 pixels higher
at the top. It now keeps it, and foresees the bounce exactly
(`scripts/tests/test_smb_planner.py`). The 800 plays: 632 finished against
621, 16 deaths by Koopas against 18.

**A landing below the screen.** Pits killed Mario 33 times in the 800
plays. In one, a jump was planned onto a lift going down (a looping lift on
its way round) that, by the time he came down to it, was below the
screen's bottom: Block SMB takes Mario off the screen for dead whatever is
under him, but the planner asked whether he landed before whether he was
still on the screen. A landing with him off the screen is now a fall
(`scripts/tests/test_smb_planner.py`). The 800 plays: 635 finished against
632, 30 deaths in pits against 33.

**A run's edge, and a lift's pixel.** Two more of the pits:

- **A lower platform beyond a gap.** A run ends where Mario can still stop
  short of a pit, and the controller took a lower platform beyond a short
  gap for floor he would slide onto. At speed he slid off the ledge and
  flew past it as he fell, or landed on it at speed and slid off its far
  end. A lower one now holds him only if, carried on at his speed as he
  falls, he comes down over it, and his slide is counted again from where
  he lands at the speed he lands with. Released at every speed and place
  on such a ledge in Block SMB, the run's check no longer misses a fall
  (the old one missed 29 of 195), at 8 more stops where he would have
  stayed on (`scripts/tests/test_smb_planner.py`).
- **A lift at whole pixels.** Block SMB places a lift at whole pixels each
  frame, as Mario's collisions take it; the planner moved it in fractions
  of a pixel, and a head bump on a lift going down, a fifth of a pixel
  outside Block SMB's 4-pixel reach in the planner, was missed: the jump
  meant to land on it bumped and fell into the pit under it. Foreseen
  lifts are now at whole pixels: at Block SMB's place exactly 77% of the
  time against 5%, and never more than a pixel off (where in its pixel a
  lift is, the state does not show; `scripts/tests/test_looping_lifts.py`).

The 800 plays with both: 637 finished against 635, 35 deaths in pits
against 30. The plays that newly die in a pit were traced: each change on
its own takes some of them, and a run toward a lift moving across killed
him on a path the change had only nudged (no clear difference, kept as the
controller and the planner doing what Block SMB does).

**A run chosen again at an edge, and a lift carrying him down.**

- A run that ends at an edge presses back for a frame, and Mario,
  turned to face back while still moving on, skids: his braking doubled,
  the run's check found he would stop short of the edge. The next run
  chosen pressed on, turning him round again; from there he could not
  stop, and the check, asked once more after the press, ended that run a
  frame later. Forward, back, forward, back: he kept his speed and went
  over. A run now ends at the edge wherever this frame's press would take
  him over (`scripts/tests/test_smb_planner.py`, checked against Block SMB
  with Mario skidding at a ledge).
- With lifts at whole pixels, a landing on a lift going down came out at
  the screen's last row rather than a few rows past it, and was taken for
  a landing; the lift carried him off the screen a frame later. The lift
  he lands on is now followed through the landing's window, and a landing
  it carries off the screen before he can choose again is a fall.

The 800 plays with both: 648 finished against 637, 22 deaths in pits
against 35. Before the springboard correction above the network, the
same, finished 617 of the 800; it now finishes 648 (deaths in pits 22
against 34, by Koopas 17 against 18, by Bullet Bills 8 against 14).

**Something falling onto a run.** A run ends when an enemy at Mario's
level will meet him soon; things above his level (a hammer coming down, a
Spiny's egg) were not looked at, and a run back took him under a hammer
falling just behind him. Things above him nearby are now followed along
their own foreseen paths (the planner's) against his run over the care's
threat frames, kept the care's berth wider, and the run ends if one meets
him (`scripts/tests/test_smb_planner.py`). The 800 plays: 649 finished
against 648, deaths by hammers 19 against 22, by Hammer Bros 14 against
17; the controller's work each frame is not measurably more.

**A jump at a block, frame by frame.** A careful jump at a brick row was
foreseen landing on it; in Block SMB it was stopped against the row's side
and came down onto a Hammer Bro below. Compared frame by frame with Block
SMB over 720 jumps at a row of blocks (heights, distances, holds), the
planner's Mario went where Block SMB's did in 521. Four rules differed:

- at a block's side Block SMB sets Mario flush with it; the planner left
  him where he was the frame before (up to 2 pixels short, a fall past a
  corner foreseen beside it);
- it stops his sideways speed but keeps its fractions; the planner zeroed
  them, a pixel off once he was clear of the block;
- it sets him on a block met with his feet up to 3 pixels into its top
  only while he falls or is level; rising, the block is a wall (the case
  above);
- whether he lands or bumps his head goes by his speed after the move: at
  the top of a rise, moved up a pixel, he is set on the block.

The planner now has all four, and goes where Block SMB goes in all 720
(`scripts/tests/test_smb_planner.py`).

The 800 plays: 661 finished against 649 (deaths by hammers 13 against 19,
in pits 21 against 22; by Hammer Bros 20 against 14, by Spinies 12
against 8).

**Down a staircase at speed.** Landed at speed on the last pixels of a
staircase's top step, Mario slides off and comes down the steps. The
planner took him off the step as soon as no jump could start there (a few
pixels before his body is past its end, where Block SMB drops him): his
fall began two frames early, he was foreseen landing on a lower step that
Block SMB's Mario flies past, and safe; Block SMB set him down on the
floor's last pixel, over the pit. He now falls when his body is past the
end, the test for a jump still starting kept apart (off the end with
nothing under him, or so near it that no jump could start, it is a slide
into a pit), and after such a fall his slide where he lands is followed
until he has footing to jump from, stops, or goes off that too
(`scripts/tests/test_smb_planner.py`).

The 800 plays: 665 finished against 661, 17 deaths in pits against 21.

**A wait on a springboard.** Standing on a springboard, waiting is no wait:
it presses Mario down and throws him up. Waits there, rated safe by the
network (Mario stands on a springboard in 1% of the sampled states), threw
him into a Bullet Bill, a pit and Lakitu. The controller now foresees the
throw (braked until it comes, released after: what the wait presses) with
the planner, enemies along their foreseen paths, and refuses the wait, as
it refuses a jump it cannot plan, when the throw comes down onto an enemy
or into a pit (`scripts/tests/test_springboards.py`, checked against Block
SMB's throw). Where the jump that landed him on the springboard already
decided the throw, every choice there is bad: foreseeing a springboard
landing through its throw is left to do.

The 800 plays: 665 finished, as before (the traced plays are not among
them; no clear difference, kept as the controller foreseeing what Block
SMB's throw does).

**Left at a walk.** The run button is held going right only, in Block SMB
as in the real game's buttons (right and right-jump add it); going left
Mario walks, at most 1.5 pixels a frame. The planner, and the controller's
checks of a run, took every press for a run: a jump to the left over a
Spiny was foreseen landing 20 pixels further than Block SMB's, on the
Spiny. Over 36 jumps to the left (speeds, run-ups, holds) the planner went
where Block SMB went in 12; now in all 36 (`scripts/tests/test_smb_planner.py`).

The 800 plays: 675 finished against 665, deaths by Spinies 10 against 14.

Tried and not kept: the run's look along foreseen paths widened from
things above Mario to everything near him (a fire bar sweeping in beside
him, a shell kicked after him). Runs then ended too often near things that
would have passed: 667 of the 800 finished against 675, deaths by hammers
17 against 14, by lava fireballs 19 against 14.

**Where the planner stands against Block SMB.** Over 100 fresh levels
played for points and for speed, 5,857 jump plans were carried out
unchanged to their end; 97.4% ended where they foresaw, to the pixel. Of
the 152 that did not, none killed Mario: 25 are landings 12 pixels taller
than foreseen (a mushroom taken during the jump), and most of the rest
landings on moving lifts 1 to 3 pixels off (Block SMB swings them; the
planner moves them at their present speed, and where a lift is within its
pixel and its swing the state does not show). What still kills Mario is
the network's choices (a bold landing beside a Hammer Bro, a wait on a
springboard) and what cannot be seen: a lava fireball still under the
lava (all 7 lava deaths traced), a cannon's fresh shot, a Spiny just off
the screen's edge.

Tried and not kept: landings a wait can stop on preferred. In four of the
six deaths in a pit during a wait, a bold jump had landed Mario at a run's
speed on a 32-pixel block, a 24-pixel lift or the last pixels before a
pit; its few frames of watching ended with him still sliding, and the wait
chosen next braked him off the end. Foreseeing that braked slide agrees
with Block SMB on every landing tried, and with it preferred (and, where
no jump held toward the goal gave one, jumps braking in the air tried)
three of the four finish. But over the 800 plays it made jumps slower
where speed served the next one: 656 finished against 675 (655 with the
preference at takeoff only, 659 in flight only), the deaths in pits
unchanged at 15, and more by fire bars and Spinies.

## Learned again with lava pits seen (2026-11-19)

The deciding network learned from nothing once more
(`scripts/learn_in_block_smb.sh lava_20261118`, three rounds, 27.5 hours)
with Block SMB's pits that hold lava given in the state. As before, its
later rounds sampled with the planner's corrections of 2026-11-18 merged
during the run. The exam after each round (100 fresh random levels, both
modes, and 4,200 skill scenes):

| Round | Fresh levels finished (of 200) | Skill scenes passed |
|---|---|---|
| 1 | 147 | 98.7% |
| 2 | 152 | 98.8% |
| 3 | 170 | 98.6% |

None is kept. On the 800 fresh plays with the present code the rounds
finish 582, 626 and 657, against the kept network's 675; the third is
better only on the exam's 100 levels (170 against 164). Both played with
the present code, on Block SMB and then on the real game (score only):

| | The kept network (2026-11-18) | Learned again, lava seen |
|---|---|---|
| Fresh Block SMB plays finished (of 800) | 675 | 657 |
| ... died in a pit | 15 | 29 |
| ... by lava fireballs | 14 | 15 |
| ... by Hammer Bros and their hammers | 32 | 33 |
| Held-out real levels: tries at an obstacle that fail, exact positions | 17% | 24% |
| ... from the screen | 26% | 27% |
| Held-out real levels finished, exact positions / from the screen (of 32) | 8 / 4 | 8 / 4 |
| World 1-1 finished (of 8), exact positions / from the screen | 8 / 6 | 8 / 5 |
| All eight scored levels finished (of 64), exact positions / from the screen | 20 / 13 | 19 / 10 |

Per level (share of tries at an obstacle that fail, and whole plays
finished of 8; K the kept network, L the one learned again):

| Level | Exact positions, K | L | From the screen, K | L | Whole, exact, K | L | Whole, screen, K | L |
|---|---|---|---|---|---|---|---|---|
| 1-1 | 3% | 8% | 10% | 2% | 8 | 8 | 6 | 5 |
| 5-1 | 5% | 25% | 11% | 11% | 4 | 0 | 3 | 1 |
| 2-1 | 20% | 43% | 23% | 49% | 0 | 3 | 0 | 0 |
| 3-1 | 24% | 18% | 41% | 32% | 0 | 0 | 0 | 0 |
| 4-1 | 6% | 27% | 27% | 38% | 4 | 6 | 2 | 3 |
| 6-1 | 16% | 27% | 28% | 35% | 0 | 0 | 1 | 1 |
| 7-1 | 27% | 25% | 32% | 30% | 2 | 1 | 1 | 0 |
| 8-1 | 19% | 21% | 19% | 10% | 2 | 1 | 0 | 0 |

Seeing which pits hold lava did not teach the network to die there less.
It still gives its fatal jumps over lava a 2% chance of death (median, as
the kept network does), and about that is right: a lava fireball leaps
again 126 to 315 frames after its last leap, at random, and while it is
under the lava nothing seen tells when. A jump over its pit is a gamble of
a few percent that only waiting for the fireball to show itself would
avoid, and nothing in the state said how long ago it last went under.

So the state now says it (2026-11-19): each lava pit gives the frames
since its fireball was last in sight (counted by the world as it follows
what is seen, from the first sighting on; 0 while it is up), and whether
it has been seen at all. The network reads both after the surface's kind
(at most 320 frames: past the longest wait between leaps it tells
nothing more), so a network trained before still reads the numbers it
knew. It is what a player watching the screen knows, and vision could
give it the same way once it sees lava. The network learned again with
it (`scripts/learn_in_block_smb.sh lavatime_20261119`, three rounds, 32.3
hours). None of its rounds is kept:

| Round | Exam: fresh levels finished (of 200) | Skill scenes passed | Fresh Block SMB plays finished (of 800) | ... died in a pit | ... by lava fireballs | ... by Hammer Bros and their hammers |
|---|---|---|---|---|---|---|
| The kept network (2026-11-18) | 164 | | 675 | 15 | 14 | 32 |
| 1 | 154 | 98.1% | 617 | 41 | 15 | 41 |
| 2 | 169 | 98.5% | 646 | 29 | 10 | 41 |
| 3 | 161 | 98.8% | 656 | 32 | 19 | 29 |

Knowing how long a fireball has been under the lava did not teach the
network to wait for it either. All three rounds' deaths by lava come in
jumps, none in a wait, and the third gives its fatal jumps the same
chance of death as the kept network does (2.3% median against 2.2%).
Even a network that knew the risk exactly would jump: the chooser counts
any choice under 5% as safe and takes the quickest, and a jump over lava
is a risk of a few percent. The input stays in the state (a network that
does not use it loses nothing), for vision to give and for a chooser that
weighs small risks against time.

The kept network's real-game score with the present code, against the
same network with the code of 2026-11-18 (above): whole plays finished 20
of 64 with exact positions as before, 13 of 64 from the screen against 10;
on the held-out levels 17% of tries at an obstacle fail with exact
positions against 20%, 26% from the screen against 17%.

Tried and not kept: a stricter "safe" for the chooser. Of the kept
network's 114 deaths in the 800 plays, 32 come in a choice it gave a
chance of death between 1% and 5%, and 27 in one it gave less; the
chooser counts anything under 5% as safe and then takes the quickest. In
one traced death by a fire bar the bold landing was given 0.24% and the
careful ones of the same jump 0.02%: the network ranked them right, and
in the sampling the bold one led to death and the careful ones did not,
but both were under 5%. With 1% as safe, 669 of the 800 plays finish
against 675, 118 die against 114, and about 60 plays changed each way.
A stricter line throws out quick choices whatever they gain.

Tried and not kept: a chance of death weighed against speed (2026-11-22).
The small chances can be chosen by: on 1.2 million choices of the fresh
sample sets, each played out, the kept network's guesses rank them (of
those it gives under 5%, a fatal one is ranked above a safe one 89% of the
time) and the true rate rises with every band of the guess, though it is
about twice the guess below 5% (given 1 to 2%, 2.8% died). So, among the
choices under 5%, each was charged its chance of death times a weight in
progress a frame. On 400 plays of other fresh levels (seeds from 120000)
the weights 0, 25, 50, 100, 200 and 400 finished 328, 335, 324, 332, 324
and 318; on the 800 plays the best, 25, finished 673 against 675. A heavy
weight made Mario wait more, and waiting is not safe in itself: at 400,
deaths in a pit while waiting went from 3 to 9 and by lava fireballs from
5 to 12.

Nor would waiting have saved Mario at lava. At 125 lava pits of 200 fresh
lava scenes, he stood before the pit and waited 0 to 240 frames, and every
jump to beyond it was guessed and played: jumping at once with the
network's safest pick died at 2 of 123 pits, waiting until the fireball
had leapt and gone under again at 5 or 6 of them. The danger is before the
fireball has first been seen (the best jump then dies 8% of the time,
guessed at 2%); standing there walks into its first leap. The kept
network's deaths by lava all come in the air, partway through a jump.

### What seeing costs, traced again (2026-11-19)

From the screen the kept network fails 26% of its tries at obstacles on
the held-out levels against 17% with exact positions. Two of the bench's
starts failed every try from the screen and none from memory: 1-1's pit
between the last staircases (0 of 8) and 3-1's from x 832 (0 of 8).

- **A takeoff seen a frame late let Mario speed up in the air.** Vision's
  motion estimate runs the game's motion rules on the buttons pressed.
  The screen shows a jump's takeoff a frame late, and the estimate ran
  that frame as one on the ground, with the run button held: Mario went
  from 24 (the walking top speed) to 25, and in the air 25 or more keeps
  the running top speed, 40. At 1-1's pit the game kept him at 24; the
  estimate had him at 30, the flight check let go of right for two
  frames, and he met the far staircase's side 1 to 2 pixels below its
  top. Rising, Mario is now in the air whatever the screen shows. 1-1's
  pit is passed in 8 of 8 tries; the tries at obstacles that fail from
  the screen are 22% on the held-out levels (26% before), 8% on 1-1 and
  5-1 (11%); whole plays of the eight levels finished from the screen 11
  of 64 against 13.
- **A rising Piranha Plant is seen late.** At 3-1's start from x 832 a
  plant rose under Mario's jump over its pipe. The game's memory shows
  its head over the pipe's top from frame 51; vision's network first
  finds it at frame 58, 4 pixels tall, and the state leaves out enemies
  under 6 pixels (fragments in 1-1's second pit were read as Goombas),
  so the plant comes into the state at frame 62. Tried and not kept: a
  plant's head on a pipe's top kept however small. That start failed as
  often (6 of 8 tries), the tries failing over the bench rose (held out
  24% against 22%), and whole plays of the eight levels finished 14 of 64
  against 11.
- **A Paratroopa just bounced was taken to hang in the air.** Vision's
  tracker averages a thing's moves and starts again at every reversal of
  course, and a hopping Paratroopa reverses at every bounce: for the 7
  frames until 8 samples were back, the state had it still. At 8-1 from
  x 2640 those were the frames in which the flight check pulled Mario's
  jump over it back, and it came down on him; the game's memory, read
  from its places, had it rising at once. Its speed is now read from its
  moves, bounces included, as the memory source reads its places: that
  start is passed in 5 of 8 tries against 3, the rest as before (held
  out 21% of tries failing against 22%), whole plays 12 of 64 against 11.
- **A thing whose sprite changed shape was taken for a new thing.** The
  tracker follows a thing by its box's left side and top, within 8 pixels
  a frame. At 3-1 from x 2256 a falling Koopa's drawn top dropped 11
  pixels while its feet fell 3: a new track, unmeasured for 8 frames and
  so a walker on the air, and the jump planned over it then met its
  fall. Where one side jumps and the opposite one holds, the thing is now
  followed by the side that held. That start fails as often (something
  else there too), but over the bench 18% of tries at obstacles fail on
  the held-out levels against 21% (17% with exact positions), 23% on the
  six levels never used to tune anything against 26%; whole plays 11 of
  64 against 12.
- **Tried and not kept: what is seen moved on one frame.** A picture
  shows the sprites and the scroll as they were before the game's last
  step (the pixel labels read them from the saved state taken before it),
  so from the screen Mario's height trails the game's memory by a frame
  as he rises, and a jump between 2-1's pair of Goombas came down on the
  second. Moving Mario on by the motion model's move for the last button
  and each enemy by its speed made things worse: 28% of tries at
  obstacles failing on the held-out levels against 18%, 16% on 1-1 and
  5-1 against 8%, whole plays 8 of 64 against 11. The rest of seeing
  (the motion estimate's corrections, the controller's checks on what is
  seen) has been set on the frame-old picture.
- **Tried and not kept: no slowing in open running.** At 5-1's start the
  estimate checks its last four frames' moves against the seen ones, and
  2 pixels short sets the speed to the seen one (kept for a jump against
  a step's side, a wall the motion rules do not know). Running on open
  floor, Mario's changing sprite lags his body by as much: the speed went
  from 22 to 16, he took off at 18 where the game had 25, the game took
  him to 40 in the air and the estimate kept 24, and he jumped into the
  first Goombas. Slowing only with a solid's side just ahead removed one
  of the two early deaths there, but over the bench the tries failing
  rose (held out 24% against 22%, 2-1 and 3-1 43% against 38%). Nor was
  a longer look kept (8 frames against 3 pixels, which the box's lag
  never reaches and a real speed error does): with the fixes below, held
  out 21% of tries failing against 18%, whole plays 9 of 64 against 11.
  The quick correction costs some plays and saves more.
- **Tried and not kept: the run-up a frame ahead (2026-11-20).** What
  failed at 3-1's start from x 832 was not only the late plant (above):
  the motion estimate ran a frame ahead of the game through the run-up.
  The game keeps the direction Mario last moved in while he stands, and
  pushes his first step twice as hard only while his facing and that
  direction differ; the estimate set the direction to none whenever it
  saw him stand, and at that start (Mario facing left) it read 25, the
  speed that lets a jump reach the running top speed in the air, where
  the game had 24. The jump came a frame early and slow, and fell short
  onto the plant's pipe. Kept to the game's rule (the direction taken
  from his facing on first sight, none at a level's start; kept, not
  zeroed, when he is seen to stand), the run from the screen followed the
  game's memory frame for frame and that start failed 1 try in 8 against
  6. But over the bench it lost more than it won: 69 deaths in the tries
  from distinct starts against 64, held out 21% of tries failing against
  18%, whole plays 8 of 64 against 11 (on 1-1 and 5-1, 4% against 7%).
  (Taking the direction for his facing at a level's start too, as the
  game mostly has it mid-level, put the estimate a frame behind at every
  start and was worse still: held out 23%.)
- **Tried and not kept: the tracker's turns, cut boxes and resized boxes
  (2026-11-20).** At 3-1 from x 2256 a falling Goomba's drawn box twitched
  a pixel back as its sprite changed, which the tracker takes for a
  reversal of course: its measured fall was dropped and it seemed to hang
  in the air. A Goomba walking in at the screen's right edge, its box cut
  there and growing upward as more of its round head came into view,
  seemed to rise for 16 frames. A falling Goomba drawn over by something
  had its box's top go up as it came out, read as a turn. Tried together,
  on the run-up change: a turn only once the moves against the course add
  up to 2 pixels; no samples taken while a box is cut by the screen's
  edge; a box that changed size measured by the side whose move is nearer
  the thing's speed. The traced tries lived longer, but over the bench
  79 deaths against 64, held out 24% of tries failing against 18%, 1-1
  and 5-1 13% against 7%; whole plays 12 of 64 against 11. Vision also
  split that Koopa into a fragment and its body, which tie as matches
  when the camera moves and both start new tracks; that was not changed.

## Learned again to choose by the level's end (2026-11-22 to 2026-11-25)

The outcome network now also predicts, for each choice, how the level ends
after it ([requirements.md](requirements.md), section 7): the chance the
flag is reached and the frames lost on the way (frames spent less progress
made at a steady 1.6 pixels a frame). It learns both by bootstrapping from
the states choices left Mario in, and the chooser takes the best chance of
the flag (within 2% of it), then the fewest frames lost. Learned from
nothing in three rounds (`scripts/learn_in_block_smb.sh ends_20261122`),
and a fourth (2026-11-26).

Two first versions failed in round 1 and were corrected before going on:

- Asked for the frames to the flag, the network gave about the same for
  every choice (how far the flag is cannot be seen on the screen), and
  the shortest choice, a wait, won: no exam level finished. Time became
  frames lost against the pace, and the choice after each one is picked
  by the network being trained and judged by its copy (the same network
  doing both had given nearly every choice a 98 to 99% chance of the
  flag).
- Asked for each choice's whole frames lost to the flag (some 500, guessed
  some 50 wrong), it could not tell a run ahead from a run back (they
  differ by a few tens), and Mario stepped back and forth until the time
  ran out: 36 and 30 of the 100 exam levels finished, against 71 and 74
  for the same network with the level's end blanked. Now a choice's own
  frames lost come from its own predicted frames and progress, and the
  network gives only those after it, as a part for the screen, the same
  for every choice, and a small part for each choice.

Round 1 was learned again on its own samples after each correction. None
of the rounds is kept:

| Round | Exam: fresh levels finished (of 200) | Skill scenes passed | Fresh Block SMB plays finished (of 800) | ... with the level's end blanked | Died | ... in a pit | ... by lava fireballs | ... by Hammer Bros and their hammers | Out of time |
|---|---|---|---|---|---|---|---|---|---|
| The kept network (2026-11-18) | 164 | | 675 | | 114 | 15 | 14 | 32 | 11 |
| 1 | 159 | 98.0% | 622 | | 157 | 36 | 14 | 36 | 21 |
| 2 | 155 | 98.4% | 632 | 633 | 139 | 39 | 14 | 24 | 29 |
| 3 | 171 | 98.7% | 667 | 647 | 118 | 28 | 13 | 23 | 15 |
| 4 | 157 | 96.9% | 632 | 650 | 129 | 21 | 21 | 24 | 39 |

Choosing by the level's end helps the third round: blanked, the same
network chooses by the fixed rules and finishes 20 fewer of the 800 plays,
with 146 deaths against 118. It made no difference in round 2. The third
round is 8 plays short of the kept network, within what two measures of
800 plays differ by chance (about 10), and kept from it by the rule (kept
only if not worse). It dies more in pits (28 against 15) and less by
Hammer Bros (23 against 32), and its fatal choices were given a small
chance of death (median 0.6%), as the kept network's were.

A fourth round (2026-11-26) is worse than the third on every measure but
deaths in pits: 632 of the 800 plays finished, and choosing by the level's
end now costs it 18 plays against the fixed rules (650), most of them run
out of time (39 against 3 blanked): Mario turns between choices again. Its
exam passes only 134 of the 200 springboard scenes (the third: 200).

### How close to the best chance of the flag a choice must be (2026-11-25)

The third round's deaths in pits were traced choice by choice in Block
SMB. A choice with a large chance of death is picked only once Mario is
already lost; the fatal choice comes a step before, and the network gave
it a chance of death of 1 to 4%, inside the 2% the chooser allows below
the best chance of the flag. How wide that allowance should be was
measured on 400 plays of other fresh levels (from seed 120000), the third
round's network unchanged:

| Allowance below the best chance of the flag | Finished (of 400) | Died | Out of time |
|---|---|---|---|
| none | 28 | 100 | 272 |
| 0.5% | 124 | 89 | 187 |
| 1% | 237 | 76 | 87 |
| 2% | 326 | 60 | 14 |
| 3% | 338 | 54 | 8 |
| 5% | 343 | 52 | 5 |
| 8% | 345 | 51 | 4 |
| 12% | 320 | 76 | 4 |

A narrower allowance is much worse: the predicted chances of the flag are
too unsure to rank choices that close, and Mario turns from one to another
until the time runs out. 3 to 8% did better there, but 5%, the middle,
finishes 648 of the 800 plays against 667 at 2% (141 deaths against 118, 39
in pits against 28). The allowance stays at 2%.

### How right the guesses of the level's end are (2026-11-27)

Every sixth decision of the third and fourth rounds' plays of 48 fresh
Block SMB levels (seeds from 130000, both ways of playing) was taken again
with each choice the network calls feasible, the same chooser playing on
from it to the level's end: 1,700 decisions and 56,772 choices played out
for the third round, 2,096 and 72,776 for the fourth. What the network
predicted for each choice, against what followed:

| | Third round | Fourth round |
|---|---|---|
| Chance of the flag, predicted on average | 95% | 95% |
| ... the flag reached | 81% | 76% |
| How well the chance of the flag tells a decision's finishing choices from the others (0.5: not at all, 1: always) | 0.53 | 0.53 |
| A choice's own frames lost: mean error | 5 | 5 |
| ... its differences from the decision's other choices, correlation with the true ones | 0.97 | 0.97 |
| Frames lost after the choice to the flag (choices that reached it): median | 445 | 614 |
| ... predicted | -349 | -191 |
| ... the differences from the decision's other choices, correlation with the true ones | 0.09 | 0.14 |
| In speed runs, frames lost by the chooser's pick beyond the best choice (median) | 208 | 364 |

A choice's own outcome is predicted well. How the level ends after it is
not: the chance of the flag does not tell a decision's choices apart, and
the frames lost after a choice are guessed some 800 frames too hopeful and
hardly agree with which choice truly loses fewer. Those frames are not
lost between choices (Mario waits for his next decision about 1% of a
play's frames). The guess is too hopeful because it is learned from
itself: the target is the best-looking next choice of some thirty, and the
best-looking of thirty uncertain guesses is too good. Each refresh of the
judging copy carries that error one choice further, over the 50 to 170
choices of a level. Choosing by the level's end therefore chooses among
choices of nearly equal true worth on guesses that mostly do not tell them
apart, and the turning back and forth that runs plays out of time follows.

### Eight choices played on after each choice (2026-11-28 to 2026-11-29)

To learn the level's end less from its own guesses, sampling now plays on
after each choice that leaves Mario alive, for eight more choices by the
same chooser, and keeps the frames those choices really lose and whether
they die or finish; only the rest of the level, from where they stop, is
the network's guess. One round was learned so from nothing
(`then8_20261128`, 26.8 hours: sampling took 24 of them, whole levels
alone 12) and is not kept. Its practice exam, on the same 200 fresh plays
as the first round before it:

| | Eight played on | First round before |
|---|---|---|
| Fresh plays finished (of 200) | 51 | 159 |
| ... died | 73 | 39 |
| ... out of time | 76 | 2 |
| Skill scenes passed | 91% | 98% |
| Frames lost to the level's end, guess against its own target on fresh plays: mean error | 421 (108 after the first 4,000 steps) | 38 |

The guess of the frames lost to the level's end ran away as it learned.
On the fresh plays its median is 2,034 frames below nothing; the most a
level can give back, run at Mario's top speed (2.5 pixels a frame
against the pace of 1.6) all the way to its flag, is some 560 frames at
the median level's 2,500 pixels and 840 at the longest twentieth's 3,700.
Where the eight choices played on reach the flag, so that the frames lost
are known, they lose 55 frames (median) and the network guesses 115 below
nothing. The first round before ran away the same way, less far (a median
of 362 below nothing). The cause is the one found above: the target is
the eight choices' real frames plus the best-looking next choice of some
thirty, and that best is too hopeful; nothing bounds how hopeful, so each
refresh of the judging copy adds to it. Playing on did not help because
the next choice is still picked as the best-looking one. Chosen by those
guesses, Mario dithers until the play runs out of time.

### Bootstrapped by the choice taken there, and why the guess runs away (2026-11-29 to 2026-12-01)

Sampling was made to record, where the eight choices played on stop, the
candidate the same chooser takes there, and training to read the guess
for that choice instead of the best-looking one (`taken_20261129`). Its
first round is no better (55 of 200 fresh plays finished in the practice
exam, 67 out of time; 83% of skill scenes) and its guess of the frames lost
to the level's end ran away as before, upward this time (error against its
own targets 155 after 4,000 steps, 557 at the end). The run was stopped
in its second round's sampling.

Taking the choice really made did help the chance of the flag: where the
choices played on settle it, the flag was reached 51% of the time and the
network guesses 59%, against 82% with the best-looking choice and 72% for
the first network that chose by the level's end (whose own choices
reached it 15% of the time there).

Why the frames lost run away, measured on the round's fresh plays (195,206
choices with the choice taken where the played-on ones stop known): the
target is the eight choices' real frames lost (77 on average) plus the
next choice's own, guessed (10), plus the guess after it (1,891); the
guess at the choice itself is 1,891 too. The network cannot tell how much
of the level is left: nothing it sees says how far Mario is into it
(every position it is given is measured from Mario), so the guess nine
choices on is about the guess here (correlation 0.78, the same mean). Each
refresh of the judging copy therefore adds the stretch's average frames
lost, some 86 frames, to every guess the play does not settle. (Written
here at first: "and nothing stops it". Corrected 2026-12-02, the sampled
choices counted: something does, far too late. Of the choices the frames
lost are learned from, 6.6% are settled by the play, the flag reached by
the choice or the eight after it, and 93.4% lean on the guess after them;
later frames count in full, so a refresh shrinks an error to 0.93 of
itself and no further, and the guesses settle only where the settled few
balance the stretches added: some 93 frames a stretch over 0.066, about
1,400 frames, and more where no flag is in sight. A whole level is 5 to
10 such stretches: from its very start no more than some 800 frames are
really lost. Two more things bend the guess: a death gives a chance of the
flag, none, but no frames lost, so the frames lost are held by the 2.7% of
choices that reach the flag alone; and of the choices left at a decision
56% are left out, the choice taken there being none of the candidates,
while those the play settles are all kept.) The
frames are counted against a pace (1.6 pixels a frame) so that the
average stretch costs nothing, but on these plays Mario makes 1.44 pixels
a frame, and the choices whose next choice is known are slower still. With
the best-looking choice the same happens downward, the best of thirty
guesses being some tens of frames too hopeful each time; from the very
next state alone the error per refresh is a single choice's (some 5
frames), slow enough to look settled in a run of 80 refreshes, which is
why the first network's guesses were some 800 frames off (above) and not
thousands.

What would give the guess a settling point near the truth: telling the network how far
Mario is into the level (so how much is left can be guessed: the random
levels' flags are 1,950 to 3,700 pixels from the start); counting later
frames for a little less the further ahead they are; or counting the
frames against the pace really made, learned as the network learns, so
that a stretch costs nothing on average.

### Later frames counted for less (2026-12-02)

The same round of outcomes (`taken_20261129`'s first) was learned again
from nothing with later frames lost counting for less: the guess read
where the eight choices played on stop is halved for every 240 frames they
took (`--half-life 240`); the eight choices' own frames lost count in
full, and the chance of the flag is learned as it was.

| | Later frames in full | Halved every 240 frames |
|---|---|---|
| Frames lost to the level's end, guess against its own target on fresh plays: mean error | 155 after 4,000 steps, 557 at the end | 74 after 4,000 steps, 77 at the end |
| The guess itself, at the decisions of 200 fresh plays (the middle one of a decision's choices, averaged) | 1,404 | 175 |
| Chance of death on fresh plays: deadly choices ranked above safe ones (1 is always, 0.5 is chance); mean error | 0.82; 0.066 | 0.86; 0.051 |
| Progress on fresh plays: mean error | 8.7 pixels | 7.6 pixels |
| Practice exam, chosen by the level's end: fresh plays finished of 200 (died, out of time) | 55 (78, 67) | 68 (68, 64) |
| The same network chosen by the priority rules, the same 200 plays | 148 (45, 7) | 158 (42, 0) |
| Skill scenes passed | 83% | 81% |

Counting later frames for less does what it was for. The guess of the
frames lost settles, within what a level can cost, and no longer grows as
the network learns. The network's other predictions are better for it
too: a target that ran into the thousands had taken most of the loss.

It does not make choosing by the level's end work: 68 of 200 against 55,
where the same network chosen by the priority rules finishes 158, about
what a first round does (159) and near the kept network's 164. The frames
lost hardly enter the choice: the chooser takes the best chance of the
flag first, and the fewest frames lost only among the choices within 2%
of it. And the guessed chance of the flag does not tell one decision's
choices apart, as found on 2026-11-27. Six of the plays chosen by the
level's end were logged, each decision with what was picked, what that
really led to and what the priority rules would have picked from the same
predictions (1,373 decisions, four of the six plays out of time):

- In 94% of the decisions the pick is not the priority rules' pick. Its
  chance of the flag is guessed 12 points higher (0.48 against 0.36), and
  it is a small move: 9 pixels of progress predicted against 51 for the
  rules' pick, 3 pixels really made. Three in ten of the landings and
  runs picked go backward, and a quarter of all picks cannot be carried
  out at all.
- At one spot the guesses swing from one decision to the next: over
  thirty decisions within 160 pixels, the picked choice's chance of the
  flag runs from 0.15 to 0.80. The best of some thirty such guesses is
  mostly the luckiest, not the best move.
- So Mario moves about one place until the play's time is out; one play
  made 50,615 decisions.

What is wrong with choosing by the level's end is therefore the chance of
the flag, which the discount leaves as it was, not the frames lost. By
the plan of 2026-12-02 ([requirements.md](requirements.md), section 9)
this waits: played by each choice's real outcome the priority rules pass
every level tried (below), so each choice's own outcome, predicted
better, comes first. `--half-life` stays in training, off unless asked
for.

## The chooser's settings searched in Block SMB (2026-12-01 to 2026-12-02)

The first of the hand-written parts set from Block SMB alone
([requirements.md](requirements.md), section 9). The kept network
(`outcome_sided_20261117.pt`) chooses by the priority rules, whose
settings had been set by hand: how small a chance of death counts as safe
(5%), how much riskier than the safest choice is still allowed when none
is that safe (2 points), the fewest frames a choice's progress is divided
by (8), the waits at one spot after which waiting there counts as tried
(4), the size of a spot (8 pixels), how far past his furthest Mario must
get for what was tried to be forgotten (16 pixels), and in points runs
what a point is worth (0.2 of a pixel a frame). Each was tried at several
values, the others as they were, on 2,000 plays of fresh Block SMB levels
(seeds 120000 to 120999, both ways of playing; the usual settings finish
1,598), then from the best on 4,000 (seeds to 121999):

| Setting (as it was) | Values tried | Finished, best against as it was |
|---|---|---|
| Safe (5%) | 1% to 30% | 2% or less: 1,630 against 1,598 (then the rule is "within the allowance of the safest"); 10% and over: 1,568 to 1,585 |
| Allowance over the safest (2 points), with safe at 0 | 0 to 5 points | none: 186 of 4,000 (Mario waits, the safest, until his time is out); half a point: 3,130; 1: 3,220; **2: 3,265**; 3: 3,217; 5: 3,197 |
| Fewest frames (8) | 1 to 64 | no clear difference (3,233 to 3,283 of 4,000; fewer frames are faster with more, slower with fewer) |
| Waits at a spot (4) | 1 to 16 | no clear difference (3,271 and 3,275 of 4,000 for 1 and 2) |
| Spot (8 pixels) | 4 to 32 | no clear difference (32: 1,579 of 2,000) |
| New ground (16 pixels) | 8 to 128 | no difference |
| A point's worth (0.2) | 0 to 3.2 | more points the more it is worth (9 a points run at 0, 36 at 0.2, 45 at 3.2), and fewer finished from 0.8 on (3,155 of 4,000 at 3.2) |

The one change that looked better, safe at nothing (the safest choices
within 2 points), is no better on the 800 plays by which a network is
kept: 669 finished against 675 (59 plays gained, 65 lost: within the
noise of some 11), and speed runs some 200 frames slower. The settings
stay as they are, now found by search in Block SMB: none tried does
better. A point stays worth 0.2: worth more, it costs plays finished, and
progress comes before points in the priorities.

## The controller's and planner's settings, and the list of candidates, searched in Block SMB (2026-12-02)

The next of the hand-written parts. Settings that are judgement, not
measurements of the game, were searched in the same way as the chooser's:
each tried a step either side of its value, the others as they were, on
the same 2,000 plays (seeds 120000 to 120999; the usual settings finish
1,598), with the kept network unchanged. They were (in brackets, the
setting's value):

- **The controller:** how often a jump is planned again before takeoff
  (every 4 frames), how near its mark a run ends (2 pixels), how many
  frames Mario must stand for a jump to count as landed (2), how close a
  coming enemy ends a wait (24 pixels), how far before a pit a run stops
  (4 pixels), how near Mario's level an enemy ahead must be to end a run
  (24 pixels).
- **The planner:** how far ahead in frames a jump is played out (96), how
  far inside a thing's ends a landing is kept (8 pixels; 3 on a narrow
  one), how much of Mario's feet must be on the solid (4 pixels), how much
  floor must still be ahead of him for a jump to start (4 pixels), how far
  back a plan must still work to be preferred (3 pixels), how much a stomp
  must overlap the enemy (4 pixels) and how far clear of it a pass lands
  (4 pixels).
- **The list of candidates:** how far ahead and behind Mario a surface is
  a landing candidate (176 and 64 pixels), at most how many surfaces,
  enemies and blocks to bump are candidates (8, 4, 4), how high a block
  may be bumped (96 pixels).

| | Finished of 2,000 (usual: 1,598) |
|---|---|
| Planned again every frame, every 2 | 1,433, 1,569 |
| Landed after 4 frames standing | 1,489 |
| A jump started only with 8 pixels of floor still ahead | 1,503 |
| Jumps played out 72 frames | 1,564 |
| Landings kept 4 or 12 pixels inside a thing's ends | 1,574, 1,566 |
| At most 4 surfaces as candidates | 1,422 (167 out of time: no landing on the way on is offered) |
| Surfaces looked for only 128 pixels ahead | 1,567 |
| Every other value tried | 1,581 to 1,616 |

The settings that only matter for what vision gets wrong (how a floor
hidden behind an enemy is told, how far a landing may sink into what
vision drew, how long a plan may overrun) made no difference in Block SMB,
where the state is exact: they are seeing's, to be set with seeing's data.

The values that did best were played again on 2,000 other plays (seeds
121000 to 121999; usual: 1,601), and those that held on the 800 plays by
which a network is kept (usual: 675):

| Change | Seeds 120000 on | Seeds 121000 on | The 800 plays |
|---|---|---|---|
| Landed after 1 frame standing | +16 | +24 | 650 |
| A run ends 4 pixels from its mark | +18 | +17 | 663 |
| Both | | | 672 |
| All five that did best, together (the two above, 2 pixels of feet on the solid, a wait ended 32 pixels from an enemy, a run stopped 2 pixels before a pit) | | −13 | |
| Surfaces looked for only 32 pixels behind | +12 | +13 | 663 |
| At most 12 surfaces as candidates | +12 | −1 | 661 |

None is better on the 800 plays: the gains of some 20 in 2,000 were
chance (two sets of plays differ by about as much). The settings stay as
they are, now searched in Block SMB: none tried does better. Fewer
candidates, or a nearer horizon, are clearly worse; more make no
difference. One thing holds this search back: the network learned with
these settings, so its predictions are of what they lead to, and any
other value is judged by a network that did not learn it.

## Played by each choice's real outcome (2026-12-02)

What holds the agent at some 84% of fresh Block SMB levels: what the
outcome network predicts, the choices it may pick from, or picking one
choice at a time with no look ahead? Block SMB can save its state and go
back, so the agent was played with nothing predicted: at each decision
every candidate is played out from the saved state, as sampling does, and
the chooser's priorities pick by what each really led to (death in it or
right after, not carried out, stuck, progress, frames, points). The
choices, the priorities and the controller are unchanged: it is the agent
with a perfect outcome network.

| The first 200 of the 800 plays (seeds 100000 to 100099) | Finished | Died | Out of time |
|---|---|---|---|
| By each choice's real outcome | 200 | 0 | 0 |
| The kept network | 164 | 33 | 3 |

It is faster as well: where both finish, a speed run takes 1,494 frames
against 1,686 (and gathers fewer points in a points run, 23 against 44).
So the candidates, the priorities, the controller and one choice at a
time are enough to pass these levels: what is lacking is in the network's
predictions. Neither a wider menu of choices nor looking further ahead is
needed to live through them.

The network's 36 lost plays were played again with each candidate's real
outcome beside its prediction (200,958 candidates at their decisions,
54,601 that could be carried out, 3.9% of those deadly):

- **At the last decision of the 33 deaths**, in 15 the network picked a
  deadly choice it gave less than the 5% that counts as safe (a choice
  that really was safe was open in 11 of them); in 18 nothing open was
  safe any more and the network knew it: the mistake was made before.
- **The deadly choices it calls safe are mostly given a small chance, not
  none**: of those 15, 8 were given 2% to 5%. In these plays the
  candidates given under 1% are deadly 1.3% of the time, those given 1%
  to 5%, 9%: among choices the priorities treat alike, as safe, some are
  seven times as deadly as others.
- **It misses deadly landings and passes most**: of the deadly ones, 71%
  of landings and 69% of passes are given under 5%, against 30% of runs
  and 7% of waits.

(Which earlier choice doomed the 18 is not told by the outcomes alone:
"deadly" there includes dead soon after if nothing is done, and Mario
often lived on for many choices after one so marked.)

### Where each lost play was lost (2026-12-02 to 2026-12-03)

At the last decision of 18 of the 33 deaths nothing safe was open any
more. Which earlier pick lost them? Each death was played again with the
network picking up to a decision and each choice's real outcome picking
from there on, that decision walked back from the last one until the play
lived: the network's pick at the first decision from which the real
outcomes save the play is the one that lost it.

- **It is the move being made or just made, not a chain of earlier
  choices.** In 31 of the 33 the losing pick came 7 to 93 frames before
  the death (median 40: two thirds of a second), in one 222 frames; one
  (a Spiny thrown by Lakitu, Mario held within a pixel of the place for
  104 frames) was lost earlier than was walked back. Counted
  in decisions it looks further (up to 30 back) only because a choice
  refused as it starts is answered at once in the same frame.
- **The losing picks** (of the first 30): 15 landings, 7 passes, 4 runs,
  2 bumps of a block, 2 waits; of the 24 jumps 19 were the bold variant.
  The move itself ended in a death in 11 and in a landing in 17, Mario
  dying right after.
- **The network had rated them safe, most of them only just**: death under
  1% in 8, 1% to 5% in 20, over 5% in 2. A choice that really was safe and
  left a way on was open in 27 of the 30.
- What killed, over the 33: lava fireballs 5, Spinies 5, Koopas 4, hammers
  4, Hammer Bros 4, fire bars 3, Bullet Bills 2, Piranha Plants 2, and one
  each of Lakitu, a pit, Bowser's flame and a Cheep Cheep.

### What the deadly choices it calls safe have in common (2026-12-03)

The kept network then played 200 fresh plays it had not been measured on
(seeds 140000 to 140099, both ways of playing), every candidate at every
decision played out from the saved state beside its prediction, with what
killed and whether that thing was in the state the network read. One level
(140093) is set aside: Mario goes back and forth there to the time limit.
Of the other 198 plays 155 finish, 42 die, 1 runs out of time: 409,526
candidates that could be carried out at 14,474 decisions, 9,126 of them
picked.

**The same picture as the trace, on other levels.** Walking each of the 42
deaths back over the picks labelled deadly, the first comes 14 to 128
frames before the death (median 37). The network gave it under 1% in 13,
1% to 5% in 24, over 5% in 5. They are 17 landings, 11 runs, 7 passes, 4
waits and 3 stomps; of the 27 jumps 22 are bold. A safe choice with a way
on was open in 37, and the network rated one so in 33.

**The network's chance of death is about right; the line lets through
what kills.** Counting the picks deaths begin with:

| The network gave the pick | Picks | Deaths that begin there | |
|---|---|---|---|
| under 1% | 7,588 | 13 | 0.17% |
| 1% to 5% | 1,454 | 24 | 1.7% |
| over 5% | 84 | 5 | 6% |

A level takes some 46 picks, 7 of them given 1% to 5%: at 1.7% each those
7 cost about 12 levels in 100, the 38 given less 7 and the few given more
2, which is what is lost (42 of 198). A sixth of the picks start more than half of the
deaths. The chooser treats everything under 5% (or within 2 points of the
safest) alike and takes the fastest, which is the bold variant: bold
landings are 1,665 of the picks and labelled deadly 2.4% of the time,
usual ones 1,067 and 0.6%. A stricter line alone did not help when
searched ([above](#the-choosers-settings-searched-in-block-smb-2026-12-01-to-2026-12-02)):
within the 1% to 5% the network does not say which choice is the one in
sixty that kills.

**What it rates safe most, by what kills** (deaths in the move, share
given under 5%): hitting Lakitu himself 95% (89% under 1%), a Bullet Bill
not yet fired 91%, a Cheep Cheep not yet leapt 91%, a Spiny 88%, a lava
fireball 82%, a hammer in the air 79%; against a Koopa 39%, Bowser 38%, a
Hammer Bro's body 24%, a pit 14%, a fire bar 14%. By where the killer was
when the choice was made: in the state the network read, 43% given under
5%; in the level but not yet in sight, 83%; not yet there (not fired, not
thrown, not leapt), 75%. Of the 42 deaths' first deadly picks the killer
was in sight in 15, a pit in 15, out of sight in 9 and not yet there in 3.

**By care**: of jumps at one thing whose variants differ, the bold one is
deadly in 61% of cases, the usual in 25%, the careful in 6% (by the
label: in the move or right after), and the network ranks a deadly variant
above a safe one 85% of the time.

**Two of the labels the network learns from say too much.** "Dies right
after the move" and "stuck" are decided by trying a handful of moves from
where the choice leaves Mario (a long run, a landing on each of the next
surfaces, a pass and a stomp of the nearest enemy, a brake back), not the
whole menu the agent then picks from:

- Of 94 picks labelled "dies right after", Mario died within two seconds
  after 35 and lived on after 59: at the next decision three or more
  choices that really were safe were open in every one of the 59 (five or
  more in 55). The network gave those 59 3.3% on average. They are most of
  what makes 1% to 5% look deadlier by the label (4.8%) than it is (1.7%).
- Of 1,581 picks labelled "stuck" (17% of the picks), Mario was 16 pixels
  or more further on three seconds later after 62% (102 pixels on, median;
  273 after picks not so labelled). The network gives "stuck" under a half
  for about half of the candidates labelled so.

Played by the real outcomes these labels still pass every level, erring
on the careful side; as what the network learns from they are a haze over
landings near edges and enemies, just where it has to tell choices apart.

### Which of its predictions cost the plays (2026-12-03)

The network predicts seven things of each choice. The first 200 plays
(seeds 100000 to 100099) were played again with some of them replaced by
the choice's real outcome and the rest left the network's, the chooser
unchanged. To keep plays that go back and forth from taking hours, a play
is given up once Mario has got no further for 900 frames: by that rule
the network alone finishes 156 (164 played to the time limit) and every
prediction real 196 (200).

| The real outcome in place of the network's | Finished | Died | Got no further |
|---|---|---|---|
| Nothing (the network alone) | 156 | 32 | 12 |
| Whether the choice can be carried out | 152 | 41 | 7 |
| The chance of death | 181 | 8 | 11 |
| Stuck (the label counts a death as stuck) | 181 | 5 | 14 |
| Death and stuck | 178 | 6 | 16 |
| Death, stuck and whether it can be carried out | 194 | 0 | 6 |
| Everything but the chance of death | 191 | 1 | 8 |
| Everything, a death counted only in the move itself | 195 | 1 | 4 |
| Everything | 196 | 0 | 4 |

- **Three predictions are the whole gap**: with the chance of death,
  stuck and whether the choice can be carried out real, 194 finish of the
  196 that everything real finishes. The amounts the network predicts
  (progress, frames, points, whether the level is finished) cost two
  plays: they need no work.
- **The chance of death is the larger part**: real, it turns 29 of the 32
  deaths into finished plays (181).
- **Whether a choice can be carried out is the rest, and shows only once
  death is right**: 178 to 194, the plays that got no further. Alone it
  makes things worse (152). On the 198 plays above, 37% of the network's
  picks cannot be carried out (52% of its landings): the network gives
  under a half to 19% of the candidates that cannot, and of those it gives
  5% to 50%, half cannot. The agent answers a refused choice with the next
  in the same frame, so most of this costs nothing, until the choices it
  can carry out are few.
- **A death right after the move need not be counted as the choice's**:
  with it left out of the chance of death (stuck still holds it) 195
  finish against 196.

### Two labels decided with the whole menu, and the learning sent where the network is wrong (2026-12-03)

Two changes for the network learned next, both from what is above.

**What follows a choice is tried with every candidate Mario could take
there.** Whether a choice "dies right after" (Mario dies standing where it
left him, and nothing he could do there saves him) and whether it leaves
him "stuck" (nothing he could do there is safe and gets him 16 pixels on)
were decided by trying a handful of moves from where it left him: a long
run, a landing on each of the next three surfaces, a pass and a stomp of
the nearest enemy, a brake back. They are now decided by those first,
which settle most cases at once, then by every candidate the chooser could
take there. On 61 of the fresh plays above, replayed with each candidate's
outcome labelled both ways (the plays are the same; only the labels
differ):

| | The handful | The whole menu |
|---|---|---|
| Candidates labelled "dies right after" | 0.99% | 0.46% |
| Picks so labelled: Mario died within 2 seconds | 12 of 25 | 11 of 11 |
| Candidates labelled stuck, Mario alive | 15.0% | 8.6% |
| Picks so labelled: 16 pixels or more on 3 seconds later | 93% (median 262) | 80% (median 120) |

"Stuck" is about the next choice alone: where Mario must wait before a
jump gets him on, the choice that left him there is stuck, though two
choices later he is past.

The new labels are still a target worth learning: played by each choice's
real outcome under them, with the priorities and the controller
unchanged, the first 200 plays all finish, as under the old labels, and
faster (a speed run takes 1,271 frames, median, against 1,423; a points
run gathers 25.6 points against 23.1).

Trying the whole menu costs nothing more: what follows two candidates that
leave the world exactly alike (refused before it moved, as more than half
are, or a run stopped at the same wall) is found once, by a key of the
whole saved world and the controller that would go on from it. The two
slowest levels of a sampling test (the same states and candidates as
before) take 270 and 457 seconds against 500 and 880 with the handful.

**Half of each training batch is drawn by how far off the network is.**
Every candidate of every sampled state was drawn alike, though most are
long since learned. Now half of each batch is drawn by how far off the
network last was on each choice's chances (death, carried out, finished,
stuck), and each choice is weighed by the inverse of its chance of being
drawn, so that what is learned is the same, with more of the learning
where the network is wrong (as on the candidates it gave 5% to 50% of not
being carried out, half of which could not be). Trained 4,000 steps on the
kept network's data, it takes the same time (655 seconds against 656) and
ranks deaths a little better on fresh levels (0.920 against 0.912), the
rest within 0.006.

### Learned again with them (2026-12-03 to 2026-12-04)

The network learned again from nothing with both changes
(`scripts/learn_in_block_smb.sh labels_20261203`, three rounds, 25.8
hours). None of its rounds is kept. The kept network was played again on
the same 800 plays with the same code, and still finishes 675:

| Round | Exam: fresh levels finished (of 200) | Fresh Block SMB plays finished (of 800) | Gained, lost against the kept | ... died in a pit | ... by Koopas | ... by lava fireballs |
|---|---|---|---|---|---|---|
| The kept network (2026-11-18) | 164 | 675 | | 15 | 8 | 14 |
| 1 | 157 | 609 | 71, 137 | 45 | 28 | 15 |
| 2 | 155 | 630 | 74, 119 | 44 | 21 | 11 |
| 3 | 170 | 643 | 83, 115 | 38 | 17 | 17 |

The third round's exam (the first 200 of the 800) is the best any network
has had, but over all 800 it loses 115 plays the kept network finishes and
gains 83. It dies more often in a choice it called safe: 87 of its 146
deaths came in a choice it gave under 5% chance of death, against 59 of
the kept network's 114. Pits make most of the difference (38 against 15),
among them 11 lost plays where Mario falls into the pit 21 to 69 frames
into a wait, 5 of them given under 5%. **The deaths in a wait, traced.** The 11 are 8 situations (three
levels die alike in both modes). At each, every candidate was played out
from the saved world beside what the network gave it. In all 8 the move
before (a bold landing in 5, a bold pass, a careful run that dropped down
a step, a landing refused at once) left Mario running at 1.4 to 2.5
pixels a frame on the last few pixels of a ledge, with a pit beyond. The
wait brakes, pressing against his motion, but only while he is faster
than 11/16 of a pixel a frame (slower, the game turns him round); then it
lets go, and he slides over.

| At the wait | Situations |
|---|---|
| Nothing open survives: the move before was deadly (given 0.000 and 0.025) | 2 |
| The wait given 1.6% to 4.1% and deadly; a run back or a jump on survives | 3 |
| The wait given 30% to 100%; what survives was called deadly (70% to 98%) or not to be carried out (80% to 100%: runs that stop at once for the edge, bumps of a block) | 3 |

In one of the second kind Mario dropped down a step during the wait.
The wait braked on the ground only, so he flew 13 frames at full speed
and landed too fast to stop before the pit. A run back from the same
moment presses against him in the air as well, and lives. The rule for
picking also favours the
wait: the slide toward the edge counts as progress, so among the choices
called safe the wait that slides furthest brings the most progress a
frame. The kept network dies in a pit in a wait 6 times in the 800 plays,
round 3 11 times. Its pit deaths in runs are traced below.

**The wait brakes in the air, and holds on at an edge** (2026-12-04).
A wait now presses against Mario's motion in the air as on the ground,
while he is faster than 11/16 of a pixel a frame. On the ground, slower
than that, it holds the button on (the game turns him round) if let go
he would slide over a pit. The play traced above is now finished. The
other seven situations still die in the pit. In two, nothing open
lives: the move before was deadly. In the other five what lives is a jump
on, a bump of a block, or a run that stops at once for the edge, and the
network called it deadly or impossible, or called the wait safe. Those
are the network's mistakes. On the 800 plays:

| | Before | Now |
|---|---|---|
| The kept network | 675 | 679 (17 gained, 13 lost) |
| Round 3 | 643 | 645 |
| The kept network's pit deaths in a wait | 6 | 8 |

Kept as not worse, and as what a wait should do. It does not reduce
these deaths.

On the fresh levels it was checked on after its last
training, it ranks deaths among all choices about as well as the kept
network did at the same point (0.84 against 0.86, on the new labels and
the old: not the same question), less well among passes of an enemy (0.72
against 0.77) and bumps of a block (0.82 against 0.91).

### The pit deaths in runs, and the springboards, traced (2026-12-04)

Every pit death of both networks in the 800 plays (17 of the kept
network's, 40 of round 3's, with the wait braking in the air) was played
again. At the decision before the fall, and back from it one decision at
a time until one where something lived, every candidate was played out
from the saved world beside what the network gave it. Mario fell during a
run in 7 of the kept network's and 23 of round 3's:

| Round 3's pit deaths in a run, at the last decision where something lived | Plays |
|---|---|
| The run itself takes Mario into the pit; the network gave it under 5% (most 0.000) | 8 |
| An earlier choice (a bold landing, a run, a wait) leaves him where nothing lives, given under 5% (one 10%) | 8 |
| What lives was called deadly or not to be carried out, and a wait the network gave 100% was chosen | 4 |
| Nothing lives in the 8 decisions before | 2 |
| A springboard throw | 1 |

The kept network's 7: the run itself 3, a run before 2, a wait given
100% 1, a springboard 1.

**A run's edge took a floor below for one at Mario's feet.** A run stops
where Mario can still stop short of a pit (pit_ahead). It walked along
every solid under his path whatever its height, so a floor below counted
as one he ran on. A lower floor was asked whether he comes down over it,
carried on at his speed, only when it began beyond a gap. Of three runs
followed frame by frame, two died of it: off a row of bricks at full
speed Mario flew past the end of the floor 64 pixels under them, and a
run went for a lift down below the screen. (In the third, off a lift,
Mario met a brick's side in the air, which the edge does not foresee.) Now only solids at his feet or
above hold him as he runs; off an edge, a lower one holds him only if he
comes down over it with his top still above the screen's bottom (Block
SMB's death line), and, beyond a gap, only if it begins before where he
would stop with the margin kept from an edge. (Without that last part, a
first try let runs stop on the last pixels of a short lift, lower ground
beyond: on the 800 plays, 683 finished and 19 pit deaths.) Checked
against Block SMB released at every speed and place over three floors
under a ledge and one below the screen: every release that kills him is
a pit to the run. On the 800 plays:

| | Before | Now |
|---|---|---|
| The kept network | 679 | 692 (31 gained, 18 lost) |
| The kept network, the first 200 | 164 | 169 |
| The kept network's pit deaths | 17 | 12 |
| Round 3 | 645 | 643 (28 gained, 30 lost) |
| Round 3's pit deaths | 40 | 41 |

Kept. Most of round 3's new pit deaths are plays gone another way: its
runs count on a moving lift where it is now, and it has gone on when
Mario gets there, as before.

**The springboard throws.** Six of the 57 pit deaths come from a
springboard's throw (kept 2, round 3 4). A throw keeps Mario in the air
about 100 frames, and choices are made only standing, so once thrown
nothing steers him to a landing. Three ways in:

- A wait on a springboard (kept, round 3, one each). A wait there is
  allowed only if the throw comes down clear (_thrown_clear), foreseen
  braked until the throw and released after; but the wait now brakes in
  the air too, while he is faster than 11/16 of a pixel a frame, so he
  leaves slower than foreseen (10/16 against about 14/16) and comes down
  0 to 10 pixels short of the next floor. Both deaths are new since the
  wait braked in the air. Fixed (2026-12-05): the throw is now foreseen
  braked as the wait brakes it, through the whole wait: until the throw,
  standing on the springboard, while he is that fast or would slide over
  a pit released (pit_ahead); thrown, while he is that fast. Dropped onto
  a springboard at three speeds with the next floor at 18 distances
  beyond a pit, and the wait played in Block SMB whatever the verdict, it
  is refused exactly where it kills him (before, at speed 24 a wait was
  allowed into the pit). On the 800 plays only the two plays change: the
  kept network finishes 693 (100054 gained, 11 pit deaths), round 3 644
  (one gained), none lost.
- Every jump refused on the springboard (round 3, two). The plans tried
  there press nothing or back at most 32 frames after the throw, then
  toward the goal; a landing near needs pressing back most of the flight.
  Up to 8 choices a frame are refused through the whole squash, and he is
  thrown with nothing pressed (in one, 250 pixels at full speed into a
  pit). Tried and not kept (2026-12-05), two ways:
  - Pressing nothing or back for up to 128 frames after the throw, every
    8 and 16 frames through the whole flight. Thrown at speed 32 or 40
    with a floor 8 to 40 pixels beyond a pit, every jump was refused
    before; now each lands on it. Round 3 finishes 645 of the 800 plays
    against 644 (the play above gained), but the kept network finishes
    692 against 693. Held that long, the back press turns Mario round:
    in one play he went from full speed right to full speed left and
    landed behind the springboard, a plan the planner took because the
    goal only asked to get past something.
  - The same, with back pressed only until Mario stops, then nothing
    until he steers toward the goal. Every back-pressing plan, played in
    Block SMB at full speed, now stops him without turning him round. Round
    3 finishes 645, the kept network 690: it gains one play and loses four.
    In the two lost plays traced, the play splits at a springboard and
    Mario lands where the plan said; he dies much later, to a flame and
    to Lakitu.
  Both only move plays around. Each changed play splits at one springboard,
  and what kills Mario comes later in the level.
- A run started on a springboard (both networks, the same play): it
  presses on toward its place behind Mario through the throw, and he
  comes down in the pit between. With the run's corrected edge it now
  stops at once there, a jump is chosen, and both networks finish the
  play.

### Round 3's pit deaths traced again (2026-12-06)

Round 3's 40 pit deaths in the 800 plays (with the springboard wait
foreseen braked, 2026-12-05) were played again: at the decision before
the fall, and back from it one decision at a time until one where
something lived (at most 8), every candidate was played out from the
saved world beside what the network gave it; six were followed frame by
frame. Every replay died as the play had. Mario was on the ground at
every one of those last decisions, and what was chosen there:

| The choice before the fall | Deaths |
|---|---|
| A run back, against the way Mario slides (most at 19 to 40 sixteenths of a pixel a frame) | 20 |
| A wait (at 24 to 38) | 10 |
| A run on, the way he moves | 5 |
| A jump refused, and he slid on with nothing pressed | 5 |

**Where a jump lived (13).** Landed at speed near an edge, a run back or
a wait slid him over it. A run looked for a pit only the way it runs,
while braking he slid the other way first (in one, landed at 38 with 26
pixels of floor left, the run back took 33 to stop him); a wait braked
without asking whether that stops him. In 8 of the 13 the network gave
the fatal choice 25% to 100% and took it all the same: it gave the jumps
that lived 60% to 90% not to be carried out. Asked while he still slid
the other way, a run back also took his slide for one its own way and
could end at once at a pit behind it, pressing him toward the one he slid
to.

**On a springboard (one play, both modes).** Moving away from a pit, a
run toward it stopped at once for the edge, pressing away from the pit;
chosen again each frame until the throw, it sped him up the other way and
threw him into a pit there. The sampled outcome called the run alive (it
ended before the throw); a jump back onto the springboard lived.

**Where nothing lived (27).** The cause is earlier: 13 times a landing
or a run the network gave under 5%, most of them bold landings at full
speed with too little floor left to stop or to jump again (the planner
asks a landing to be firm, not to leave room to stop); 4 times nothing
lived in the 8 decisions before; the rest refused jumps, runs on and
choices the network knew were deadly while it gave every way out death or
not to be carried out. One slow run (100158) went off a cannon onto a
block one tile wide before a pit and fell into the pit beyond (followed
below).

**Fixed: a run on a springboard that would stop at once for an edge is
refused** (_stops_on_spring), and the next choice is taken in the same
frame. On the 800 plays:

| | Before | Now |
|---|---|---|
| The kept network | 693 | 694 (one gained, none lost) |
| The kept network's pit deaths | 11 | 11 |
| Round 3 | 644 | 649 (five gained, none lost) |
| Round 3's pit deaths | 40 | 38 |

**Tried and not kept: a run back or a wait refused where braking cannot
stop Mario short of a pit** the way he slides (braked a frame at a time
until he stops, then the run's edge asked), with the run's edge asked
only once he moves its way. Each part measured on the kept network alone
(with the springboard refusal, the three together):

| | The kept network | Round 3 |
|---|---|---|
| Before | 693 | 644 (40 pit deaths) |
| All three | 680 (9 gained, 22 lost) | 651 (32 pit deaths) |
| The run back and wait refused | 687 (7 gained, 13 lost) | |
| The run's edge only once he moves its way | 683 (1 gained, 11 lost) | |
| The springboard run refused (kept) | 694 (1 gained, none lost) | 649 |
| The run back and wait refused only where all of him would go past the edge, with the springboard run refused | 690 (5 gained, 8 lost) | 658 (32 pit deaths) |

On a ledge in Block SMB at four speeds and twelve places, the refusal
caught every run back and wait that took him over; asked with the margin
a run keeps from an edge it also refused seven of eleven that lived, asked
only where all of him would go past the edge, two. Round 3, whose pit
deaths these were, gains 9 plays with that last form over the
springboard refusal alone (658 against 649); the kept network finishes
690, against 694 with the springboard refusal alone and 693 before, and so
it is not kept.

**Tried and not kept: landings that leave room to stop preferred.** The
planner was given Mario's speed as he lands, and asked of each landing
whether, released there, he stops short of a pit (the run's edge). Among
the plans meeting a jump's goal it preferred one that does, after one that
lands where planned and firmly, before the one with the most margin; where
none does, it planned as before. Every plan presses toward the goal to the
landing, so the landing's place is all it can change: on a platform 96
pixels wide beyond a pit, a pit beyond it, it lands him nearer its start
and he stops on it; on one 64 wide no landing leaves room. On the 800
plays, with the springboard refusal:

| | The kept network | Round 3 |
|---|---|---|
| Before | 694 (11 pit deaths) | 649 (38 pit deaths) |
| On the jump's plan | 672 (47 gained, 69 lost; 13 pit deaths) | 647 (26 pit deaths) |
| On the jump's plan and its corrections in the air | 639 (49 gained, 104 lost; 19 pit deaths) | 644 (18 pit deaths) |

Round 3 dies in pits less (26 and 18 against 38) and as often in all;
the kept network, which learned on the landings the planner made before,
finishes fewer plays with either.

**The slow run off a cannon (100158), followed.** Mario stood on a
cannon one tile wide, a block one tile wide and a step lower beyond it,
then a pit. A run on was right that, released, he would stop on the
block, and went on pressing as he dropped onto it: a run asks for an edge
only on the ground. On the way down he stomped a Bullet Bill the cannon
had just fired, and pressed on through the bounce he flew over the block
into the pit. Steered in the air, he lands on the block; the play then
dies at the same place in a jump onto the block from the cannon: a Bill
fired after takeoff, braking for 32 frames or more still stomped it and
came down on the block, but only in the frame it came into sight, between
two of the jump's checks of its flight (every 4 frames); from the next,
with the care's berth, every way down was a hit.

**Tried and not kept: a run steered in the air, and a jump's flight
checked the frame an enemy comes into sight.** In the air a run played
his fall on pressed on; where that falls, it let go, or else braked, where
that came down (first: anything but a fall; then: only a clear landing).
With both, 100158 finishes. On the 800 plays, with the springboard
refusal:

| | The kept network | Round 3 |
|---|---|---|
| Before | 694 (11 pit deaths) | 649 (38 pit deaths) |
| The run steered in the air (anything but a fall) | 690 (3 gained, 7 lost) | 655 (30 pit deaths) |
| The same, with the flight checked when an enemy comes into sight | 683 (15 gained, 26 lost) | 662 (23 pit deaths) |
| The run steered in the air (only a clear landing) | 688 (3 gained, 9 lost; 13 pit deaths) | 655 (30 pit deaths) |
| The same, with the flight checked when an enemy comes into sight | 681 (15 gained, 28 lost; 13 pit deaths) | 662 (23 pit deaths) |

The kept network's lost plays were steered hundreds of frames before
they died (one in a run the network gave 98% to die, a different play by
then). As with the refusals and the landings with room above, round 3
dies in pits less and finishes more, and the kept network finishes fewer.

### Learned again with all three (2026-12-06 to 2026-12-07)

Each of the three changes above helps round 3 and costs the kept
network, which learned on the controller and planner as they were. Whether
they help a network that learns with them was to be asked by learning one
from nothing with all three (`fixes3_20261206`, by the fixed priorities, as
`labels_20261203` was), in these forms:

- a run back, or a wait, that braking cannot stop short of a pit is
  refused, and a run's edge is asked only once Mario moves its way (the
  form asked with the margin a run keeps from an edge; the form asked only
  where all of him would go past the edge left the run's edge pressing him
  toward the pit he slid to). It is not asked on a springboard, where the
  throw is foreseen apart;
- landings that leave room to stop are preferred, on the jump's plan and
  its corrections in the air;
- a run in the air lets go, or else brakes, where pressed on he falls and
  that lands him clear, and a jump's flight is checked also the frame an
  enemy comes into sight.

The three together, played by the networks that learned without them, on
the 800 plays:

| | The kept network | Round 3 |
|---|---|---|
| Before | 694 (170 of the first 200; 11 pit deaths) | 649 (175; 38 pit deaths) |
| With all three | 643 (156; 55 gained, 106 lost; 23 pit deaths) | 655 (154; 93 gained, 87 lost; 11 pit deaths) |

Round 3's pit deaths fall from 38 to 11, but it dies more often by fire
bars (17 against 8) and Hammer Bros (19 against 14), and finishes 6 plays
more. The kept network dies 139 times against 95: more often in pits (23
against 11), by Bowser (9 against 2), Koopas (12 against 7), lava
fireballs and hammers (18 each against 14), less often by Bullet Bills (4
against 11).

That learning was stopped on 2026-12-07, at the owner's word, after 17
hours and 43 minutes, still sampling its first round (its random levels
sampled, its skill scenes not all): no round was trained, so there is no
network learned with the three to judge. The three are not in the code;
the kept network, with the controller and planner as they were, stays.

### Continuous risk chooser tried and not kept (2026-12-07)

Because choices the kept network rates 1% to 5% chance of death kill ten times
as often as those under 1% (1.7% against 0.17%, above), yet the chooser treats
everything under `SAFE = 5%` alike and takes the fastest move, continuous
risk-penalized scoring was tested on the kept network unchanged (no
retraining).

Two forms were tested in `framework/chooser.py`'s priority mode:

- **Unguarded continuous scoring**: replace the `SAFE` / `SLACK` and
  `stuck < 0.5` cutoffs with `progress_rate / pace + lam * log(1 - p_death) - stuck_w * p_stuck`.
  On 400 search plays (seeds 120000 to 120199, cut off after 900 stagnant
  frames), `lam = 30, stuck_w = 1.0` finished 341 against the baseline's 316.
  Confirmed on the full 800-play gate (seeds 100000 to 100399, full frame
  budget, no stall cutoff), it finished **661 of 800** (122 deaths, 17
  timeouts) against the baseline's **694** (95 deaths, 11 timeouts): removing
  the `stuck < 0.5` filter and the `risk <= min_risk + SLACK` guard caused 27
  more deaths when in danger, and the 900-frame cutoff had artificially
  penalized plays where the baseline waited and later finished.
- **Guarded continuous scoring**: keep the `risk <= max(SAFE, min_risk + SLACK)`
  and `stuck < 0.5` safety floor, and replace only the flat speed ranking
  inside `allowed` with `progress_rate / pace + lam * log(1 - p_death) - stuck_w * p_stuck`.
  Tested across two disjoint 400-play fresh sets (seeds 120000 to 120199 and
  121000 to 121199, 1,500-frame stall cutoff):

| Rule | Seeds 120000–120199 (of 400) | Seeds 121000–121199 (of 400) | Combined (of 800) |
|---|---|---|---|
| Baseline (`SAFE = 5%`, flat speed inside `allowed`) | 322 (62 died) | 320 (64 died) | **642** |
| Guarded, `lam = 10..50`, `stuck_w = 0` | 316 to 324 | — | — |
| Guarded, `lam = 0`, `stuck_w = 0.5` | — | 316 (67 died) | — |
| Guarded, `lam = 0`, `stuck_w = 1.0` | — | 319 (56 died) | — |
| Guarded, `lam = 20`, `stuck_w = 0.5` | 332 (51 died, +44/−34) | 305 (77 died, +45/−60) | **637** |
| Guarded, `lam = 20`, `stuck_w = 1.0` | — | 314 (66 died, +49/−55) | — |

Not kept. Every perturbation inside the 0% to 5% band flipped roughly 80 to
105 of 400 plays with no net gain over 800 fresh plays: a single network's
risk estimate below 5% is too noisy to rank individual safe-looking choices
apart. Improving the predictor itself — starting with a small ensemble for
calibrated tail risk and uncertainty, trained offline on saved outcomes —
comes before revisiting continuous risk scoring.

### Offline regularization and 4-model ensemble (2026-12-07)

Two predictor-side changes were tested offline on saved outcomes (no new
sampling), adding `dropout`, `--seed`, `--amp` (fp16 on CUDA, 2.2× faster),
fresh `death_bce`/`chances_bce` logging (`best.pt`), and `EnsemblePredictor`
(`framework/outcome_network.py`, `framework/chooser.py`):

**1. Regularized retraining on `outcomes_sided_20261117_{1,2,3}` (`dropout=0.1`,
`weight_decay=0.02`, `focus=0.0`, 24,000 steps, `fp16`).**
Inspecting earlier training logs showed that with `dropout=0.0` over 40,000
steps, overall fresh `death_auc` peaked early and fell while training loss kept
dropping (`0.895` → `0.860` for the kept network; `0.933` → `0.837` for
`labels_20261203_3`, where `Focus` drove fresh `death_bce` to `0.2686`).
Trained with `dropout=0.1` for 24,000 steps on the exact same 23.3 million
choices of `outcomes_sided_20261117_{1,2,3}`, seed 0 (`ens_sided_reg_s0`)
beat the kept network on every head's fresh AUC and BCE:

| Fresh `outcomes_fresh_sided_20261117_3` | Kept model (`dropout=0.0`, 40k) | `reg_s0` (`dropout=0.1`, 24k) |
|---|---:|---:|
| Overall `death_auc` / `death_bce` | `0.860` / `0.1621` | **`0.926`** / **`0.0992`** |
| Feasible-only `death_auc` / `death_bce` | `0.932` / `0.0704` | **`0.939`** / **`0.0581`** |
| Feasible `infeasible` / `stuck` BCE | `0.1418` / `0.3465` | **`0.1240`** / **`0.2566`** |
| Feasible `stuck` accuracy / `progress_error` | **`0.8958`** / **`5.71`** | `0.8919` / `6.14` |
| Mean predicted death prob (true `0.0316`) | `0.0347` | `0.0251` |

Despite stronger fresh AUC and BCE, `reg_s0` finished fewer live Block SMB
plays: **303 of 400** on seeds 120000–120199 (`1,500`-frame stall cutoff; 72
died, 25 stalled) and **298 of 400** on seeds 121000–121199, against the kept
network's **322** and **320** (`642 of 800`). Neither fixing the padded width-11
surface mask (`303/400`) nor correcting dropout's eval-time death-probability
downward shift via logit bias calibration (`db=+0.40`: `293/400`; `db=+0.60`:
`303/400`) closed the gap. At 24k steps with `dropout=0.1`, the small 192-wide
transformer underfit sharp deterministic geometry (`training loss 0.105` vs
`0.065`, `progress_error 6.14` vs `5.71`). Remaining `dropout=0.1` seeds were
cancelled.

**2. Ensemble of four independently trained 40k `dropout=0.0` models
(`sided_20261117`, `lava_20261118_3`, `lavatime_20261119_3`, `labels_20261203_3`),
with upper-confidence death risk (`mean + risk_std * std`).**
Tested with a `1,500`-frame stall cutoff across three disjoint seed blocks
(1,600 plays total):

| Model | Seeds 120k (of 400) | Seeds 121k (of 400) | Untouched 800 (`120k+121k`) | Gate 800 (`100k`) | All 1,600 plays |
|---|---:|---:|---:|---:|---:|
| Kept single model | `322` (`62` died) | `320` (`64` died) | `642` (`126` died) | **`676`** (`92` died) | `1,318` (`218` died) |
| `ens4`, `risk_std = 0.0` | `321` (`61` died) | — | — | — | — |
| `ens4`, `risk_std = 0.5` | `326` (`60` died) | `314` (`66` died) | `640` (`126` died) | — | — |
| `ens4`, `risk_std = 1.0` | **`327`** (`47` died) | **`322`** (`57` died) | **`649`** (**`104` died**) | `664` (`102` died) | `1,313` (**`206` died**) |

Two findings stand out:

- **Ensemble disagreement cuts deaths on untouched levels, but does not break
  through to 95%.** On the 800 untouched plays (`120k + 121k`), `ens4` at
  `risk_std = 1.0` beat the single kept model on both blocks (`649` vs `642`),
  cut deaths by **17.5%** (`104` vs `126`), ran faster (`1432/1496` vs
  `1486/1500` median frames), and scored more points (`42.8` vs `38.9`).
  However, all four models share the same small single-frame architecture
  (192-wide, 4-layer, no temporal history, no planner-trajectory features), so
  their shared structural blind spots keep overall completion near 81%–83%.
- **The `100000–100399` gate carries ~4% selection bias toward the kept model.**
  Under identical settings (`1,500`-frame cutoff), the kept model finishes
  **84.5%** (`676/800`) on `100000–100399` (where it and recent controller
  fixes were chosen) versus **80.25%** (`642/800`) on `120000–120199 +
  121000–121199` (matching its earlier **80.0%** over 4,000 plays in
  `120000–121999`). Future model promotion should be confirmed on fresh
  untouched seeds (`120000+` / `130000+`) alongside `100000–100399`.

**3. Scaled Pre-LN network (`256×6`, 8 heads, 4.82M params) on
`outcomes_labels_20261203_{1,2,3}` (`focus=0.0`, `dropout=0.0`, `fp16`,
`grad_clip=1.0`, 40,000 steps) and diverse 5-model ensemble (`ens5`).**
Trained offline on the clean whole-menu `labels_20261203` shards without
`Focus`, `256×6` achieved the sharpest geometry so far on
`outcomes_fresh_labels_20261203_3`: `infeasible_right 0.956` (`pass 0.931`),
`stuck_right 0.915`, `progress_error 4.72` (vs `5.71` kept and `5.43` for
`192×4` on the same data), though `death_bce` still rose after step 12k
(`0.254` at `best.pt` → `0.574` at step 40k). Evaluated across 2,400 plays
(three disjoint 800-play blocks, `1,500`-frame stall cutoff):

| Model | `100k` gate (of 800) | `120k+121k` (of 800) | `130k` (of 800) | Untouched 1,600 (`120k+121k+130k`) | All 2,400 plays |
|---|---:|---:|---:|---:|---:|
| Kept single (`192×4`) | **`676`** (`92d`) | `642` (`126d`) | `662` (`103d`) | `1,304` (`81.5%`, `229d`) | `1,980` (`82.5%`) |
| `256×6` single (`best.pt`, 12k) | — | `625` (`154d`) | — | — | — |
| `256×6` single (`outcome.pt`, 40k) | `628` (`156d`) | `646` (`136d`) | — | — | — |
| `ens2(kept + 256×6)`, `risk_std=1.0` | `648` (`130d`) | `659` (`115d`) | `663` (`110d`) | `1,322` (`82.6%`, `225d`) | `1,970` (`82.1%`) |
| **`ens5(ens4 + 256×6)`, `risk_std=1.0`** | `660` (`111d`) | **`663`** (`108d`) | **`663`** (`101d`) | **`1,326` (`82.9%`, `209d`)** | **`1,986` (`82.8%`)** |

Two takeaways:

- **Architectural and label diversity helps consistently:** `ens5(+256×6)` with
  `risk_std = 1.0` finished **`660`, `663`, and `663`** across all three
  800-play blocks — beating the kept model by **+22 finishes (`1,326` vs
  `1,304`) and −20 deaths (`209` vs `229`)** across the 1,600 untouched plays,
  while also running faster (`1436` vs `1465` median frames) and scoring more
  points (`43.9` vs `38.5`).
- **Single-frame box inputs hit a hard ceiling near ~83%:** Scaling the
  transformer 2.6× and ensembling five diverse models moved untouched finishes
  from `81.5%` to `82.9%` — far short of the oracle's `100%`. Closing the
  remaining ~17% gap requires changing *what the predictor sees* (temporal /
  enemy-track history and/or controller trajectory/feasibility features), not
  further tuning of the single-frame box network.

**4. Feasible-only binary chance loss (`--feasible-chances`) and 6-model
ensemble (`ens6_feas_20261207.pt`, 2026-12-08).**
Half (~50%) of all sampled rows are `infeasible` (never executed; `sampling.py`
records standing-still survival `died ≈ 0`), yet `loss_of()` trained `death`,
`finished`, and `stuck` on all rows — contaminating the boundary of risky jumps
with ~11M fake `death = 0` labels. With `--feasible-chances` (training
`infeasible` on all rows and `death`/`finished`/`stuck` only on feasible rows),
a `192×4` network trained offline for 40k steps on `outcomes_labels_20261203`
(`feas_labels_192x4`) reached **`feasible_death_auc 0.9744`** (zero overfitting
through 40k), **`feasible_death_bce 0.0225`** (vs `0.0704` kept), and
**`infeasible_right 0.962`** (beating `256×6`'s `0.956`).

- Alone, `feas_labels_192x4` cut stalls 4.6× (`7–11/800` vs `32`), ran ~100
  frames faster (`1375/1410`), finished `661/800` on `100k` (+33 over `256×6`),
  and held steady when relying on the controller's planner instead of the
  network's `infeasible` filter (`318/400` vs `322/400` on `120k`), confirming
  clean decoupling of `P(death | feasible)` from `P(infeasible)`.
- Added to `ens5` as **`ens6(+feas_192×4)` (`risk_std = 1.0`,
  `artifacts/block_smb/ens6_feas_20261207.pt`)**, it beat every earlier model
  across all 2,400 Block SMB plays (`1,500`-frame stall cutoff):

| Model (`--stall 1500`) | `100k` gate (of 800) | `120k+121k` (of 800) | `130k` (of 800) | Untouched 1,600 | All 2,400 plays |
|---|---:|---:|---:|---:|---:|
| Kept single (`192×4`) | **`676`** (`92d, 32t`) | `642` (`126d, 32t`) | `662` (`103d, 35t`) | `1,304` (`81.5%`) | `1,980` (`82.5%`) |
| `ens5(+256×6)`, `std=1.0` | `660` (`111d, 29t`) | `663` (`108d, 29t`) | `663` (`101d, 36t`) | `1,326` (`82.9%`) | `1,986` (`82.8%`) |
| **`ens6(+feas_192×4)`, `std=1.0`** | `674` (`105d, 21t`) | **`671`** (`103d, 26t`) | **`665`** (`103d, 32t`) | **`1,336` (`83.5%`, +32)** | **`2,010` (`83.75%`, +30)** |

- **Real-game scoring transfer (`framework.play`, 4 runs × 2 modes = 8 plays per
  level, 64 total, scoring only):**

| Real SMB (whole levels) | Kept single model (256 plays, Dec 3) | `ens6_feas_20261207.pt` (64 plays) |
|---|---:|---:|
| All 8 levels, exact memory | `76 / 256` (`29.7%`) | **`29 / 64` (`45.3%`)** (`1-1` `8/8`, `5-1` `6/8`, `2-1` `1/8`, `3-1` `0/8`, `4-1` `5/8`, `6-1` `1/8`, `7-1` `2/8`, `8-1` `6/8`) |
| Held-out 4 levels (`4-1, 6-1, 7-1, 8-1`), memory | `27 / 128` (`21.1%`) | **`14 / 32` (`43.8%`)** (more than 2×; `8-1` `6/8` vs `2/32`) |
| All 8 levels, from vision | `51 / 256` (`19.9%`) | **`15 / 64` (`23.4%`)** (`1-1` `6/8`, `5-1` `2/8`, `2-1` `0/8`, `3-1` `1/8`, `4-1` `3/8`, `6-1` `2/8`, `7-1` `1/8`, `8-1` `0/8`) |
| Held-out 4 levels (`4-1, 6-1, 7-1, 8-1`), vision | `16 / 128` (`12.5%`) | **`6 / 32` (`18.8%`)** (+50% relative) |

- Backward-compatible `Enemy.throws` (Hammer Bro flag) and 6 temporal track
  features (`age`, `dx8`, `dy8`, `dx16`, `dy16`, `y_span`) were also added to
  `domains/smb/choices.py` (with `throws` parity in `nes/sources.py`) and
  automatic shard-width trimming added to `training.py`, ready for the next
  sampling run and Phase 2 observation domain randomization.

**5. Phase 2: exact background-pixel scroll, belief track holding, and Block SMB
observation/physics domain randomization (`ens7_dr_20261208.pt`, 2026-12-08).**
Diagnosing `ens6_feas_20261207.pt` on real SMB vision vs exact memory exposed
three concrete causes of the vision gap:
1. **Bare-floor camera drift:** `MotionEstimator` relied on static surface
   endpoints and dead-reckoned on bare floors (`5-1` drifted `-92.5 px`, matching
   only `82.1%` of frames). Measuring integer rightward scroll (`0..5 px`)
   directly from horizontal background pixel edges below the HUD
   (`perception/estimator.py:screen_scroll`) achieved **`7,566 / 7,566`
   (`100.0%`) exact frames with `0.0 px` drift** across Worlds `1-1`, `4-1`,
   `5-1`, and `8-1`.
2. **Transient enemy dropouts:** `21–35%` of missed near-Mario enemies were
   already tracked in `VisualTracks.lost` but omitted from `perceived()`.
   Holding recently seen tracks forward for up to 4 missed frames (dropped
   immediately if defeated, stomped, off-screen, or a sinking plant) and
   preserving identity across single-frame `"walker"`/`"other"` label flickers
   (`perception/tracks.py`, `perception/state.py`) bridges short visual
   occlusions without changing policy logic.
3. **Clean-trained `bold` fragility under vision noise:** Death forensics on
   `1-1` and `8-1` showed clean-trained models picking `bold` (`berth = 0`)
   jumps that fail under 1-frame screen delay (`+1–3 px` airborne offset),
   enemy velocity jitter, and late Piranha Plant detection (`exposed < 8 px`).
   Adding snapshot/restore-safe observation and mild physics domain
   randomization (`NoisySimSource` via `--use sim=noisy` in `sim/world.py`: 30%
   clean / 70% noisy episodes with 1-frame delay + airborne `+1 px` lag, Mario
   and enemy box/velocity jitter, 3-frame correlated enemy dropouts, delayed
   emerging plant visibility, and `±10%` enemy speed perturbation) produced a
   **4.0× higher feasible jump death rate on `bold` (`1.62%`) than `careful`
   (`0.41%`; `usual` `0.69%`)** on a fresh noisy validation set
   (`outcomes_fresh_dr_20261208`, `688,884` choices), where clean-trained
   `feas_labels_192x4` degraded `+69%` in feasible death BCE (`0.0225 → 0.0380`).

Sampled `outcomes_dr_20261208_1` (`3,600` plays, `46,000` states, `2,895,791`
choices with full 26-wide enemy track/throws features) and warm-start fine-tuned
(`--init`, zero-padding the 7 new enemy feature columns) on the 10.2M-choice mix
(`outcomes_dr_20261208_1` + `outcomes_labels_20261203_3`, `--feasible-chances
--no-ends --amp`, `lr=1e-4`, 4k steps):
- `dr_mix_192x4/best.pt` improved noisy held-out `feasible_death_auc` from
  `0.9355` → **`0.9433`** (`feasible_death_bce` `0.0380` → **`0.0353`**) with
  no spurious track-feature shortcut (`0.9430` full vs `0.9433` with the 7 new
  columns zeroed).
- `dr_mix_256x6/best.pt` improved noisy `feasible_death_auc` to **`0.9427`**
  (`stuck_right 0.837`, `progress_error 8.1`), though zeroing the 7 new columns
  dropped it to `0.9356` because the larger model used `track_age > 0` as a
  partial shortcut separating the 28% noisy 26-column rows from the 72% clean
  19-column zero-padded rows.
- Combining clean + DR models in **`ens7_dr_20261208.pt`** (`ens6 +
  dr_mix_192x4`, `risk_std = 1.0`) and **`ens8_dr_20261208.pt`** (`+
  dr_mix_256x6`) set new Block SMB records across all 2,400 clean plays and
  noisy `120k`:

| Model (`--stall 1500`) | `100k` gate (800) | `120k+121k` (800) | `130k` (800) | Untouched 1,600 | All 2,400 plays | Noisy `120k` (400) |
|---|---:|---:|---:|---:|---:|---:|
| Kept single (`192×4`) | `676` (`92d, 32t`) | `642` (`126d, 32t`) | `662` (`103d, 35t`) | `1,304` (`81.5%`) | `1,980` (`82.5%`) | — |
| `ens6(+feas_192×4)`, `std=1.0` | `674` (`105d, 21t`) | `671` (`103d, 26t`) | `665` (`103d, 32t`) | `1,336` (`83.5%`) | `2,010` (`83.8%`) | `269` (`123d, 8t`) |
| **`ens7_dr_20261208.pt` (`+dr_mix_192×4`)** | **`688`** (`87d, 25t`) | **`685`** (`94d, 21t`) | `668` (`102d, 30t`) | `1,353` (`84.6%`, +49) | **`2,041` (`85.04%`, +61)** | **`273`** (`120d, 7t`) |
| `ens8_dr_20261208.pt` (`+dr_mix_256×6`) | `675` (`101d, 24t`) | `682` (`93d, 25t`) | **`676`** (`97d, 27t`) | **`1,358` (`84.9%`, +54)** | `2,033` (`84.71%`, +53) | **`273`** (`115d, 12t`) |

- **Real-game scoring transfer (8 levels × 4 runs × 2 modes = 64 plays, scoring
  only):**

| Real SMB (whole levels) | Kept single (256 plays) | `ens6_feas_20261207.pt` (64 plays) | `ens7_dr_20261208.pt` (64 plays) | `ens8_dr_20261208.pt` (64 plays) |
|---|---:|---:|---:|---:|
| All 8 levels, exact memory | `76/256` (`29.7%`) | `29/64` (`45.3%`) | **`31/64` (`48.4%`)** (all 8 levels passed: `1-1: 8, 5-1: 4, 2-1: 6, 3-1: 1, 4-1: 6, 6-1: 1, 7-1: 4, 8-1: 1`) | `17/64` (`26.6%`) |
| Held-out 4 (`4-1, 6-1, 7-1, 8-1`), memory | `27/128` (`21.1%`) | **`14/32` (`43.8%`)** | `12/32` (`37.5%`) | `7/32` (`21.9%`) |
| All 8 levels, from vision | `51/256` (`19.9%`) | **`15/64` (`23.4%`)** | `14/64` (`21.9%`; held-out `4-1: 5/8`) | `13/64` (`20.3%`; **`1-1: 8/8` (`100%`)**) |
| Held-out 4 (`4-1, 6-1, 7-1, 8-1`), vision | `16/128` (`12.5%`) | **`6/32` (`18.8%`)** | **`6/32` (`18.8%`)** | `3/32` (`9.4%`) |

- **Lesson for the next iteration:** Mixing narrow 19-feature clean shards with
  wider 26-feature DR shards lets high-capacity models exploit `track_age > 0`
  as a dataset-source tag. To get the full vision-transfer win without losing
  state diversity, either (a) train DR models on purely 26-column clean + noisy
  shards sampled together, or (b) train 19-column DR models across all three
  rounds (`outcomes_labels_20261203_{1,2,3}` + `outcomes_dr_20261208_1` trimmed
  to 19 enemy cols) so there is zero dataset-source leakage. Meanwhile, vision
  still lags exact memory (`23.4%` vs `48.4%`) largely because of vision
  detector errors on unseen enemies/plants/Buzzy Beetles and 1-frame delay at
  the fast controller level (not just chooser margins).

**6. Completing Phase 2: Mario-lost continuity, emerging plant visibility,
1-frame Mario synchronization, and leak-free 32.65M DR training (2026-12-08).**
A 32-play forensic audit of `ens7_dr_20261208.pt` in vision mode across all
eight real SMB levels (`26` deaths classified against `MemorySource`) exposed
three direct perception fixes:
1. **Emerging Piranha Plant filtering (`perception/state.py`):** `MIN_ENEMY = 6`
   checked `min(width, height)` on all enemies, discarding **313 frames** of
   12–16 px wide emerging Piranha Plants whose visible head height was `1–5 px`
   across three test plays (`2-1`, `5-1`, `8-1`). Plants now require only
   `width >= MIN_ENEMY` and `height >= 1`.
2. **Mario-lost camera/track/belief continuity (`perception/estimator.py`,
   `perception/state.py`):** Whenever vision missed Mario for 1–4 frames (e.g.
   jumping near the top of the screen), `MotionEstimator.observe()` skipped
   `camera_position += shift` (causing permanent `-13` to `-15 px` drift on
   `2-1` and `8-1`), wiped all enemy tracks, and returned `None` (releasing the
   jump button). Pixel scroll now advances even when Mario is missed, enemy
   tracks stay alive, and Mario's belief box carries forward for up to 4 frames
   from `predicted_dx`/`predicted_dy`. Alone, fixes (1)+(2) lifted `ens7_dr`
   held-out vision from `6/32` (`18.8%`) to `7/32` (`21.9%`).
3. **1-frame world-space Mario synchronization (`perception/state.py`):**
   `8/26` (`31%`) of vision deaths came from the 1-frame NES render lag (`3–5.5
   px` error in mid-air). Earlier work moved only Mario's vertical height (2026-12-03),
   leaving `x` ~2 px behind and distorting the jump arc. Advancing Mario's world
   box on **both** axes by `(predicted_dx, predicted_dy - 1 if airborne)` cut
   airborne error ~6–10× across `1-1`, `5-1`, and `8-1` (`(1.8–2.0, 3.0–3.1) px`
   → **`(0.24–0.53, 0.29–0.56) px`**) and grounded horizontal error ~2–3×
   (`1.3–1.8 px` → `0.6–0.7 px`). On the 64-play real-SMB vision benchmark with
   `ens7_dr_20261208.pt`, finishes jumped from **`15/64` (`23.4%`) → `22/64`
   (`34.4%`, +73% over kept's `19.9%`)**, held-out vision jumped to **`8/32`
   (`25.0%`, 2× kept's `12.5%`)**, and World `8-1` average progress jumped 2.75×
   (`1,390 → 3,828 px`):
   `1-1: 7/8`, `5-1: 3/8`, `2-1: 2/8`, `3-1: 2/8`, `4-1: 3/8`, `6-1: 5/8`,
   `7-1: 0/8`, `8-1: 0/8 (avg x=3,828)`.

4. **Leak-free full-data DR training (`--common-widths`, `--data-shares` in
   `framework/training.py`):** Trained `dr_full_192x4` and `dr_full_256x6` across
   all 32.65M choices (`outcomes_dr_20261208_1` at 40% share +
   `outcomes_labels_20261203_{1,2,3}` at 20% each, trimmed to shared
   `(7, 14, 19, 6)` widths so there is zero dataset-source leakage and zero
   forgetting of Rounds 1–2):
   - `dr_full_192x4/best.pt` reached **`feasible_death_auc 0.949`**,
     **`feasible_death_bce 0.0344`**, **`infeasible_right 0.948`** (beating
     clean-trained `feas_labels_192x4`'s `0.942` on noisy validation), and
     gained **+25 plays** standalone on clean `120k` (`321/400` vs `296/400`)
     and **+22 plays** on noisy `120k` (`261/400` vs `239/400`).
   - **`ens7_phase2_20261208.pt`** (`ens6 + dr_full_192x4`, `risk_std = 1.0`)
     matched the all-time real-SMB memory highs on both overall (**`31/64` =
     `48.4%`**, passing all 8 levels: `1-1: 8, 5-1: 4, 2-1: 2, 3-1: 3, 4-1: 7,
     6-1: 4, 7-1: 1, 8-1: 2`) and held-out (**`14/32` = `43.8%`**).
   - **`ens8_phase2_20261208.pt`** (`+ dr_full_256x6`, `risk_std = 1.0`) set a
     new noisy Block SMB record (**`278/400` = `69.5%`**, only `4` timeouts),
     scored **`2,034/2,400` (`84.75%`)** on clean Block SMB (`100k: 677`,
     `120k+121k: 682`, `130k: 675`), and on real-SMB vision hit **`8/8` (`100%`)
     on World 1-1**, **`4/8` (`50%`) on World 5-1**, and the **first-ever World
     8-1 completion from pure vision (`1/8`, `avg x=3,028`)** (`16/64` overall).

## What seeing costs on whole real levels (2026-12-03)

Second in the plan of 2026-12-02 (requirements, section 9): the kept
network's whole plays of the eight scored levels from the screen,
against the same plays with exact positions from the game's memory, and
then with one part of the screen's state replaced by memory's. This is
scoring only, and nothing learns. Each level is played 32 times (both
modes, each play waiting 0 to 90 frames before acting), four times as
many as before (`scripts/dev/level_gap.py`, results in
`artifacts/generalization/gap_20261203`).

| Level | Exact positions | From the screen | Screen, enemies exact | Screen, Mario exact | Screen, Mario's speed and standing exact | Screen, solids exact |
|---|---|---|---|---|---|---|
| 1-1 | 32 | 28 | 21 | 24 | 15 | 19 |
| 5-1 | 17 | 4 | 11 | 9 | 8 | 3 |
| 2-1 | 0 | 0 | 2 | 3 | 9 | 4 |
| 3-1 | 0 | 3 | 1 | 1 | 3 | 0 |
| 4-1 | 17 | 7 | 9 | 14 | 10 | 8 |
| 6-1 | 0 | 6 | 7 | 0 | 2 | 7 |
| 7-1 | 8 | 3 | 5 | 6 | 4 | 2 |
| 8-1 | 2 | 0 | 0 | 0 | 0 | 0 |
| All, of 256 | 76 | 51 | 56 | 57 | 51 | 43 |
| Share of each level crossed | 65% | 54% | 60% | 54% | 54% | 51% |

- **Seeing costs about a third of the finishes.** From the screen, 51 of
  256 plays finish; with exact positions, 76. Of the plays that differ,
  41 finish with exact positions and not from the screen, and 16 the
  other way.
- **Choosing loses more than seeing does.** Even with exact positions
  the network fails 180 of the 256 plays, and almost always at the same
  few places: 27 of 32 at 2-1's green Koopa near x 900, 4-1's Spinies
  near x 2000, 6-1's Spinies near x 1300 and x 2100, 5-1 near x 1900,
  7-1's Hammer Bros near x 1300. From the screen, deaths are spread over
  many more places, because a small error moves the play off the path
  the exact plays take. On 3-1 and 6-1 that sometimes carries a play past
  the place where every exact play dies.
- **No single part of seeing made exact closes the gap.**
  - With the enemies exact, 56 finish and 60% of each level is crossed,
    more than half of the distance between the screen's 54% and the
    exact 65%.
  - Mario exact gives 57, and his speed and standing alone 51. The solids
    exact give 43.
  - Mixing parts makes a state no source gives, and that hurts by
    itself: on 1-1, Mario's speed from memory with his place and the
    enemies from the screen finishes 15 of 32 against 28. Read the
    columns as bounds, not exact costs.

How far the screen's state is from memory's, frame by frame, in four
plays each of 1-1 and 5-1 (played from memory, the screen read alongside;
in pixels unless said):

| | 1-1 | 5-1 |
|---|---|---|
| Mario's place across, off by more than 2 pixels | 0.4% of frames | 0.8% |
| Mario's speed across, off by more than 1/8 pixel a frame | 11% | 14% |
| The bottom of Mario's box while he stands, off by more than 2 | 7% | 7% |
| ... while he is in the air (10% to 90% of frames: 3 above to 5 below) | 63% | 61% |
| Enemies within 120 pixels of Mario with no box seen within 24 of memory's | 11% | 10% |
| ... Goombas | 11% | 6% |
| ... Piranha Plants | (none on 1-1) | 26% |
| Enemies found: place across off by more than 2 | 7% | 9% |
| Enemies found: their speed across, 10% to 90% off by | -0.03 to 0.06 | -0.13 to 0.35 |

What this says for the plan:

- **The learned motion part for Mario is not needed now.** His place and
  speed across are already nearly exact from the screen, and making his
  speed and standing exact gained no finishes.
- **Where seeing loses most is the enemies.** About one in ten near
  Mario is missing from the screen's state at any frame, Piranha Plants
  most often. Memory counts a plant once any of it shows above its pipe;
  vision finds it later. The places of the enemies it does find are good.
- **Mario's height in the air is the one large error in his own state.**
  It is the screen showing the game a frame late, and correcting it alone
  does not help (below).
- **So the tracker that keeps the states the screen allows comes before
  the motion part.** For enemies, it should keep a thing while it is
  partly hidden, such as a plant in its pipe or a thing at the screen's
  edge. It comes after the outcome network, which costs more: three in
  ten whole plays finish even with exact positions.

### Mario's height in the air (2026-12-03 to 2026-12-04)

**The error is the screen's delay of one frame.** Over two plays of 1-1
(2,756 frames in the air), the bottom of Mario's box as vision reads it
is where the game's memory had it one frame before, plus 1 pixel lower.
That holds within a pixel in 99% of those frames; against memory's
present frame, 63% are more than 2 pixels off. A picture shows the
sprites and the scroll as they were before the game's last step, as was
found on 2026-11-19 (above, "what is seen moved on one frame"). In the
air his height changes by up to 4 pixels a frame, so the delay shows
there; standing, it is nothing. Across the screen it is hidden while the
camera follows him, because the scroll vision measures is a frame late
too.

**Moving his height on one frame alone is no better.** While Mario is in
the air, his box was moved by his estimated speed up or down and 1 pixel
up. That brings it within 2 pixels of memory's in 94% of frames in the
air, against 37%. Played over the same 256 whole plays:

| | From the screen | Height moved on |
|---|---|---|
| Plays finished, of 256 | 51 | 48 |
| Share of each level crossed | 54% | 52% |
| 1-1, of 32 | 28 | 21 |
| 6-1, of 32 | 6 | 12 |

27 plays finish only with the height moved on and 30 only without it. A
small change in seeing moves a play onto another path, so a change must
win by more than that to show. It is not kept. Mario is now a frame
ahead of the enemies, which are still seen a frame late; earlier, moving
both on was worse (2026-11-19).

**The new death traced on 1-1 is a wrong speed, not the height.** Mario
jumped down from a pipe near x 600 onto a Goomba walking right at half a
pixel a frame. Vision's tracker kept losing that Goomba and starting it
again with the speed it gives a walker not yet measured: half a pixel a
frame toward Mario, the wrong way. Over the 70 frames of the jump it read
-0.5 in most frames and the true +0.6 in the rest. Read alongside plays
made from memory, vision's speed across for the enemies it finds is off
by more than half a pixel a frame (about a Goomba's whole walking speed)
in many frames:

| | 1-1 | 5-1 | 4-1 |
|---|---|---|---|
| All enemies found | 8% | 14% | 13% |
| Goombas | 6% | 17% | |
| Green Koopas | 41% | 19% | |
| Lakitu | | | 12% |
| Spinies | | | 17% |

That is the tracker's work: a thing's speed kept through its sprite's
changes and short losses, instead of starting again from a guess. It
belongs to the tracker of things seen, which comes before a learned
motion part (above).

**The 32 plays a level are fewer different plays than that.** Plays that
start 48 frames apart are often the same play: the enemies are back where
they were. From memory, 130 of the 256 plays are different from each
other, and from the screen 215. Counts from memory therefore vary more
than their number suggests.

### Enemy speeds kept through turns that are not (2026-12-04)

**Why the speeds were lost.** Each frame of four plays a level, made from
memory with vision reading alongside, vision's speed across for each enemy
it finds was set against the game's own speed for it (its speed byte in
memory, what Block SMB gives the outcome network), and the enemy's track
looked at. On 1-1, 437 of the Goombas' 487 frames off by more than half a
pixel a frame, and all 172 of the green Koopas', came one way: the track
had just emptied its samples for a turn, and until 8 new moves measured it
the enemy was taken to walk toward Mario. The turns were not turns. A
Goomba walking right moves -1 pixel in one frame and +2 in the next,
because vision's sprites and its scroll are a frame apart now and then;
each such move emptied 16 samples, and for 7 frames the Goomba walked the
wrong way, then again.

**The tracker now takes a turn only once it is one.** Moves against a
track's course wait until they add up to 2 pixels over at least 2 frames,
when they are its samples; taken back by the next moves, or still unsure
after 8 frames, they are samples like any other. After a turn, until the
new course is measured, the track keeps its old speed reversed (walkers
keep their speed when they turn), not the walk toward Mario that a thing
never measured is given (`perception/tracks.py`, Track.follow and
Track.estimate). The same frames, the same plays:

| Frames off by more than half a pixel a frame | Before | Now |
|---|---|---|
| 1-1 Goombas, of 6,257 | 487 (7.8%) | 170 (2.7%) |
| 1-1 green Koopas, of 412 | 172 (42%) | 0 |
| 5-1 Goombas, of 5,591 | 846 (15%) | 775 (14%) |
| 5-1 green Koopas, of 2,728 | 813 (30%) | 223 (8%) |
| 4-1 Spinies, of 3,561 | 399 (11%) | 264 (7%) |
| 4-1 Lakitu, of 5,797 | 1,602 (28%) | 1,540 (27%) |
| All, but Lakitu | 13% | 7% |

Lakitu speeds up and slows down all the time, and a mean over 16 frames
trails him: memory's own reading, made the same way, is off in 1,106 of
those frames. (The figures of the section above set vision against
memory's mean speed, not the game's speed byte.)

**What is left on 5-1 is the camera.** In two plays, 340 of the Goombas'
494 frames still off and 139 of the green Koopas' 153 fall where vision's
camera drifts from the game's by a quarter of a pixel a frame or more,
near x 900 to 1000 and 1800 to 1900. At x 947 the ends of floors and
blocks, the only landmarks vision measures the scroll by, gave a scroll of
1 pixel where it was 3; past them the floor is bare and the scroll is
reckoned from Mario's predicted move, which that error had made a pixel a
frame slow and which nothing then corrects. For 50 frames and more every
enemy seems a pixel a frame faster to the left. The scroll read from the
picture's background itself would close it: that is the camera's work,
not the tracker's.

**Whole plays are as many.** Of the same 256 whole plays from the screen,
51 finish as before (27 gained, 27 lost), and 56% of each level is crossed
against 54%. It is kept: the speeds are right far more often and the
plays are not fewer. The new deaths on 1-1 (24 of 32 finish against 28)
fall at two places; traced at x 1793, both Goombas' speeds were the
game's to the end, but in the last frames vision lost the live Goomba
beside Mario and followed the squashed one 20 pixels behind: a missed
sighting, still the tracker's to keep.

## Tried and not kept, 2026-11-11

Measured with exact positions, against 0.97 on the tuned levels and 0.77
on the untouched ones:

- **Room around a thing by the model's own record of error** (the model
  scored its predictions 8, 16 and 32 frames on, and things that cannot be
  stomped were kept clear of by what three quarters of the predictions for
  their type had been off by): 0.97 and 0.75. Fewer deaths on 4-1 and none
  fewer on 6-1, the level of Spinies it was meant for.
- **A run or wait ended when the model's paths bring a thing from another
  level onto Mario** (a Koopa falling from a ledge, a thrown Spiny): 0.97
  and 0.77, 67 deaths for 70. Too little to keep.
- **A wait credited with no progress** (the chooser took short waits for
  the ground Mario slid over during them): 0.97 and 0.77, some levels up
  and others down.

What the deaths show instead (`scripts/dev/trace_obstacle.py --why`): on
the held-out levels half of them happen during a run or a wait, and at
the decisions before one the outcome network gives every choice no chance
of death with a Goomba a few steps away. Its lessons call a choice safe
while any way out is left after it, so the chooser waits, safely, and
waits again, until none is left. Outcomes are now sampled with a second
answer, **danger** (dead soon after the choice if the agent then does
nothing, a way out or not), the network predicts it, and the chooser
prefers choices that do not leave Mario so (`--use chooser=plain` for the
chooser without it). The network sampled this way, with the present agent,
is in training (outcomes_20261111k).

## What the measurements say to do next

(Written before the rule and the requirements, and kept as a record. What
is done next is decided by [requirements.md](requirements.md) and the
section "Learning from Block SMB alone" above: the generator is widened,
the controller's parameters are learned in Block SMB, and seeing is
improved with its own data.)

1. **Mario's own position and motion, and the enemies, as seen.** The loss
   from the screen is now the largest, and it is there (above): each made
   exact gives back 7 to 9 points. Then outcome sampling with perception's
   kind of error, so the chooser learns with it.
2. **Things thrown from above.** Lakitu's Spinies are a third of the
   deaths: a thing first seen falling, from a thrower that follows Mario.
   The model predicts their fall better than the rules (0.58 against 0.41)
   but the chooser has no choice made for them.
3. **The outcome network sampled with the present agent, with danger** (in
   training), and after it the same check for the simulator's enemies as
   for the game's: where the practice world moves a thing as the game does
   not.
4. **Margins that follow the model's own error**: the planner keeps every
   enemy 2 pixels wider than its box, whatever the model's record with its
   type (Lakitu and the Hammer Bro are within 4 pixels half the time).
5. **What a model may keep from one play to the next** is the user's to
   decide: its memory starts empty at each play, and what it learns of a
   type in one play would serve the next.

## Phase 3: learned, online-adapting dynamics and self-motion identification (2026-12-08)

`retroagi/framework/observed_dynamics.py` now learns per-type dynamics priors
from passive practice-world observation (`--use dynamics=learned`, persisted
to `artifacts/block_smb/learned_dynamics.json`) while continuing to adapt
online during play — with no hand-written enemy motion rules and zero
deep-learning imports:

- **Ballistic projectiles & fountains:** entities passing through solids under
  gravity (`through` decided statistically from solid-pass vs solid-rest frame
  counts, with leading flat frames trimmed before fitting gravity so walking
  off a ledge does not dilute curvature).
- **Ledge-turning patrol:** distinguishes edge-turning patrollers from
  ledge-falling walkers automatically and reverses them at supporting edges.
- **Circular orbits:** fits constant-speed circular orbits directly from tracks
  (rejecting linear-x parabolas) without reading domain-specific hub coordinates.
- **Passive prediction-error margins:** evaluates 8-frame predictions passively
  and widens the planner's hazard clearance (`Enemy.pad`) for high-error types.

Across all 14 Block SMB entity types, passive observation recovers the true
gravities and bounces cleanly (`walker` and `pacer` `g=0.200`, `hopper`
`g=0.120` & `bounce=3.19`, `fountain` `g=0.109`, `thrown` `g=0.0625`,
`thrower` `g=0.250`, `jumper` `g=0.0586`, `plant` `pace=0.55` & `out=4.0`,
`turner` orbiting).

Scored with the same unchanged ensemble (`ens7_dr_20261208.pt`):

| Benchmark | `dynamics=observed` | `dynamics=learned` (Phase 3) | `dynamics=rules` (hand-written) |
|---|---|---|---|
| Untouched Block SMB (`120k`, 400 plays) | 272 / 400 (68.0%, 118 deaths) | **309 / 400 (77.3%, 83 deaths)** | 351 / 400 (87.8%, 40 deaths) |
| Real SMB memory, all 8 levels (64 plays) | — | **27 / 64 (42.2%)**, 1-1: **8/8**, 8-1: **1/8** | 31 / 64 (48.4%) |
| Real SMB memory, held-out 4-1/6-1/7-1/8-1 (32 plays) | — | **12 / 32 (37.5%)** | 14 / 32 (43.8%) |

In addition, `retroagi/framework/self_motion.py` adds domain-agnostic passive
self-motion identification: from raw `(x, y, direction, jump, grounded, run)`
interaction trajectories alone, it recovers Mario's walk and run top speeds
(`1.50`, `2.50`), accelerations, terminal fall speed (`4.25`), and slow/fast
jump takeoff and gravity regimes, matching `NESPlayerMotion` across unseen
jump arcs (`scripts/tests/test_self_motion.py`).
