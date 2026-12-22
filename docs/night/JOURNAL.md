# Night run journal, 22 to 23 December 2026

Goal: make the solver faster and tune its parameters. Everything runs on one PC.
This file is updated and pushed at the end of every round, so the work can resume from here.

## Setup

- Branch `optim/night`, created from `clean/presentation` (0b68fff).
- Workspace `~/Projects/blob-optim`: `.venv` (all tools), `lead` (this branch), one worktree per agent.
- The JS tests need Node on the PATH.
- Start: 02:00 Paris time.

## Rules

- Speed: median of 5 runs on 6 graphs. Keep a change if the mean gain is at least 10 %, no graph is
  more than 5 % slower, pressures agree to 1e-8 and the tests pass.
- Agents cannot change the measuring script. The lead re-measures every claim.
- Tuning: 60 generated graphs for training, 30 others for validation. OR-Library series B and C are
  used once, at the very end.
- Never use a recursive forced delete. Keep each command under 2 minutes, or run it in the background.
- If a commit or push is refused with "repeat the identical call once", repeat it unchanged.

## Loop

1. One Haiku agent makes a small try on each track: system preparation, graph reduction,
   warm-started approximate solve, compiled loop (Numba).
2. Up to 4 Haiku agents, one per track still alive, 3 tries each.
3. The lead re-measures, fixes, tests, and merges what is confirmed.
4. Results and failures are written here and given to the next round.
5. Once speed is stable: Optuna (TPE + Hyperband), stored in SQLite, resumable.
6. Final measurement on B and C, figures, pull request.

Stop after 2 rounds in a row without a confirmed 10 % gain, after 5 rounds, or at 07:00.

## Rounds

None yet.
