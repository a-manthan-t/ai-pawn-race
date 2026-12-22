# Observation: Pawn Race is effectively solved after ~8 plies

From instrumented self-play games with the shipped 1-layer model at 3s/move:

- Useful search depth rose through the opening (roughly depth 9 at ply 1,
  10–15 through ply 6, 17–23 by ply 8).
- From around ply 8–9 onward, further iterative deepening became almost free
  and the completed-depth counter raced to exhaustive/proven bounds (84,
  then the internal sentinel), while move times dropped sharply.
- In other words, after about depth 8 the game is effectively solved:
  tactics/race outcomes are already decided and the remaining plies only
  spell out a forced result.

Implication to investigate: self-play training currently keeps playing and
labelling the rest of the game, and the value network may spend capacity on
trailing positions that search already solves. Training (and perhaps search
or data generation) may be able to stop, relabel, or restructure once a
position is effectively solved at depth ~8.
