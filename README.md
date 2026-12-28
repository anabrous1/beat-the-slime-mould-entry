# Beat the slime mould — entry

Practice score 81.5 (5/5 practice cities beaten; slime mould 129.5), scored with
the official kit scorer (`score.py`) on 2026-12-29.

Recipe: start from a k-nearest-neighbour graph over the peaks, add coverage hubs
at the densest uncovered population clusters (each linked to its two nearest
nodes), then greedily prune track that costs the most length per person served,
subject to floors/caps on people-near, detour and cut-off share that adapt to
city population. A local search then tries adding short candidate links and
re-pruning, keeping only changes that shorten the network while every floor/cap
still holds; loose track outside the peak component is dropped and coverage is
recomputed before judging. Several deterministic variants run and the shortest
valid network wins.

Run: `python entry.py city.json network.json` (numpy + scipy only).
