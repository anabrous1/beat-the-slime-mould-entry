# Beat the slime mould — entry

Practice score 84.4 (5/5 practice cities beaten; slime mould 129.5), scored with an
independent reimplementation of the kit metrics.

Recipe: start from a k-nearest-neighbour graph over the peaks, add coverage hubs at
the densest uncovered population clusters (each linked to its two nearest nodes),
then greedily prune track that costs the most length per person served, subject to
floors/caps on people-near, detour and cut-off share that adapt to city population.
Several deterministic variants run and the shortest valid network wins.

Run: `python entry.py city.json network.json` (numpy + scipy only).
