import json, sys, math, heapq
import numpy as np
from scipy.spatial import Delaunay, cKDTree
sys.setrecursionlimit(100000)

PEOPLE_FLOOR = 0.75
DETOUR_CAP = 1.32
CUT_CAP = 0.03
def params_for(pop):
    if pop < 3.5e6: return 0.70, 1.40, 0.15
    if pop < 10e6: return 0.77, 1.32, 0.03
    return 0.77, 1.32, 0.03

def seg_cover(X, a, b):
    a = np.array(a, float); b = np.array(b, float); ab = b - a
    t = np.clip(((X[:, :2] - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    proj = a + t[:, None] * ab
    return np.linalg.norm(X[:, :2] - proj, axis=1) <= 1.0

class Solver:
    def __init__(self, people, peaks):
        self.X = np.asarray(people, float)
        self.w = self.X[:, 2]; self.tot = self.w.sum()
        self.nodes = [tuple(p) for p in peaks]
        self.npeak = len(peaks)
        global PEOPLE_FLOOR, DETOUR_CAP, CUT_CAP
        PEOPLE_FLOOR, DETOUR_CAP, CUT_CAP = params_for(self.tot)
        self.edges = set()
        self.cover = {}
        self.cnt = np.zeros(len(self.X), dtype=int)

    def add_node(self, xy):
        self.nodes.append(tuple(xy)); return len(self.nodes) - 1

    def add_edge(self, a, b):
        e = (min(a, b), max(a, b))
        if e in self.edges or a == b: return
        self.edges.add(e)
        c = seg_cover(self.X, self.nodes[e[0]], self.nodes[e[1]])
        self.cover[e] = c; self.cnt += c.astype(int)

    def people_share(self, cnt=None):
        cnt = self.cnt if cnt is None else cnt
        return float(self.w[cnt > 0].sum() / self.tot)

    def detour_cut(self, edges):
        n = self.npeak; nodes = self.nodes
        adj = {}
        for a, b in edges:
            d = math.dist(nodes[a], nodes[b])
            adj.setdefault(a, []).append((b, d)); adj.setdefault(b, []).append((a, d))
        det = []
        for i in range(n):
            dist = {i: 0.0}; pq = [(0.0, i)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, 1e18): continue
                for v, ww in adj.get(u, []):
                    nd = d + ww
                    if nd < dist.get(v, 1e18):
                        dist[v] = nd; heapq.heappush(pq, (nd, v))
            if any(j not in dist for j in range(n)): return 99.0, 1.0
            for j in range(i + 1, n):
                det.append(dist[j] / math.dist(nodes[i], nodes[j]))
        el = list(edges); a2 = {}
        for i, (a, b) in enumerate(el):
            a2.setdefault(a, []).append((b, i)); a2.setdefault(b, []).append((a, i))
        disc = {}; low = {}; bridges = set(); t = [0]
        def dfs(u, pe):
            t[0] += 1; disc[u] = low[u] = t[0]
            for v, eid in a2.get(u, []):
                if eid == pe: continue
                if v in disc: low[u] = min(low[u], disc[v])
                else:
                    dfs(v, eid); low[u] = min(low[u], low[v])
                    if low[v] > disc[u]: bridges.add(eid)
        dfs(0, -1)
        length = sum(math.dist(nodes[a], nodes[b]) for a, b in el)
        parent = {u: u for u in adj}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for i, (a, b) in enumerate(el):
            if i not in bridges: parent[find(a)] = find(b)
        held = {}
        for p in range(n): held[find(p)] = held.get(find(p), 0) + 1
        bt = {}
        for i in bridges:
            a, b = el[i]; ra, rb = find(a), find(b)
            km = math.dist(nodes[a], nodes[b])
            bt.setdefault(ra, []).append((rb, km)); bt.setdefault(rb, []).append((ra, km))
        lowkm = 0.0; visited = set()
        for root in list(bt):
            if root in visited: continue
            comp = []; stack = [root]; visited.add(root)
            while stack:
                u = stack.pop(); comp.append(u)
                for v, _ in bt.get(u, []):
                    if v not in visited: visited.add(v); stack.append(v)
            totp = sum(held.get(c, 0) for c in comp)
            par = {root: None}; order = [root]
            for u in order:
                for v, _ in bt.get(u, []):
                    if v not in par: par[v] = u; order.append(v)
            below = {u: held.get(u, 0) for u in comp}
            for u in reversed(order):
                if par[u] is not None: below[par[u]] = below.get(par[u], 0) + below[u]
            for u in comp:
                if par[u] is not None and 0 < below[u] < totp:
                    lowkm += [k for v, k in bt[u] if v == par[u]][0]
        return float(np.mean(det)), (lowkm / length if length else 1.0)

    def prune(self, weight=60):
        improved = True
        while improved:
            improved = False
            def score(e):
                loss = float(self.w[(self.cnt == 1) & self.cover[e]].sum() / self.tot)
                return math.dist(self.nodes[e[0]], self.nodes[e[1]]) / (0.002 + weight * loss)
            for e in sorted(list(self.edges), key=lambda e: -score(e)):
                if e not in self.edges: continue
                cnt2 = self.cnt - self.cover[e].astype(int)
                if self.people_share(cnt2) < PEOPLE_FLOOR: continue
                det, cut = self.detour_cut(self.edges - {e})
                if det > DETOUR_CAP or cut > CUT_CAP: continue
                self.edges.discard(e); self.cnt = cnt2; improved = True

    def add_coverage_branches(self):
        # greedily add a hub at the densest uncovered cluster, linked to 2 nearest nodes
        for _ in range(40):
            if self.people_share() >= PEOPLE_FLOOR + 0.01: break
            uncovered = self.cnt == 0
            if not uncovered.any(): break
            Xu = self.X[uncovered]; wu = self.w[uncovered]
            tree = cKDTree(Xu[:, :2])
            idxs = tree.query_ball_point(Xu[:, :2], 1.5)
            gains = np.array([wu[i].sum() if i else 0 for i in idxs])
            j = int(np.argmax(gains))
            cx, cy = Xu[j, 0], Xu[j, 1]
            # weighted centroid of cluster
            sel = idxs[j]
            cx = float((Xu[sel, 0] * wu[sel]).sum() / wu[sel].sum())
            cy = float((Xu[sel, 1] * wu[sel]).sum() / wu[sel].sum())
            if min(math.dist((cx, cy), nd) for nd in self.nodes) < 0.8:
                # nudge: mark covered artificially by adding anyway at exact cell
                cx, cy = float(Xu[j, 0]), float(Xu[j, 1])
            hub = self.add_node((cx, cy))
            nearest = sorted(range(len(self.nodes) - 1),
                             key=lambda i: math.dist(self.nodes[i], (cx, cy)))[:2]
            for i in nearest: self.add_edge(hub, i)


    def length(self):
        return sum(math.dist(self.nodes[a], self.nodes[b]) for a, b in self.edges)

    def local_search(self, weight=60, rounds=25):
        banned = set()
        for _ in range(rounds):
            base_len = self.length(); base_edges = set(self.edges); base_cnt = self.cnt.copy()
            # candidate edges: node pairs <=14km not present, rank by uncovered gain per km
            cand = []
            n = len(self.nodes)
            uncovered_w = np.where(self.cnt == 0, self.w, 0.0)
            for a in range(n):
                for b in range(a + 1, n):
                    e = (a, b)
                    if e in self.edges or e in banned: continue
                    d = math.dist(self.nodes[a], self.nodes[b])
                    if d > 14 or d < 0.5: continue
                    cand.append((d, e))
            cand.sort()
            improved = False
            for d, e in cand[:60]:
                # quick gain estimate only for shortlist by length; add and reprune
                self.edges = set(base_edges); self.cnt = base_cnt.copy()
                self.add_edge(e[0], e[1])
                self.prune(weight)
                if self.length() < base_len - 0.5 and self.people_share() >= PEOPLE_FLOOR - 0.002:
                    det, cut = self.detour_cut(self.edges)
                    if det <= DETOUR_CAP and cut <= CUT_CAP:
                        improved = True; break
                banned.add(e)
            if not improved:
                self.edges = base_edges; self.cnt = base_cnt
                break


    def cleanup(self):
        # keep only component containing peak 0; recompute coverage counts
        adj={}
        for a,b in self.edges:
            adj.setdefault(a,[]).append(b); adj.setdefault(b,[]).append(a)
        seen={0}; stack=[0]
        while stack:
            u=stack.pop()
            for v in adj.get(u,[]):
                if v not in seen: seen.add(v); stack.append(v)
        self.edges={e for e in self.edges if e[0] in seen and e[1] in seen}
        self.cnt=np.zeros(len(self.X),dtype=int)
        for e in self.edges:
            if e not in self.cover:
                self.cover[e]=seg_cover(self.X,self.nodes[e[0]],self.nodes[e[1]])
            self.cnt+=self.cover[e].astype(int)
        return seen

    def build_variant(self, k, weight):
        P = self.nodes[:self.npeak]
        for i in range(self.npeak):
            ds = sorted(range(self.npeak), key=lambda j: math.dist(P[i], P[j]))[1:k+1]
            for j in ds: self.add_edge(i, j)
        innet = {0}
        while len(innet) < self.npeak:
            best = min((math.dist(P[i], P[j]), i, j) for i in innet
                       for j in range(self.npeak) if j not in innet)
            self.add_edge(best[1], best[2]); innet.add(best[2])
        self.add_coverage_branches(); self.prune(weight); self.local_search(weight); self.cleanup()
        for _ in range(3):
            if self.people_share() >= PEOPLE_FLOOR: break
            self.add_coverage_branches(); self.prune(weight); self.cleanup()
        used = sorted({x for e in self.edges for x in e} | set(range(self.npeak)))
        remap = {o: i for i, o in enumerate(used)}
        net = {"nodes": [list(self.nodes[i]) for i in used],
               "links": [[remap[a], remap[b]] for a, b in sorted(self.edges)],
               "peaks": [remap[i] for i in range(self.npeak)]}
        length = sum(math.dist(self.nodes[a], self.nodes[b]) for a, b in self.edges)
        det, cut = self.detour_cut(self.edges)
        ok = self.people_share() >= PEOPLE_FLOOR - 0.002 and det <= DETOUR_CAP and cut <= CUT_CAP
        return net, length, ok

    def solve(self):
        people = self.X.tolist(); peaks = [list(p) for p in self.nodes[:self.npeak]]
        results = []
        for k, weight in [(3,60),(2,60),(3,20)]:
            sub = Solver(people, peaks)
            net, length, ok = sub.build_variant(k, weight)
            results.append((0 if ok else 1, length, net))
        results.sort(key=lambda r: (r[0], r[1]))
        return results[0][2]

def main():
    city = json.load(open(sys.argv[1]))
    net = Solver(city["people"], city["peaks"]).solve()
    json.dump(net, open(sys.argv[2], "w"))

if __name__ == "__main__":
    main()
