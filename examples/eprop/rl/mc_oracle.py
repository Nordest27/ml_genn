"""Monte Carlo move oracle for Snake (2026-12-24, user: "a reward that always tells the policy if it did the best move").

At a decision, every non-reverse move is scored by n vectorised NumPy rollouts of the exact game dynamics (walls,
body, apple respawn, hunger death) from the full state: Q(s, a) = mean discounted return (apple +1, death -1, per move
gamma, horizon moves, no bootstrap). The rollout policy is greedy toward the apple among the moves that don't die at
once (eps: a random such move). argmax Q is one step of policy improvement on that rollout policy. A diagnostic ceiling
for the critic, not part of the method: it replaces the TD error with the advantage of the move taken.
"""
import numpy as np

DIRS = ("left", "up", "right", "down")
DY = np.array([0, -1, 0, 1])
DX = np.array([-1, 0, 1, 0])


class MCOracle:
    def __init__(self, size, n=64, horizon=60, gamma=0.95, eps=0.1, seed=0, safe="decision", apple_gamma=None, apple_gain=1.0, death_gain=1.0):
        self.size, self.n, self.horizon, self.gamma, self.eps = int(size), int(n), int(horizon), float(gamma), float(eps)
        # apple_gamma (user 2026-12-25: Q biased towards collecting apples): the apples' own discount per move, below
        # gamma, so a sooner apple is worth clearly more than a later one; deaths keep gamma (dying stays the worst)
        self.apple_gamma = self.gamma if apple_gamma is None else float(apple_gamma)
        self.apple_gain = float(apple_gain)          # the worth of an apple
        # death_gain: the cost of a death; keep it >= apple_gain / (1 - apple_gamma) (the most any run of apples is
        # worth) so dying always outweighs apples and the biased planner stays perfect (user 2026-12-25)
        self.death_gain = float(death_gain)
        self.rng = np.random.default_rng(seed)
        if safe not in (None, "none", "decision", "rollouts", "both"):
            raise ValueError("mc_oracle safe: 'none', 'decision' (the escape check filters the scored moves), "
                             "'rollouts' (the rollout policy keeps an escape: rollouts don't kill themselves) or 'both'")
        self.safe = None if safe in (None, "none") else safe
        self.last_safe = {}

    def _escape(self, c, hy, hx, L):
        """Time-aware escape check after a move (c: the post-move lifetimes, the head's cell included): a flood fill
        from the head where a body cell of lifetime k is passable from depth k on (it has freed by then). Safe if the
        flood reaches a freed body cell (the snake can follow its tail) or covers at least L free cells."""
        B, S = c.shape[0], self.size
        F = np.zeros(c.shape, bool)
        F[np.arange(B), hy, hx] = True
        V = F.copy()
        reach = np.zeros(B, bool)
        for t in range(1, S * S + 1):
            D = np.zeros_like(F)
            D[:, 1:, :] |= F[:, :-1, :]
            D[:, :-1, :] |= F[:, 1:, :]
            D[:, :, 1:] |= F[:, :, :-1]
            D[:, :, :-1] |= F[:, :, 1:]
            N = D & ~V & (c <= t)
            reach |= (N & (c > 0)).any((1, 2))
            V |= N
            F = N
            if not F.any():
                break
        win = (c > 0).all((1, 2))                           # the move filled the board: the game is won
        return reach | win | (V.sum((1, 2)) - 1 >= L)

    def _after(self, c, ny, nx, ay, ax, length):
        """Post-move lifetimes for candidate heads (ny, nx) per batch row (in bounds): (c', grown length)."""
        eat = (ny == ay) & (nx == ax)
        c2 = np.where(eat[:, None, None], c, np.maximum(c - 1, 0))
        L2 = length + eat
        c2[np.arange(len(ny)), ny, nx] = L2
        return c2, L2

    def q_values(self, snake, apples, direction, steps_since):
        """{absolute direction index: Q} for the 3 non-reverse moves from this state."""
        S, n = self.size, self.n
        d0 = DIRS.index(direction)
        first = [d for d in range(4) if d != (d0 + 2) % 4] if len(snake) > 0 else list(range(4))
        B = len(first) * n
        L = len(snake)
        c = np.zeros((B, S, S), np.int32)                    # remaining lifetime of each body cell (0: free)
        for k, (y, x) in enumerate(snake):
            c[:, y, x] = L - k
        length = np.full(B, L, np.int32)
        hy = np.full(B, snake[0][0], np.int32)
        hx = np.full(B, snake[0][1], np.int32)
        if apples:
            ay = np.full(B, apples[0][0], np.int32)
            ax = np.full(B, apples[0][1], np.int32)
        else:
            ay = np.full(B, -100, np.int32)
            ax = np.full(B, -100, np.int32)
        cur = np.full(B, d0, np.int32)
        hunger = np.full(B, steps_since, np.int32)
        alive = np.ones(B, bool)
        ret = np.zeros(B)
        disc = 1.0
        disc_a = 1.0
        act0 = np.repeat(np.array(first, np.int32), n)
        bi = np.arange(B)
        for t in range(self.horizon):
            if not alive.any():
                break
            # candidate moves (all 4; the reverse acts as straight in the env, so it is just excluded)
            ny = hy[:, None] + DY[None, :]
            nx = hx[:, None] + DX[None, :]
            inb = (ny >= 0) & (ny < S) & (nx >= 0) & (nx < S)
            occ = np.where(inb, c[bi[:, None], np.clip(ny, 0, S - 1), np.clip(nx, 0, S - 1)], 99)
            ok = inb & (occ < 2)
            ok[bi, (cur + 2) % 4] = False
            if t > 0 and self.safe in ("rollouts", "both"):            # rollout policy: prefer moves that keep an escape
                cs = np.clip(ny, 0, S - 1), np.clip(nx, 0, S - 1)
                rows = np.repeat(bi, 4)
                c2, L2 = self._after(c[rows], cs[0].ravel(), cs[1].ravel(), ay[rows], ax[rows], length[rows])
                esc = self._escape(c2, cs[0].ravel(), cs[1].ravel(), L2).reshape(B, 4) & ok
                ok = np.where(esc.any(1)[:, None], esc, ok)
            if t == 0:
                a = act0
            else:
                dist = np.abs(ny - ay[:, None]) + np.abs(nx - ax[:, None])
                score = np.where(ok, -dist + 0.01 * self.rng.random((B, 4)), -1e9)
                greedy = score.argmax(1)
                rnd = np.where(ok, self.rng.random((B, 4)), -1.0).argmax(1)
                fallback = np.where(np.arange(4)[None, :] == (cur[:, None] + 2) % 4, -1.0,
                                    self.rng.random((B, 4))).argmax(1)
                any_ok = ok.any(1)
                a = np.where(self.rng.random(B) < self.eps, rnd, greedy)
                a = np.where(any_ok, a, fallback)
            ty, tx = ny[bi, a], nx[bi, a]
            dead = alive & ~ok[bi, a]
            ret[dead] -= self.death_gain * disc
            alive &= ~dead
            eat = alive & (ty == ay) & (tx == ax)
            move = alive & ~eat
            # no apple: every body cell ages by one (the tail frees); apple: the body grows (no ageing)
            c[move] = np.maximum(c[move] - 1, 0)
            length[eat] += 1
            ia = np.where(alive)[0]
            c[ia, ty[ia], tx[ia]] = length[ia]
            hy[alive], hx[alive], cur[alive] = ty[alive], tx[alive], a[alive]
            ret[eat] += self.apple_gain * disc_a
            hunger[move] += 1
            hunger[eat] = 0
            if eat.any():                                    # respawn on a random free cell (none: the board is full)
                ie = np.where(eat)[0]
                free = c[ie] == 0
                r = np.where(free, self.rng.random(free.shape), -1.0).reshape(len(ie), -1)
                k = r.argmax(1)
                full = ~free.reshape(len(ie), -1).any(1)
                ay[ie], ax[ie] = k // S, k % S
                alive[ie[full]] = False                      # won: the episode ends
            starve = alive & (hunger > S * S)
            ret[starve] -= self.death_gain * disc
            alive &= ~starve
            disc *= self.gamma
            disc_a *= self.apple_gamma
        q = ret.reshape(len(first), n).mean(1)
        self.last_safe = {}
        if self.safe in ("decision", "both"):                # the escape check on the scored moves themselves
            for d in first:
                y, x = snake[0][0] + DY[d], snake[0][1] + DX[d]
                if not (0 <= y < S and 0 <= x < S):
                    self.last_safe[d] = False
                    continue
                c1 = np.zeros((1, S, S), np.int32)
                for k, (by, bx) in enumerate(snake):
                    c1[0, by, bx] = L - k
                if c1[0, y, x] >= 2:
                    self.last_safe[d] = False
                    continue
                a1 = apples[0] if apples else (-100, -100)
                c2, L2 = self._after(c1, np.array([y]), np.array([x]), np.array([a1[0]]), np.array([a1[1]]),
                                     np.array([L]))
                self.last_safe[d] = bool(self._escape(c2, np.array([y]), np.array([x]), L2)[0])
        return dict(zip(first, q))

    def best(self, q):
        """The best moves: argmax Q among the safe moves (all moves when none is safe or safe is off)."""
        cand = [d for d in q if self.last_safe.get(d, True)] or list(q)
        m = max(q[d] for d in cand)
        return [d for d in cand if q[d] >= m - 1e-9]

    def signal(self, q, taken, mode="best", tol=1e-9):
        """The advantage of the move taken: "best" +1 if it is a best move else -1; "adv" Q(taken) - mean Q;
        "adv_max" Q(taken) - max Q."""
        d = DIRS.index(taken)
        if d not in q:
            return 0.0
        qs = np.array(list(q.values()))
        if mode == "best":
            return 1.0 if d in self.best(q) else -1.0
        if mode == "adv":
            return float(q[d] - qs.mean())
        if mode == "adv_max":
            return float(q[d] - qs.max())
        raise ValueError(f"mc_oracle signal: 'best', 'adv' or 'adv_max', not {mode!r}")


if __name__ == "__main__":     # the planner alone: its score on the env (score = apples, -1 at death, as in the CSV)
    import argparse
    import sys
    import time
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from envs.snake import SnakeEnv
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=5)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--rollouts", type=int, default=64)
    p.add_argument("--horizon", type=int, default=60)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--safe", default="decision")
    p.add_argument("--apple_gamma", type=float, default=None)
    p.add_argument("--apple_gain", type=float, default=1.0)
    p.add_argument("--death_gain", type=float, default=1.0)
    a = p.parse_args()
    env = SnakeEnv(size=a.size, visible_range=5, wait_inc=0)
    orc = MCOracle(a.size, a.rollouts, a.horizon, a.gamma, a.eps, safe=a.safe, apple_gamma=a.apple_gamma, apple_gain=a.apple_gain, death_gain=a.death_gain)
    scores, moves, t0 = [], 0, time.time()
    for ep in range(a.episodes):
        env.reset()
        score, done = 0.0, False
        while not done:
            q = orc.q_values(env.snake, env.apples, env.direction, env.steps_since_last_apple)
            best = orc.best(q)[0]
            _, r, done = env.step(best)
            score += r
            moves += 1
        scores.append(score)
    s = np.array(scores)
    print(f"size {a.size}: score {s.mean():.2f} +- {s.std() / np.sqrt(len(s)):.2f} (max {s.max():.0f}, "
          f"full board {np.mean(s >= a.size ** 2 - 1):.2f}), {1e3 * (time.time() - t0) / moves:.1f} ms/move")
