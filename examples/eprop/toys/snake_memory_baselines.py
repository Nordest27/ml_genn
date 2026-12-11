"""Score baselines for memory snake (rl/envs/memory.py over rl/envs/snake.py; the runs use board 5, hidden_radius 3
manhattan): score = apples - 1 per episode (death or starvation after size^2 moves without an apple: -1).
2026-12-11, board 5 radius 3, 5000 episodes: random -0.80, random never dying 1.42, greedy while the apple is
visible else random safe (no memory) 3.29, greedy always knowing the apple 11.69.
Usage: python snake_memory_baselines.py size radius"""
import sys, random
import numpy as np
sys.path.insert(0, "/mnt/c/Users/norde/Projects/ml_genn/examples/eprop")
from rl.envs.snake import SnakeEnv
from rl.envs.memory import MemoryEnv
DIRS = ['left', 'up', 'right', 'down']
OPP = {'up': 'down', 'down': 'up', 'left': 'right', 'right': 'left'}
MOV = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}

def nxt(env, a):
    d = DIRS[a]
    if OPP[env.direction] == d: d = env.direction
    y, x = env.snake[0]; dy, dx = MOV[d]
    return (y + dy, x + dx)

def safe(env, a):
    y, x = nxt(env, a); n = env.size
    if not (0 <= y < n and 0 <= x < n): return False
    body = env.snake[:-1]
    return (y, x) not in body

def run(policy, size, radius, eps, seed):
    random.seed(seed); np.random.seed(seed)
    base = SnakeEnv(size=size, visible_range=5, wait_inc=0)
    env = MemoryEnv(base, hidden_radius=radius)
    scores, lens = [], []
    for _ in range(eps):
        env.reset(); base.wait_count = 0; total, steps, done = 0.0, 0, False
        while not done:
            acts = [a for a in range(4) if safe(base, a)] or list(range(4))
            if policy == "random":
                a = random.choice(range(4))
            elif policy == "random_safe":
                a = random.choice(acts)
            else:
                vis = env._visible_apples() if policy == "greedy_visible" else base.apples
                if vis:
                    ay, ax = vis[0]
                    dist = lambda a: abs(nxt(base, a)[0] - ay) + abs(nxt(base, a)[1] - ax)
                    m = min(dist(a) for a in acts); a = random.choice([a for a in acts if dist(a) == m])
                else:
                    a = random.choice(acts)
            _, r, done = env.step(a); base.wait_count = 0
            total += r; steps += 1
        scores.append(total); lens.append(steps)
    s = np.array(scores)
    return s.mean(), s.std() / np.sqrt(len(s)), np.mean(lens)

if __name__ == "__main__":
    size, radius = int(sys.argv[1]), int(sys.argv[2])
    for pol in ("random", "random_safe", "greedy_visible", "greedy_oracle"):
        m, se, L = run(pol, size, radius, 5000, 0)
        print(f"{pol:15s} score {m:6.2f} +- {se:.2f}   moves/episode {L:6.1f}")
