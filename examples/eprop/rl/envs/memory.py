"""MemoryEnv: a wrapper that hides the apple once the snake's head is within `hidden_radius` of it."""
import numpy as np

class MemoryEnv:
    """Snake with a disappearing apple: the apple is visible to the agent while it is farther than `hidden_radius`
    from the head. Once the head gets within that radius the apple is removed from the observation (it stays on the
    board and can still be eaten). The view is centred on the head, so the agent has to remember where the apple was
    and track how its own moves shift it. Larger radius = more memory needed.

    metric: 'manhattan' | 'chebyshev' | 'euclidean'"""

    def __init__(self, env, hidden_radius=3, metric="manhattan"):
        self.env = env
        self.hidden_radius = hidden_radius
        self.metric = metric

    def __getattr__(self, name):
        return getattr(self.env, name)

    def __setattr__(self, name, value):
        if name in ("wait_count",):
            setattr(self.env, name, value)
        else:
            object.__setattr__(self, name, value)

    def _head(self):
        # ADAPT: head may be snake[0], snake[-1], env.head, ...
        return np.asarray(self.env.snake[0], dtype=float)

    def _distance(self, apple):
        d = np.asarray(apple, dtype=float) - self._head()
        if self.metric == "manhattan":
            return np.abs(d).sum()
        if self.metric == "chebyshev":
            return np.abs(d).max()
        if self.metric == "euclidean":
            return np.sqrt((d ** 2).sum())
        raise ValueError(f"unknown metric {self.metric}")

    def _visible_apples(self):
        # visible only OUTSIDE the radius
        return [a for a in self.env.apples if self._distance(a) > self.hidden_radius]

    @property
    def hidden(self):
        return len(self.env.apples) > 0 and len(self._visible_apples()) == 0

    def get_local_img_observation(self):
        saved = self.env.apples
        self.env.apples = self._visible_apples()
        try:
            return self.env.get_local_img_observation()
        finally:
            self.env.apples = saved

    def reset(self):
        self.env.reset()
        return self.get_local_img_observation()

    def step(self, action):
        _, reward, done = self.env.step(action)
        return self.get_local_img_observation(), reward, done

    def board_img(self, scale=10):
        return self.env.img(scale=scale)

    def img(self, scale=10):
        import cv2
        board = self.env.img(scale=scale)
        h = board.shape[0]
        view = cv2.resize((np.clip(self.get_local_img_observation(), 0, 1) * 255).astype(np.uint8), (h, h),
                          interpolation=cv2.INTER_NEAREST)
        frame = np.concatenate([board, np.full((h, 4, 3), 255, np.uint8), view], axis=1)
        header = np.zeros((20, frame.shape[1], 3), np.uint8)
        cv2.putText(header, f"apple {'hidden' if self.hidden else 'visible'}",
                    (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        return np.concatenate([header, frame], axis=0)