"""ContinuousFoodEnv: Snake-like foraging with a continuous heading (from continuous_food.py)."""
import cv2
import numpy as np


class ContinuousFoodEnv:

    def __init__(self, size=1.0, visible_range=5, scale=1, wait_inc=5, inp_shape=(5,5,3)):

        self.world_size = size
        self.visible_range = visible_range
        self.scale = scale
        self.wait_inc = wait_inc
        self.inp_shape = inp_shape

        self.agent_radius = 0.08
        self.food_radius = 0.08
        self.max_speed = 0.5

        self.reset()

    # ---------------------------------------------------------

    def reset(self):

        self.agent_pos = np.random.rand(2) * self.world_size
        self.food_pos = np.random.rand(2) * self.world_size
        self.velocity = np.zeros(2)

        self.done = False
        self.wait_count = self.wait_inc
        self.steps = 0

        self.prev_dist = np.linalg.norm(self.agent_pos - self.food_pos)

        return self.get_local_img_observation()

    # ---------------------------------------------------------
    def step(self, action_vec):

        if self.done:
            raise Exception("reset needed")
        
        self.velocity = np.array(list(map(lambda x: np.sign(x)*min(abs(x), self.max_speed), self.velocity*0.5 + action_vec)))

        self.agent_pos += self.velocity
        """
        # ----- border collision
        if (
            self.agent_pos[0] < 0.0 or
            self.agent_pos[0] > self.world_size or
            self.agent_pos[1] < 0.0 or
            self.agent_pos[1] > self.world_size
        ):
            reward = -1.0
            self.done = True
            return self.get_local_img_observation(), reward, self.done
        """
        self.agent_pos = np.clip(self.agent_pos, 0, self.world_size)

        dist = np.linalg.norm(self.agent_pos - self.food_pos)

        reward =  0.0
        if dist < (self.agent_radius + self.food_radius):
            reward += 1.0
            self.food_pos = np.random.rand(2) * self.world_size

        self.prev_dist = dist

        self.steps += 1
        if self.steps > 100:
            self.done = True

        return self.get_local_img_observation(), reward, self.done

    # ---------------------------------------------------------
    def get_local_img_observation(self):

        img = self.local_img(scale=self.scale)

        return cv2.resize(
            img,
            (self.inp_shape[0], self.inp_shape[1]),
            interpolation=cv2.INTER_LINEAR
        )

    # ---------------------------------------------------------
    def img(self, scale=20):

        H = W = 100

        img = np.zeros((H, W, 3), dtype=np.float32)

        ys = np.linspace(0, self.world_size, H)
        xs = np.linspace(0, self.world_size, W)

        Y, X = np.meshgrid(ys, xs, indexing="ij")

        # ----- agent (green)
        d2 = (X - self.agent_pos[0])**2 + (Y - self.agent_pos[1])**2
        agent_blob = np.exp(-d2/(2*self.agent_radius**2))

        # ----- apple (red)
        d2f = (X - self.food_pos[0])**2 + (Y - self.food_pos[1])**2
        food_blob = np.exp(-d2f/(2*self.food_radius**2))

        img[...,1] = agent_blob
        img[...,2] = food_blob

        # ----- border frame (white)
        bw = 3
        img[:bw,:,:] = 0.2
        img[-bw:,:,:] = 0.2
        img[:,:bw,:] = 0.2
        img[:,-bw:,:] = 0.2

        img = (img * 255).astype(np.uint8)

        return cv2.resize(
            img,
            (H*scale, W*scale),
            interpolation=cv2.INTER_NEAREST
        )
    
    def local_img(self, scale=10):
        v = self.visible_range
        S = v * scale  # resolution

        img = np.zeros((S, S, 3), dtype=np.float32)

        yy, xx = np.mgrid[0:S, 0:S]

        # scale velocity so max shift ~ half a cell
        vel_scale = (S / self.visible_range) * 0.5
        shift_x = self.velocity[0] * vel_scale  # right positive
        shift_y = self.velocity[1] * vel_scale  # up positive

        # ===== agent position in pixel space (shifted by velocity)
        agent_px = S // 2 - shift_x
        agent_py = S // 2 - shift_y

        # ===== map pixels → relative to agent
        rel_x = (xx - agent_px) / S * self.visible_range
        rel_y = (yy - agent_py) / S * self.visible_range

        world_x = self.agent_pos[0] + rel_x
        world_y = self.agent_pos[1] + rel_y

        # ===== WALLS (finite outline)
        thickness_px = 1.0
        thickness = thickness_px * (self.visible_range / S)

        inside_y = (world_y >= 0.0) & (world_y <= self.world_size)
        inside_x = (world_x >= 0.0) & (world_x <= self.world_size)

        left_wall   = (world_x < 0.0) & (world_x > -thickness) & inside_y
        right_wall  = (world_x > self.world_size) & (world_x < self.world_size + thickness) & inside_y
        bottom_wall = (world_y < 0.0) & (world_y > -thickness) & inside_x
        top_wall    = (world_y > self.world_size) & (world_y < self.world_size + thickness) & inside_x

        wall_mask = left_wall | right_wall | bottom_wall | top_wall
        img[wall_mask] = [0.4, 0.4, 0.4]

        # ===== AGENT (continuous blob)
        px = xx - agent_px
        py = yy - agent_py
        agent_sigma = scale * 0.5
        d2_agent = px**2 + py**2
        agent = np.exp(-d2_agent / (2 * agent_sigma**2))

        # ===== FOOD (continuous)
        fx = (self.food_pos[0] - self.agent_pos[0]) / self.visible_range * S
        fy = (self.food_pos[1] - self.agent_pos[1]) / self.visible_range * S
        d2_food = (px - fx)**2 + (py - fy)**2
        food_sigma = scale * 0.5
        food = np.exp(-d2_food / (2 * food_sigma**2))

        # ===== compose
        img[..., 1] += agent * 0.8   # green
        img[..., 2] += food * 0.9    # red

        img = np.clip(img, 0.0, 1.0)
        return (img * 255).astype(np.uint8)
################### DEFINE MODEL ####################
#####################################################
