"""DoorKeyMNISTMemoryEnv: a grid world with doors labelled by MNIST digits (a memory task; from rl_mnist_game_eprop.py).
The MNIST training set is downloaded on first use."""
import cv2
import numpy as np

GRID_SIZE = 10
CELL_SIZE = 60
AGENT_COLOR = (50, 200, 50)
DOOR_COLOR_LOCKED = (120, 120, 120)
DOOR_COLOR_OPEN = (200, 50, 50)
REVEAL_COLOR = (200, 50, 50)
BG_COLOR = (50, 50, 50)

_MNIST = None


def _mnist(train=True):
    """(images, labels) of the MNIST training (or test) set, loaded once."""
    global _MNIST
    if _MNIST is None:
        import mnist
        mnist.datasets_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
        _MNIST = ((mnist.train_images(), mnist.train_labels()) if train
                  else (mnist.test_images(), mnist.test_labels()))
    return _MNIST


class DoorKeyMNISTMemoryEnv:
    """
    Observation (flattened):
        - Walls / doors:   10x10 = 100
        - Reveal cell:     10x10 = 100
        - MNIST image:     28x28 = 784
        Total: 984 dimensions
    """

    ACTIONS = ['left', 'up', 'right', 'down']

    def __init__(self, wait_inc=5, visible_range=5):
        self.wait_inc = wait_inc
        self.visible_range = visible_range
        self.reset()

    def reset(self):
        self.agent_pos = (
                np.random.randint(2, GRID_SIZE), 
                np.random.randint(0, GRID_SIZE)
            )
        self.current_digit = np.random.randint(0, GRID_SIZE)
        self.current_mnist = np.zeros((28, 28), dtype=np.uint8)

        self.reveal_pos = self.agent_pos
        while self.reveal_pos[0] == self.agent_pos[0] and self.reveal_pos[1] == self.agent_pos[1]:
            self.reveal_pos = (
                np.random.randint(2, GRID_SIZE), 
                np.random.choice([i for i in range(GRID_SIZE) 
                    if i != self.current_digit])
            )

        self.doors = [(0, i) for i in range(GRID_SIZE)]
        self.doors_locked = True
        self.correct_door = None

        self.done = False
        self.steps_since_reveal = 0
        self.wait_count = self.wait_inc
        self.visualizing_digit = False
        self.head_butts = 0
        self.no_move_count = 0
        self.digit_visualizations = 0

        self.sample_digit()

        return self.get_observation()

    # ------------------------------------------------------------ #
    #                         STEP                                 #
    # ------------------------------------------------------------ #
    def step(self, action):
        if self.done:
            raise RuntimeError("Episode done. Call reset().")

        # self.visualizing_digit = True
        # Handle wait period (no movement during wait)
        if self.wait_count > 0:
            self.wait_count -= 1
            return self.get_observation(), 0.0, False
        
        return self.get_observation(), 1.0 if self.current_digit == action else -1.0, True

        reward = 0.0
        dy, dx = [(0,-1),(-1,0),(0,1),(1,0),(0,0)][action]
        # if (dy, dx) == (0, 0):
        #     self.no_move_count += 1
        #     reward -= 0.05
        #     if self.no_move_count > 20:
        #         reward -= 1.0
        #         self.done = True

        ny = self.agent_pos[0] + dy
        nx = self.agent_pos[1] + dx

        self.steps_since_reveal += 1
        # Timeout penalty (too many steps after seeing digit)
        if self.steps_since_reveal > 25:
            reward -= 1.0
            self.done = True
            return self.get_observation(), reward, self.done

        # out of bounds
        if ny < 0 or ny >= GRID_SIZE or nx < 0 or nx >= GRID_SIZE:
            reward -= 1.0
            self.done = True
            return self.get_observation(), reward, self.done

        if (ny, nx) in self.doors and self.doors_locked:
            # self.done = True
            # reward -= 1.0
            return self.get_observation(), reward, self.done

        self.agent_pos = [ny, nx]

        # reveal zone
        if (ny, nx) == self.reveal_pos:
            if self.doors_locked:
                reward += 1.0
                self.steps_since_reveal = 0
                self.doors_locked = False
            if self.digit_visualizations < 3:
                self.digit_visualizations += 1
                self.sample_digit()
            self.visualizing_digit = True
        # door entry
        elif ny==1:
            self.sample_door_digit(nx)
            self.visualizing_digit = True
        else:
            self.current_mnist[:] = 0
            self.visualizing_digit = False

        if (ny, nx) in self.doors and not self.doors_locked:
            if nx == self.correct_door:
                reward += 1.0
            else:
                reward += 0.0
            self.done = True

        self.wait_count = self.wait_inc
        return self.get_observation(), reward, self.done

    # ------------------------------------------------------------ #
    #                         MNIST                                #
    # ------------------------------------------------------------ #
    def sample_digit(self):
        self.correct_door = self.current_digit
        self.doors_locked = False
        self.current_mnist = self.get_mnist_image(self.current_digit)

    def sample_door_digit(self, door_idx):
        self.current_mnist = self.get_mnist_image(door_idx)
    
    def get_mnist_image(self, digit):
        images, labels = _mnist()
        idx = np.random.choice(np.where(labels == digit)[0])
        # idx = np.where(labels == digit)[0][0]
        return images[idx].copy()

    # ------------------------------------------------------------ #
    #                      OBSERVATION                             #
    # ------------------------------------------------------------ #
    def get_observation(self):
        v = self.visible_range
        r = v // 2
        agent_y, agent_x = self.agent_pos

        obs = np.zeros((v, v, 3), dtype=np.float32)

        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                y = agent_y + dy
                x = agent_x + dx
                local_y = dy + r
                local_x = dx + r

                # Check walls (out of bounds)
                if y < 0 or y >= GRID_SIZE or x < 0 or x >= GRID_SIZE:
                    obs[local_y, local_x] = [100, 100, 100]
                    continue

                # Reveal button location
                if (y, x) == self.reveal_pos:
                    obs[local_y, local_x] = REVEAL_COLOR
                
                if (dy, dx) == (0, 0):
                    obs[local_y, local_x] = AGENT_COLOR

                # Doors
                if y == 0:
                    obs[local_y, local_x] = DOOR_COLOR_LOCKED
                    if not self.doors_locked:
                        if x != self.correct_door:
                            #obs[local_y, local_x] = DOOR_COLOR_OPEN
                            pass
                        else:
                            obs[local_y, local_x] = (255, 0, 0)

        mnist_channel = self.current_mnist.astype(np.float32)

        return (obs / 255.0, mnist_channel / 255.0)

    # ------------------------------------------------------------ #
    #                     VISUALIZATION                            #
    # ------------------------------------------------------------ #
    def img(self, scale=60):
        img = np.zeros((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8)
        img[:] = BG_COLOR

        for y, x in self.doors:
            if self.doors_locked:
                img[y, x] = DOOR_COLOR_LOCKED
            else:
                if x == self.correct_door:
                    img[y, x] = (255, 0, 0)
                else:
                    img[y, x] = DOOR_COLOR_OPEN

        ry, rx = self.reveal_pos
        img[ry, rx] = REVEAL_COLOR

        ay, ax = self.agent_pos
        img[ay, ax] = AGENT_COLOR

        img = cv2.resize(
            img,
            (GRID_SIZE * scale, GRID_SIZE * scale),
            interpolation=cv2.INTER_NEAREST
        )

        if self.visualizing_digit:
            mnist_size = int(scale*1.5)
            mnist_display = cv2.resize(self.current_mnist, (mnist_size, mnist_size),
                                      interpolation=cv2.INTER_NEAREST)
            mnist_display = cv2.cvtColor(mnist_display, cv2.COLOR_GRAY2BGR)
            
            border_size = GRID_SIZE//2
            mnist_display = cv2.copyMakeBorder(mnist_display, border_size, border_size, 
                                              border_size, border_size,
                                              cv2.BORDER_CONSTANT, value=(255, 255, 0))
            
            h, w = img.shape[:2]
            mh, mw = mnist_display.shape[:2]
            y_offset = max(0, h - mh - GRID_SIZE)
            x_offset = max(0, w - mw - GRID_SIZE)
            
            img[y_offset:y_offset+mh, x_offset:x_offset+mw] = mnist_display

        return img

    def render(self):
        cv2.imshow("Door-Key MNIST", self.img())

        mn = cv2.resize(self.current_mnist, (200, 200),
                        interpolation=cv2.INTER_NEAREST)
        mn = cv2.cvtColor(mn, cv2.COLOR_GRAY2BGR)
        cv2.imshow("MNIST Panel", mn)

        cv2.waitKey(1)

################### DEFINE MODEL ####################
#####################################################
CHECKPOINT_BOARD_SIZE = GRID_SIZE
CHECKPOINT_BOARD_SIZE_SAVE = None

CONNECTIVITY_TYPE = "toroidal"
WINDOW_EPISODES = 100

VISIBLE_RANGE = 5
SCALE = 1

WAIT_INC = 30

INPUT_C = 3

ENV_INPUT_SHAPE = (5, 5, INPUT_C)
MNIST_INPUT_SHAPE = (28, 28, 1)

NORMALIZATION_SHAPE = (10, 10, INPUT_C)

HIDDEN_E_SHAPE = (20, 20, INPUT_C)
HIDDEN_I_SHAPE = (15, 15, INPUT_C)

ENV_INPUT_SIZE = np.prod(ENV_INPUT_SHAPE)
MNIST_INPUT_SIZE = np.prod(MNIST_INPUT_SHAPE)

NUM_HIDDEN_E = np.prod(HIDDEN_E_SHAPE)
NUM_HIDDEN_I = np.prod(HIDDEN_I_SHAPE)

GAUSSIAN_TRACE_POLICY = False

SIGMA_IN = 0.1
SIGMA_H = 0.05

DESIRED_FAN_IN_IN = 100
DESIRED_FAN_IN_H1 = 100
DESIRED_FAN_IN_H2 = 100

FAN_IN_SCALE_IN = 0.25
