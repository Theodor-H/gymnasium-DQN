from collections import deque
import numpy as np
import random

class ReplayMemory():
    def __init__(self, max_deque_len=10000, seed=None):
        self.memory = deque([], maxlen=max_deque_len)

        if seed is not None:
            np.random.seed = seed
    
    def append(self, transition): #(s, a, r, s', done), (state, action taken, reward recieved, new state, episode ended)
        self.memory.append(transition)

    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)
    
    def len(self):
        return len(self.memory)