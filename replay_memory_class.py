from collections import deque
import numpy as np
import random

class ReplayMemory():
    def __init__(
            self, 
            max_deque_len=10000, 
            buffer=None, 
            seed=None
        ):
        
        self.memory = deque([], maxlen=max_deque_len)

        if seed is not None:
            np.random.seed = seed
        
        if buffer is not None:
            buffer = buffer
    
    @property
    def buffer(
            self
        ):
        """returns memory as list"""

        return list(self.memory)
    
    @buffer.setter
    def buffer(
            self, 
            buffer: list
        ):
        """sets memory using list"""

        self.memory = deque(buffer, maxlen=self.memory.maxlen)
    
    def append(
            self, 
            transition
        ): #(s, a, r, s', done), (state, action taken, reward recieved, new state, episode ended)
        """appends to memory"""

        self.memory.append(transition)

    def sample(
            self, 
            sample_size
        ):
        """returns a random sample of size {sample_size}"""

        return random.sample(self.memory, sample_size)
    
    def len(
            self
        ):
        """returns length of memory"""
        
        return len(self.memory)