import torch

class ReplayMemory():
    def __init__(
            self, 
            max_deque_len=10000, 
            buffer=None, 
            state_dim: int = 8,
            device: torch.device | str = "cpu"
        ):
        
        self.max_len = max_deque_len
        self.device = device
        
        self.states = torch.zeros((max_deque_len, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros(max_deque_len, dtype=torch.long, device=device)
        self.rewards = torch.zeros(max_deque_len, dtype=torch.float32, device=device)
        self.new_states = torch.zeros((max_deque_len, state_dim), dtype=torch.float32, device=device)
        self.terminations = torch.zeros(max_deque_len, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

        if buffer is not None:
             self._init_from_buffer(buffer)


    def _init_from_buffer(
        self, 
        buffer: dict
    ) -> None:
        """Loads an existing buffer and fits it to the set buffer size"""

        input_size = int(buffer["size"])
        input_capacity = buffer["states"].shape[0]
        input_ptr = int(buffer["ptr"])
        src_device = buffer["states"].device

        if input_size < input_capacity:
            indices = torch.arange(0, input_size, device=src_device)
        else:
            indices = (torch.arange(input_size, device=src_device) + input_ptr) % input_capacity

        keep_len = min(input_size, self.max_len)
        indices = indices[-keep_len:]

        self.states[:keep_len] = buffer["states"][indices].to(self.device)
        self.actions[:keep_len] = buffer["actions"][indices].to(self.device)
        self.rewards[:keep_len] = buffer["rewards"][indices].to(self.device)
        self.new_states[:keep_len] = buffer["new_states"][indices].to(self.device)
        self.terminations[:keep_len] = buffer["terminations"][indices].to(self.device)

        self.size = keep_len
        self.ptr = keep_len % self.max_len

    
    @property
    def buffer(
        self
    ) -> dict:
        """Returns memory as a dictionary of tensors for torch.save()."""
        
        return {
            "states": self.states,
            "actions": self.actions,
            "rewards": self.rewards,
            "new_states": self.new_states,
            "terminations": self.terminations,
            "ptr": self.ptr,
            "size": self.size,
        }

    @buffer.setter
    def buffer(
        self, 
        buffer: dict
    ) -> None:
        """Sets memory using a saved buffer dictionary, respecting self.max_len."""
        self.states.zero_()
        self.actions.zero_()
        self.rewards.zero_()
        self.new_states.zero_()
        self.terminations.zero_()
        self.ptr = 0
        self.size = 0

        self._init_from_buffer(buffer)

    
    def append(
            self, 
            transition
        ) -> None:
            """saves/overwrites (state, action, reward, new_state, terminated) into row `self.ptr`."""

            state, action, reward, new_state, terminated = transition

            self.states[self.ptr] = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            self.actions[self.ptr] = action
            self.rewards[self.ptr] = reward
            self.new_states[self.ptr] = torch.as_tensor(new_state, dtype=torch.float32, device=self.device)
            self.terminations[self.ptr] = float(terminated)

            self.ptr = (self.ptr + 1) % self.max_len
            self.size = min(self.size + 1, self.max_len)


    def sample(
            self, 
            sample_size: int
        ) -> tuple[torch.Tensor, ...]:
        """Picks random indices and slices all 5 tensors at once on `self.device`."""
        
        indices = torch.randint(0, self.size, (sample_size,), device=self.device)

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.new_states[indices],
            self.terminations[indices],
        )

    
    def len(
            self
        ) -> int:
        """Returns number of stored transitions."""

        return self.size