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
        
        if buffer is not None:
            self.states = buffer["states"].to(device)
            self.actions = buffer["actions"].to(device)
            self.rewards = buffer["rewards"].to(device)
            self.new_states = buffer["new_states"].to(device)
            self.terminations = buffer["terminations"].to(device)
            self.ptr = buffer["ptr"]
            self.size = buffer["size"]
        else:
            self.states = torch.zeros((max_deque_len, state_dim), dtype=torch.float32, device=device)
            self.actions = torch.zeros(max_deque_len, dtype=torch.long, device=device)
            self.rewards = torch.zeros(max_deque_len, dtype=torch.float32, device=device)
            self.new_states = torch.zeros((max_deque_len, state_dim), dtype=torch.float32, device=device)
            self.terminations = torch.zeros(max_deque_len, dtype=torch.float32, device=device)
            self.ptr = 0
            self.size = 0

    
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
    ):
        """Sets memory using a saved buffer dictionary."""
        
        self.states = buffer["states"].to(self.device)
        self.actions = buffer["actions"].to(self.device)
        self.rewards = buffer["rewards"].to(self.device)
        self.new_states = buffer["new_states"].to(self.device)
        self.terminations = buffer["terminations"].to(self.device)
        self.ptr = buffer["ptr"]
        self.size = buffer["size"]

    
    def append(
            self, 
            transition
        ):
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