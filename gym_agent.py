from dqn_network import DQN # 1. add tqdm progress bar
from replay_memory_class import ReplayMemory # 2. make main.py with current name main loop
from pathlib import Path # 3. replace this files name main loop with checks
from tqdm import tqdm
import gymnasium as gym
import numpy as np
import argparse
import yaml
import os
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#device = "cpu"
save_path = Path("saved-agents")


class Agent:
    def __init__(
            self, 
            hyperparameter_yaml_path: str = "hyperparameters.yaml",
            hyperparameter_set: None | str = None, 
            model_save_name: None | str = None
        ):

        self.hyperparameter_yaml_path = hyperparameter_yaml_path
        self.loss_fn = torch.nn.SmoothL1Loss()

        self.epsilon_history = []   # epsilon history per episode
        self.reward_history = []    # reward history per episode
        self.grad_history = []      # average gradient per episode

        self.optimizer = None
        self.replay_memory = None
        self.step_counter = None

        if model_save_name is None:
            self._load_hyperparameters(hyperparameter_set)
        else:
            self.load(model_save_name)


    def _load_hyperparameters(self, hyperparameter_set: None | str = None) -> None:
        with open(Path(self.hyperparameter_yaml_path), 'r') as file:
            hyperparameter_sets = yaml.safe_load(file)
            
            if hyperparameter_set is None:
                hyperparameter_set = next(iter(hyperparameter_sets))

            hyperparameters = hyperparameter_sets[hyperparameter_set]

        self.hyperparameter_name = hyperparameter_set

        self.gym_env = hyperparameters['env_id']                                    # environment to start
        self.replay_memory_size = hyperparameters['replay_memory_size']             # replay memory deque size
        self.mini_batch_size = hyperparameters['mini_batch_size']                   # learning mini batch size
        self.train_frequency = hyperparameters["train_frequency"]                   # steps per gradient updates
        self.epsilon_init = hyperparameters['epsilon_init']                         # initial epsilon value
        self.epsilon_decay = hyperparameters['epsilon_decay']                       # epsilon decay rate
        self.epsilon_min = hyperparameters['epsilon_min']                           # minimum epsilon
        self.network_sync_rate = hyperparameters['network_sync_rate']               # steps until networks sync
        self.learning_rate_a = hyperparameters['learning_rate_a']                   # alpha
        self.gradient_clipping = hyperparameters['gradient_clipping']               # gradient clipping
        self.discount_factor_g = hyperparameters['discount_factor_g']               # gamma
        self.save_episode_frequency = hyperparameters['save_episode_frequency']     # episodes between auto save
        self.network_hidden_dimension = hyperparameters["network_hidden_dimension"] # hidden layer dimension
        self.network_layers = hyperparameters["network_layers"]                     # number of layers (including input and output)

        temp_env = gym.make(self.gym_env)
        self.state_dim = temp_env.observation_space.shape[0]
        action_dim = temp_env.action_space.n
        temp_env.close()

        self.policy_network = DQN(
            state_dim=self.state_dim, 
            action_dim=action_dim,
            hidden_dim=self.network_hidden_dimension,
            num_layers=self.network_layers
        ).to(device)

        self.target_network = DQN(
            state_dim=self.state_dim, 
            action_dim=action_dim,
            hidden_dim=self.network_hidden_dimension,
            num_layers=self.network_layers
        ).to(device)
        self.target_network.load_state_dict(self.policy_network.state_dict())

        self.total_params = sum(p.numel() for p in self.policy_network.parameters())


    def _sync_grad_history(
            self
        ):
        """Pads grad_history with NaNs to match reward_history length."""

        missing = len(self.reward_history) - len(self.grad_history)
        if missing > 0:
            self.grad_history.extend([float('nan')] * missing)


    def save(
            self, 
            save_name: str | None = None
        ):
        """Saves under the hyperparameter_set name if no name is given."""
        
        os.makedirs(save_path, exist_ok=True)
        file_path = save_path / (f"{save_name}.pt" if save_name is not None else f"{self.hyperparameter_name}.pt")

        if self.optimizer is None: #check logic
            raise ValueError("You must train the model before saving it.")

        if self.grad_history:
            self._sync_grad_history()

        save_dict = {'policy_network': self.policy_network.state_dict(),
                     'target_network': self.target_network.state_dict(),
                     'optimizer': self.optimizer.state_dict(),
                     'replay_memory_buffer': self.replay_memory.buffer,
                     'epsilon_history': self.epsilon_history,
                     'step_counter': self.step_counter,
                     'reward_history': self.reward_history,
                     'grad_history': self.grad_history,
                     'hyperparameter_name': self.hyperparameter_name}

        torch.save(save_dict, file_path)

        return self
    

    def load(
            self, 
            save_name: str | None = None,
            load_hyperparams: bool = True
        ):
        """Loads the hyperparameter_set name if no name is given."""

        file_path = save_path / (f"{save_name}.pt" if save_name is not None else f"{self.hyperparameter_name}.pt")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"There is not save file at: {file_path}")

        save_dict = torch.load(file_path, map_location=device, weights_only=False) #weights_only=False since the checkpoint is constructed here

        self._load_hyperparameters(save_dict['hyperparameter_name'])

        self.optimizer = torch.optim.Adam(self.policy_network.parameters(), lr=self.learning_rate_a)
        
        self.policy_network.load_state_dict(save_dict['policy_network'])
        self.target_network.load_state_dict(save_dict['target_network'])
        self.optimizer.load_state_dict(save_dict['optimizer'])
        self.replay_memory = ReplayMemory(
            max_deque_len=self.replay_memory_size, 
            buffer=save_dict.get('replay_memory_buffer', None), 
            state_dim=self.state_dim, 
            device=device
        )
        self.epsilon_history = save_dict.get('epsilon_history', [])
        self.step_counter = save_dict.get('step_counter', 0)
        self.reward_history = save_dict.get('reward_history', [])
        self.grad_history = save_dict.get('grad_history', [])

        return self


    def optimize(
            self, 
            batch: tuple, 
            policy_dqn: DQN, 
            target_dqn: DQN,
            return_avg_grad: bool = False
        ):
        """The part of the code that actually updates model weights."""

        states, actions, rewards, new_states, terminations = batch

        with torch.no_grad():
            next_actions = policy_dqn(new_states).argmax(dim=1)
            next_q = target_dqn(new_states).gather(1, next_actions.unsqueeze(1)).squeeze()
            target_q = rewards + (1 - terminations) * self.discount_factor_g * next_q

        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()

        if return_avg_grad is True:
            grads = [p.grad for p in self.policy_network.parameters() if p.grad is not None]
            avg_grad = (sum(torch._foreach_norm(grads, ord=1)) / self.total_params).item()

        if self.gradient_clipping is not None:
            torch.nn.utils.clip_grad_value_(self.policy_network.parameters(), clip_value=self.gradient_clipping)

        self.optimizer.step()

        if return_avg_grad is True:
            return avg_grad


    def run( # separate episode reward list and append the entirety in the end if train
            self, 
            train: bool = True, 
            render: bool = True, 
            episodes: int = 100, 
            auto_save: bool = True, 
            tqdm_bar: bool = True,
            tqdm_update_frequency: int = 250,
            save_grads: bool = False
        ) -> list:
        """Runs the model, either for training or for oservation."""
        
        env = gym.make(self.gym_env, render_mode='human' if render else None)

        episode_rewards = []

        if tqdm_bar:
            progress_bar = tqdm(total=episodes, desc="Training" if train else "Evaluating")

        if train:
            if self.replay_memory is None:
                self.replay_memory = ReplayMemory(max_deque_len=self.replay_memory_size, buffer=None, state_dim=self.state_dim, device=device)
            
            if self.optimizer is None:
                self.optimizer = torch.optim.Adam(self.policy_network.parameters(), lr=self.learning_rate_a)

            epsilon = self.epsilon_init if len(self.epsilon_history) < 1 else self.epsilon_history[-1]

            if self.step_counter is None:
                self.step_counter = 0

            if save_grads:
                self._sync_grad_history()

        for episode in range(episodes):
            state, _ = env.reset()

            episode_reward = 0

            if tqdm_bar and (episode + 1) % tqdm_update_frequency == 0 and episode > 0:
                progress_bar.update(tqdm_update_frequency)

            if save_grads:
                avg_ep_grad = optim_ep_steps = 0

            for _ in range(1000):
                if train and np.random.rand() < epsilon:
                    action = env.action_space.sample()
                else:
                    with torch.inference_mode():
                        state_tensor = torch.from_numpy(state).float().to(device).unsqueeze(0)
                        action = self.policy_network(state_tensor).argmax(dim=1).item()

                new_state, reward, terminated, truncated, info = env.step(action)

                episode_reward += reward

                if train:
                    self.replay_memory.append((state, action, reward, new_state, terminated))
                    self.step_counter += 1

                    if self.replay_memory.len() > self.mini_batch_size * 50 and self.step_counter % self.train_frequency == 0:
                        sample_batch = self.replay_memory.sample(self.mini_batch_size)

                        if not save_grads:
                            self.optimize(
                                batch=sample_batch, 
                                policy_dqn=self.policy_network, 
                                target_dqn=self.target_network, 
                                return_avg_grad=False
                            )
                        else:
                            optim_ep_steps += 1
                            avg_ep_grad += self.optimize(
                                batch=sample_batch, 
                                policy_dqn=self.policy_network, 
                                target_dqn=self.target_network, 
                                return_avg_grad=True
                            )

                    if self.step_counter > self.network_sync_rate:
                        self.target_network.load_state_dict(self.policy_network.state_dict())
                        self.step_counter = 0
                
                state = new_state

                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)
            
            if train:
                epsilon = np.maximum(np.multiply(epsilon, self.epsilon_decay), self.epsilon_min)
                self.epsilon_history.append(epsilon)
                self.reward_history.extend(episode_rewards)

                if save_grads:
                    self.grad_history.append(avg_ep_grad / optim_ep_steps if optim_ep_steps > 0 else float('nan'))

                if auto_save and (episode + 1) % self.save_episode_frequency == 0:
                    self.save()

        if tqdm_bar:
            remainder = episodes % tqdm_update_frequency
            if remainder > 0:
                progress_bar.update(remainder)
            progress_bar.close()

        env.close()

        if self.grad_history and not save_grads:
            self._sync_grad_history()

        return episode_rewards


def main():
    parser = argparse.ArgumentParser(description="Run the model, with or without training")

    with open("hyperparameters.yaml", "r") as f:
        default_hyperparams = next(iter(yaml.safe_load(f)))

    parser.add_argument(
        "--preset-name",
        default=default_hyperparams,
        type=str,
        help="Name of the yaml dict to load the hyperparameters from"
    )

    parser.add_argument(
        "--weight-init",
        default=None,
        type=str,
        help="Gives the optional ability to initialize weights from a trained model other than the preset-name model"
    )

    parser.add_argument(
        "--train",
        default=False,
        action="store_true",
        help="Wether to train the model or not"
    )

    parser.add_argument(
        "--render",
        default=False,
        action="store_true",
        help="Wether to render the model while it is running or not"
    )

    parser.add_argument(
        "--auto-save",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Wether to disable periodic auto-saves while training (no saving at all)"
    )

    parser.add_argument(
        "--scratch",
        default=False,
        action="store_true",
        help="Wether to initialize a model from scratch or load the saved model weights"
    )

    parser.add_argument(
        "--save-grads",
        default=False,
        action="store_true",
        help="Whether to record average gradient magnitudes per episode"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Amount of episodes for the model to run"
    )

    args = parser.parse_args()
    run_kwargs = vars(args)
    preset_name = run_kwargs.pop("preset_name")
    scratch = run_kwargs.pop("scratch")
    model_weights = run_kwargs.pop("weight_init")

    agent = Agent(preset_name)

    if scratch is False:
        agent.load(save_name=model_weights, load_hyperparams=False)

    agent.run(**run_kwargs)


if __name__ == "__main__":
    main()