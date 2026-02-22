import numpy as np
import torch
from torch import nn
import gymnasium as gym
from dqn_network import DQN
from experience_replay import ReplayMemory
import yaml

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Agent:
    def __init__(self, hyperparameter_set):
        with open('hyperparameters.yml', 'r') as file:
            hyperparameter_sets = yaml.safe_load(file)
            hyperparameters = hyperparameter_sets[hyperparameter_set]
        
        self.gym_env = hyperparameters['env_id'] #enviroment to start
        self.replay_memory_size = hyperparameters['replay_memory_size'] #replay memory deque size
        self.sample_batch_size = hyperparameters['sample_batch_size'] #learning sample batch size
        self.epsilon_init = hyperparameters['epsilon_init'] # initial epsilon value
        self.epsilon_decay = hyperparameters['epsilon_decay'] # epsilon decay rate
        self.epsilon_min = hyperparameters['epsilon_min'] # minimum epsilon
        self.network_sync_rate = hyperparameters['network_sync_rate'] # steps until networks sync
        self.learning_rate_a = hyperparameters['learning_rate_a'] # alpha
        self.discount_factor_g = hyperparameters['discount_factor_g'] # gamma

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.epsilon_history = []

        self.policy_network = DQN(
            state_dim=gym.make(self.gym_env).observation_space.shape[0], 
            action_dim=gym.make(self.gym_env).action_space.n
        ).to(device)
    

    def optimize(self, batch, policy_dqn, target_dqn):
        for state, action, reward, new_state, terminated in batch:
            if terminated:
                target = reward
            else:
                with torch.no_grad():
                    target_q = reward + self.discount_factor_g * target_dqn(new_state).max()
            
            current_q = policy_dqn(state)[action]

            loss = self.loss_fn(current_q, target_q)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


    def run(self, train=True, render=True, episodes=100):
        env = gym.make(self.gym_env, render_mode='human' if render else None)

        if train:
            replay_memory = ReplayMemory(self.replay_memory_size)

            epsilon = self.epsilon_init

            target_network = DQN(
                state_dim=gym.make(self.gym_env).observation_space.shape[0], 
                action_dim=gym.make(self.gym_env).action_space.n
            ).to(device)
            target_network.load_state_dict(self.policy_network.state_dict())

            step_counter = 0

            self.optimizer = torch.optim.Adam(self.policy_network.parameters(), lr=self.learning_rate_a)

        for episode in range(episodes):
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            episode_reward = 0

            if episode % 500 == 0 and episode > 0: #remove later
                print(f"episode: {episode}")

            for _ in range(500):
                if train and np.random.rand() < epsilon:
                    action = env.action_space.sample()
                else:
                    with torch.no_grad():
                        action = self.policy_network(state.unsqueeze(dim=0)).squeeze().argmax()

                new_state, reward, terminated, truncated, info = env.step(action.item())

                episode_reward += reward

                new_state = torch.tensor(new_state, dtype=torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)

                if train:
                    replay_memory.append((state, action, reward, new_state, truncated or terminated))
                    step_counter += 1
                
                state = new_state

                if terminated or truncated:
                    break
            
            if train:
                epsilon = np.maximum(np.multiply(epsilon, self.epsilon_decay), self.epsilon_min)
                self.epsilon_history.append(epsilon)

                if replay_memory.len() > self.sample_batch_size: #changed to .len from len()
                    sample_batch = replay_memory.sample(self.sample_batch_size)
                    self.optimize(sample_batch, self.policy_network, target_network)

                    if step_counter > self.network_sync_rate:
                        target_network.load_state_dict(self.policy_network.state_dict())
                        step_counter = 0

        env.close()


if __name__ == "__main__":
    lunar = Agent('LunarLander1')
    lunar.run(train=True, render=False, episodes=10000)
    print(input('enter to continue'))
    lunar.run(train=True, render=True, episodes=10)