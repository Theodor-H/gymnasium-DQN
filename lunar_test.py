import numpy as np
import torch
import gymnasium as gym
from dqn_network import DQN
from experience_replay import ReplayMemory
import yaml

class Agent:
    def __init__(self, hyperparameter_set='LunarLander1'):
        with open('hyperparameters.yml', 'r') as file:
            hyperparameter_sets = yaml.safe_load(file)
            hyperparameters = hyperparameter_sets[hyperparameter_set]
        
        self.gym_env = hyperparameters['env_id']
        self.replay_memory_size = hyperparameters['replay_memory_size']
        self.sample_batch_size = hyperparameters['sample_batch_size']
        self.epsilon_init = hyperparameters['epsilon_init']
        self.epsilon_decay = hyperparameters['epsilon_decay']
        self.epsilon_min = hyperparameters['epsilon_min']

        self.epsilon_history = []

        self.network = DQN(
            state_dim=gym.make(self.gym_env).observation_space.shape[0], 
            action_dim=gym.make(self.gym_env).action_space.n
        )

    def run(self, train=True, render=True, episodes=100):
        env = gym.make(self.gym_env, render_mode='human' if render else None)

        if train:
            replay_memory = ReplayMemory(self.replay_memory_size)

            epsilon = self.epsilon_init
        
        for i in range(episodes):
            state, _ = env.reset()
            episode_reward = 0
            if i % 500 == 0 and i > 0:
                print(f"episode: {i}")

            for _ in range(500):
                if train and np.random.rand() < epsilon:
                    action = env.action_space.sample()
                else:
                    action = self.network(state).argmax()

                new_state, reward, terminated, truncated, info = env.step(action)

                episode_reward += reward

                if train:
                    replay_memory.append((state, action, reward, new_state, truncated or terminated))
                
                state = new_state

                if terminated or truncated:
                    break
            
            epsilon = np.max(np.multiply(epsilon, self.epsilon_decay), self.epsilon_min)
            self.epsilon_history.append(epsilon)

        env.close()


if __name__ == "__main__":
    lunar = Agent()
    lunar.run(train=True, render=False, episodes=10000)
    lunar.run(train=True, render=True, episodes=10)