import pandas as pd
from pathlib import Path
from gym_agent import Agent

save_path = Path("saved-agents")


def benchmark(
        episodes: int = 1000,
        model: None | str = None,
) -> pd.DataFrame:
    """benchmarks models and saves results. Runs on all saved models if model is None"""

    agent = Agent()

    if model is not None:
        agent.load(model)

        rewards = agent.run(episodes=episodes, render=False, tqdm_bar=False)
        avg_reward = sum(rewards) / len(rewards)

        return pd.DataFrame([{
            "model": model,
            "episodes": len(rewards),
            "average_reward": avg_reward
        }])
        
    saved_models = [i.name[:-3] for i in save_path.iterdir() if not i == "readme.md"]
    results = []

    for model in saved_models:
        agent.load(model)

        rewards = agent.run(episodes=episodes, render=False, tqdm_bar=False)
        avg_reward = sum(rewards) / len(rewards)

        results.append({
            "model": model,
            "episodes": len(rewards),
            "average_reward": avg_reward
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    print(benchmark(episodes=50))