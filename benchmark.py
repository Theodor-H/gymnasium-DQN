import pandas as pd
from pathlib import Path
from tqdm import tqdm
from gym_agent import Agent

save_path = Path("saved-agents")


def benchmark(
        episodes: int = 1000,
        save: bool = True,
        save_name: str = "benchmark",
        model: None | str = None
) -> pd.DataFrame:
    """benchmarks models and saves results. Runs on all saved models if model is None"""

    agent = Agent()

    if model is not None:
        agent.load(model)

        rewards = agent.run(episodes=episodes, render=False, tqdm_bar=False)
        avg_reward = sum(rewards) / len(rewards)

        results = [{
            "model": model,
            "episodes": len(rewards),
            "average_reward": avg_reward
        }]
    
    else:
        saved_models = [p.stem for p in save_path.glob("*.pt")]
        results = []

        for model in tqdm(saved_models, desc="Benchmarking models"):
            agent.load(model)

            rewards = agent.run(episodes=episodes, render=False, tqdm_bar=False)
            avg_reward = sum(rewards) / len(rewards)

            results.append({
                "model": model,
                "episodes": len(rewards),
                "average_reward": avg_reward
            })

    df = pd.DataFrame(results).sort_values(by="average_reward", ascending=False).reset_index(drop=True)

    if save:
        df.to_csv((save_path / save_name).with_suffix(".csv"))
        
    return df


if __name__ == "__main__":
    print(benchmark(episodes=1000))