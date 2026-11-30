from .base import SSLBaseEnv
from .go_to_ball import GoToBallEnv
from .kick_to_goal import KickToGoalEnv

TASKS = {
    "go_to_ball": GoToBallEnv,
    "kick_to_goal": KickToGoalEnv,
}


def make_env(task: str, **kwargs) -> SSLBaseEnv:
    """Create a PettingZoo ParallelEnv by task name (see TASKS)."""
    try:
        return TASKS[task](**kwargs)
    except KeyError:
        raise ValueError(f"unknown task '{task}', available: {list(TASKS)}") from None


__all__ = ["SSLBaseEnv", "GoToBallEnv", "KickToGoalEnv", "TASKS", "make_env"]
