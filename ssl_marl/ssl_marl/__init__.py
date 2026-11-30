"""Multi-agent RL environments (PettingZoo) for RoboCup SSL on the ER-Force simulator."""
# Lazy exports: importing the package must not load the simulator (and its Qt) yet,
# so tools like the PyQt6 viewer can load their own Qt first.
__all__ = ["TASKS", "GoToBallEnv", "KickToGoalEnv", "SSLBaseEnv", "make_env"]
__version__ = "0.1.0"


def __getattr__(name):
    if name in __all__:
        from . import envs
        return getattr(envs, name)
    raise AttributeError(name)
