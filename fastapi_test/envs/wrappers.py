class FlattenObservation:
    """
    将 observations 展平
    """

    def __init__(self, env):
        self.env = env
        self.unwrapped = getattr(env, "unwrapped", env)

    def __getattr__(self, name):
        """代理访问其他属性和方法"""
        return getattr(self.env, name)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._flatten_obs(obs), info

    def step(self, actions):
        obs, reward, done, truncated, info = self.env.step(actions)
        return self._flatten_obs(obs), reward, done, truncated, info

    def _flatten_obs(self, obs):
        """将每个 agent 的 observation 展平"""
        import numpy as np
        return [o.flatten() for o in obs]
