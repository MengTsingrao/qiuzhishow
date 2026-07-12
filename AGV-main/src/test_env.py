import gymnasium as gym
import custom_env  # Import the module where the registration code is

env = gym.make("custom_env:r-bsd-6ag-v2")

print("observation_space:", env.observation_space)
print("action_space:", env.action_space)
print("当前 reward_type:", env.unwrapped.reward_type)

obs = env.reset()

env.render()

print("initial observation:", obs)