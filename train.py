from gridworld import GridWorld
from q_learning_agent import QLearningAgent

env = GridWorld()
agent = QLearningAgent(env)

episodes = 3000

for ep in range(episodes):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        agent.learn(state, action, reward, next_state)
        state = next_state
        total_reward += reward

    if (ep + 1) % 50 == 0:
        print(f"Episode {ep + 1}: total reward = {total_reward:.2f}")
