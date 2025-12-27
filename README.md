Implementation of strategies for choosing actions and adaptive learning rates during TD Q-learning.

- catmouse.py: Run this file to gauge the performance of strategies. This script requires that you have matplotlib installed for visualization.
- catmouse_helpers.py: My implementations are in this file.
    - get_discount_factor: This method sets the discount factor for the learning process.
    - choose_action: This method selects an action at each time-step. The selection method balances between exploration and exploitation. The information it uses is the current time-step, the current Q-value estimates for each action at the current state, and the current counts for how many times each action was performed at the current state.
    - choose_learning_rate: This method sets the learning rate α at each time-step. The information it uses is the current-time step, the current Q-value estimates for each action at the old state and new state, and the current counts for how many times each action was performed at the old state and new state.