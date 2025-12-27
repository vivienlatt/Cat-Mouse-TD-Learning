import numpy as np

def get_discount_factor():
    # Returns the discount factor used by the agent
    ɣ = 0.8 # numbers closer to 1 put more emphasis on future rewards
    return ɣ

def choose_action(t, Qi, Ni):
    """
    Inputs:
    t: the current time-step
    Qi[k]: the current estimate for Q*(s_i, a_k)
    Ni[k]: the number of times a_k has been performed in s_i so far
    Output: the index of the action chosen at time t
    """

    # Strategy:
    # Probability of exploring is inversely proportional to visit count
    # Take max(1,...) to avoid division by zero
    explore = (np.random.rand() < max(1, Ni.sum())**(-1))
    k = np.random.randint(len(Qi)) if explore else Qi.argmax()
    return k

def choose_learning_rate(t, k_t, Qi, Ni, Qj, Nj):
    """
    Inputs:
    t: the current time-step
    k_t: the action index that was chosen at time t
    Qi[k]: the current estimate for Q*(s_i, a_k), where s_i is the state at time t
    Ni[k]: the number of times a_k has been performed in s_i so far
    Qj[k]: the current estimate for Q*(s_j, a_k), where s_j is the state at time t+1
    Nj[k]: the number of times a_k has been performed in s_j so far
    Output: the learning rate used for the transition from s_i to s_j
    """

    # Strategy:
    # Inversely proportional to number of times action was chosen
    # Ni[k_t] > 0 since the TD update happens after the action has been taken
    α = 1./Ni[k_t]
    return α