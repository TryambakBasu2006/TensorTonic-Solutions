def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    num_states = len(values)
    num_actions = len(rewards[0])
    new_values = []

    for s in range(num_states):
        best_val = float("-inf")
        for a in range(num_actions):
            expected_future = sum(
                transitions[s][a][s_next] * values[s_next]
                for s_next in range(num_states)
            )
            action_val = rewards[s][a] + gamma * expected_future
            if action_val > best_val:
                best_val = action_val
        new_values.append(float(best_val))

    return new_values
