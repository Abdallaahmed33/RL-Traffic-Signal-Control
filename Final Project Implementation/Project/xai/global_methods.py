"""Global explanations: permutation importance and a rule-based surrogate."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

from config import STATE_FEATURES, ACTION_NAMES


def permutation_importance(model, states, repeats=10, seed=0):
    """Fraction of decisions that change when one feature is shuffled.

    A feature the policy does not use has an importance of zero.
    """
    rng = np.random.default_rng(seed)

    states = np.asarray(states, dtype=float)
    baseline = model.act_effective(states)

    importance = {}

    for index, name in enumerate(STATE_FEATURES):
        changes = []

        for _ in range(repeats):
            shuffled = states.copy()
            shuffled[:, index] = rng.permutation(shuffled[:, index])

            changes.append(float((model.act_effective(shuffled) != baseline).mean()))

        importance[name] = float(np.mean(changes))

    return importance


def surrogate_rules(model, states, max_depth=3, seed=0):
    """Fit a small decision tree that imitates the agent.

    Returns the readable rules, the fidelity on held-out states (how often the
    tree gives the same action as the agent) and the fitted tree.
    """
    states = np.asarray(states, dtype=float)
    actions = model.act_effective(states)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(states))

    split = int(0.7 * len(states))
    train, test = order[:split], order[split:]

    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    tree.fit(states[train], actions[train])

    fidelity = float((tree.predict(states[test]) == actions[test]).mean())

    classes = [ACTION_NAMES[int(label)] for label in tree.classes_]

    rules = export_text(
        tree, feature_names=list(STATE_FEATURES), class_names=classes, decimals=1
    )

    majority = float(max(np.mean(actions[test] == label) for label in np.unique(actions)))

    return {
        "rules": rules,
        "fidelity": fidelity,
        "majority_baseline": majority,
        "tree": tree
    }
