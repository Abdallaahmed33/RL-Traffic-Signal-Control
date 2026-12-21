"""Natural-language explanation of one decision (SHAP + counterfactual)."""
import numpy as np

from config import STATE_FEATURES
from xai.models import SHORT_LABELS, action_name
from xai.counterfactual import find_counterfactual, describe_counterfactual


def top_contributions(margin_shap, observation, count=3):
    order = np.argsort(-np.abs(margin_shap))[:count]

    return [
        (STATE_FEATURES[index], float(observation[index]), float(margin_shap[index]))
        for index in order
    ]


def explain_decision(shap_explainer, observation, with_counterfactual=True):
    """Full explanation of one decision as a dictionary and a text."""
    result = shap_explainer.explain(observation)

    chosen = action_name(result["chosen"])
    runner_up = action_name(result["runner_up"])

    q = result["q_values"]

    contributions = top_contributions(result["margin_shap"], result["observation"])

    confidence = result["confidence"]

    if confidence < 0.25:
        certainty = "a close call"
    elif confidence < 1.0:
        certainty = "fairly clear"
    else:
        certainty = "clear"

    lines = [
        f"Decision: '{chosen}' (Q = {q[result['chosen']]:.3f}); "
        f"best alternative '{runner_up}' (Q = {q[result['runner_up']]:.3f}) - {certainty}."
    ]

    for feature, value, contribution in contributions:
        direction = "towards" if contribution > 0 else "against"

        lines.append(
            f"  - {SHORT_LABELS[feature]} = {value:g} pushes {direction} "
            f"'{chosen}' ({contribution:+.3f})"
        )

    counterfactual = None

    if with_counterfactual:
        counterfactual = find_counterfactual(shap_explainer.model, observation)
        lines.append("  Counterfactual: " + describe_counterfactual(counterfactual))

    result["contributions"] = contributions
    result["counterfactual"] = counterfactual
    result["text"] = "\n".join(lines)

    return result
