"""Explainability (XAI) tools for the traffic-signal agents.

Methods implemented in this package:

* SHAP (Kernel SHAP, exact enumeration of the 8 features)   -> shap_explainer.py
* Counterfactual explanations (minimal change that flips the action) -> counterfactual.py
* Permutation feature importance                              -> global_methods.py
* Rule-based explanation (surrogate decision tree)            -> global_methods.py
* Natural-language explanation of a single decision           -> narrative.py
"""
