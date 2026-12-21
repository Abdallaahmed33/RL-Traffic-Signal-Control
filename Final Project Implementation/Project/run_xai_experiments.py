"""Explainability (XAI) experiments (Person 4).

Run from the project root:

    python run_xai_experiments.py analyze [--levels low medium high] [--decisions 150]
    python run_xai_experiments.py report

analyze : applies SHAP, counterfactual explanations, permutation importance and a
          rule-based surrogate to the trained DQN and Q-Learning agents on real
          decisions, and checks the explanations (faithfulness, sanity checks).
          Results are cached in results/logs/xai_<level>.json.
report  : creates the tables, the figures and results/XAI_RESULTS.md.
"""
import argparse
import time

import numpy as np
from scipy import stats

from config import (
    TRAFFIC_LEVELS,
    EVALUATION_SEEDS,
    VALIDATION_SEEDS,
    INTERSECTION_IDS,
    STATE_FEATURES,
    LOGS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    ACTION_NAMES,
    create_output_dirs
)
from agents.dqn_agent import load_dqn_agents
from training.q_learning_trainer import load_agents
from evaluation.evaluate import rollout_with_trace
from xai.models import PolicyModel, SHORT_LABELS, action_name
from xai.shap_explainer import ShapExplainer
from xai.counterfactual import find_counterfactual, describe_counterfactual
from xai.global_methods import permutation_importance, surrogate_rules
from xai.narrative import explain_decision
from run_q_learning_experiments import read_json, write_json, write_csv

MODEL_NAMES = ("DQN", "Q-Learning")
INDEX = {name: index for index, name in enumerate(STATE_FEATURES)}


def xai_cache_path(level):
    return LOGS_DIR / f"xai_{level}.json"


def load_models(level):
    dqn_agents = load_dqn_agents(str(MODELS_DIR / f"dqn_{level}"), INTERSECTION_IDS)
    q_agents = load_agents(MODELS_DIR / f"q_learning_{level}")

    for agent in q_agents.values():
        agent.set_training(False)

    return {"DQN": dqn_agents, "Q-Learning": q_agents}


def collect(level, agents, seeds):
    rows = []

    for seed in seeds:
        for row in rollout_with_trace(level, agents, seed=seed):
            rows.append({
                "state": np.array(row["state"], dtype=float),
                "intersection": row["intersection"],
                "step": row["step"],
                "action": row["action"],
                "applied": row["applied"],
                "seed": seed
            })

    return rows


def active_and_opposing(states):
    """Queue of the green direction and of the red direction."""
    phase = states[:, INDEX["current_phase"]]
    ns = states[:, INDEX["queue_north_south"]]
    ew = states[:, INDEX["queue_east_west"]]

    return np.where(phase == 0, ns, ew), np.where(phase == 0, ew, ns)


def deletion_test(model, states, margin_shap, background, ks=(1, 2, 3), seed=0):
    """Share of decisions that change when the most important features are
    replaced by background values, compared with random features."""
    rng = np.random.default_rng(seed)

    baseline = model.act_effective(states)
    result = {}

    for k in ks:
        flips_shap = []
        flips_random = []

        for _ in range(5):
            replacement = background[rng.integers(0, len(background), len(states))]

            by_shap = states.copy()
            by_random = states.copy()

            for row in range(len(states)):
                top = np.argsort(-np.abs(margin_shap[row]))[:k]
                random_features = rng.choice(len(STATE_FEATURES), size=k, replace=False)

                by_shap[row, top] = replacement[row, top]
                by_random[row, random_features] = replacement[row, random_features]

            flips_shap.append(float((model.act_effective(by_shap) != baseline).mean()))
            flips_random.append(float((model.act_effective(by_random) != baseline).mean()))

        result[k] = {
            "top_shap": float(np.mean(flips_shap)),
            "random": float(np.mean(flips_random))
        }

    return result


def choose_examples(dqn_rows, dqn_models, count=4):
    """Four different kinds of decisions of the DQN agents I1 and I2."""
    candidates = [
        r for r in dqn_rows
        if r["intersection"] in ("I1", "I2")
        and r["state"][INDEX["is_yellow"]] == 0
        and dqn_models[r["intersection"]].confidence(r["state"]) >= 1.0
    ]

    def find(condition, used):
        for row in candidates:
            key = (row["intersection"], row["seed"], row["step"])

            if key not in used and condition(row):
                return row

        return None

    def active_opposing(row):
        a, o = active_and_opposing(row["state"][None, :])
        return float(a[0]), float(o[0])

    conditions = [
        ("switch: the red direction has a longer queue",
         lambda r: r["action"] == 1 and r["applied"] and active_opposing(r)[1] >= active_opposing(r)[0] + 2),
        ("extend: the green direction is busy",
         lambda r: r["action"] == 2 and active_opposing(r)[0] >= 4 and active_opposing(r)[1] <= 2),
        ("extend: long green, the red direction is waiting",
         lambda r: r["action"] == 2 and r["state"][INDEX["green_elapsed"]] >= 15 and active_opposing(r)[1] >= 3),
        ("extend early in the green phase while the red direction is waiting",
         lambda r: r["action"] == 2 and r["state"][INDEX["green_elapsed"]] < 10 and active_opposing(r)[1] >= 3)
    ]

    chosen = []
    used = set()

    for title, condition in conditions[:count]:
        row = find(condition, used)

        if row is not None:
            used.add((row["intersection"], row["seed"], row["step"]))
            chosen.append((title, row))

    return chosen


def analyze_level(level, n_decisions, counterfactual_decisions):
    rng = np.random.default_rng(0)

    agents = load_models(level)
    results = {"level": level, "models": {}}
    example_states = None
    dqn_trace_rows = None

    for model_name in MODEL_NAMES:
        start = time.time()

        model_agents = agents[model_name]

        # decisions of the test seeds and background of the validation seeds
        rows = collect(level, model_agents, EVALUATION_SEEDS[:5])
        background_rows = collect(level, model_agents, VALIDATION_SEEDS[:3])

        rows = [r for r in rows if r["state"][INDEX["is_yellow"]] == 0 and r["applied"]]

        states_all = np.array([r["state"] for r in rows])
        owners = np.array([r["intersection"] for r in rows])
        background_all = np.array([r["state"] for r in background_rows])
        background = background_all[rng.choice(len(background_all), size=40, replace=False)]


        if model_name == "DQN":
            dqn_trace_rows = rows

        # every intersection has its own agent object; for explanation we use
        # the agent of the intersection that took the decision
        models = {i: PolicyModel(model_agents[i], model_name) for i in INTERSECTION_IDS}

        for i in INTERSECTION_IDS:
            models[i].calibrate(states_all[owners == i])

        # to keep one explainer per model, group decisions by their agent
        sample_index = rng.choice(len(rows), size=min(n_decisions, len(rows)), replace=False)

        explainers = {i: ShapExplainer(models[i], background) for i in INTERSECTION_IDS}

        margin = np.zeros((len(sample_index), len(STATE_FEATURES)))
        switch_minus_extend = np.zeros((len(sample_index), len(STATE_FEATURES)))
        chosen_actions = np.zeros(len(sample_index), dtype=int)

        for position, index in enumerate(sample_index):
            owner = owners[index]
            explanation = explainers[owner].explain(states_all[index])

            margin[position] = explanation["margin_shap"]
            chosen_actions[position] = explanation["chosen"]

            shap_all = explanation["shap_all"]
            switch_minus_extend[position] = shap_all[:, 1] - shap_all[:, 2]

        sampled_states = states_all[sample_index]
        sampled_owner = owners[sample_index]

        efficiency = max(
            explainers[i].efficiency_error(sampled_states[sampled_owner == i][:10])
            for i in INTERSECTION_IDS if (sampled_owner == i).any()
        )

        # deletion test needs one model; the agents of one technique share the
        # same behaviour class, so the agent of each decision is used
        flips = {k: {"top_shap": [], "random": []} for k in (1, 2, 3)}

        for owner in INTERSECTION_IDS:
            mask = sampled_owner == owner

            if mask.sum() < 5:
                continue

            partial = deletion_test(models[owner], sampled_states[mask], margin[mask], background)

            for k in (1, 2, 3):
                flips[k]["top_shap"].append((partial[k]["top_shap"], int(mask.sum())))
                flips[k]["random"].append((partial[k]["random"], int(mask.sum())))

        deletion = {
            k: {
                key: float(
                    sum(v * w for v, w in flips[k][key]) / sum(w for _, w in flips[k][key])
                )
                for key in ("top_shap", "random")
            }
            for k in (1, 2, 3)
        }

        # global importance
        mean_abs = np.abs(margin).mean(axis=0)
        share = mean_abs / mean_abs.sum()

        # domain consistency: the opposing queue should favour 'switch' over 'extend'
        eligible = (sampled_states[:, INDEX["green_elapsed"]] >= 10)
        active_q, opposing_q = active_and_opposing(sampled_states)

        q_gap = np.array([
            models[o].q_values(s)[0][1] - models[o].q_values(s)[0][2]
            for s, o in zip(sampled_states, sampled_owner)
        ])

        correlation = float(stats.spearmanr(
            (opposing_q - active_q)[eligible], q_gap[eligible]
        ).statistic) if eligible.sum() > 5 else None

        phase = sampled_states[:, INDEX["current_phase"]]
        opposing_index = np.where(phase == 0, INDEX["queue_east_west"], INDEX["queue_north_south"])
        active_index = np.where(phase == 0, INDEX["queue_north_south"], INDEX["queue_east_west"])

        opposing_values = sampled_states[np.arange(len(sampled_states)), opposing_index][eligible]
        active_values = sampled_states[np.arange(len(sampled_states)), active_index][eligible]

        opposing_shap = switch_minus_extend[np.arange(len(sampled_states)), opposing_index][eligible]
        active_shap = switch_minus_extend[np.arange(len(sampled_states)), active_index][eligible]

        def safe_spearman(values, shap_values):
            if len(values) < 8 or np.ptp(values) == 0 or np.ptp(shap_values) == 0:
                return None

            return float(stats.spearmanr(values, shap_values).statistic)

        close_calls = float(np.mean([
            models[o].confidence(s) < 0.25 for s, o in zip(sampled_states, sampled_owner)
        ]))

        # counterfactuals
        cf_index = rng.choice(len(rows), size=min(counterfactual_decisions, len(rows)), replace=False)

        cf_found = 0
        cf_features = []
        cf_distance = []
        feature_counter = {name: 0 for name in STATE_FEATURES}

        for index in cf_index:
            result = find_counterfactual(models[owners[index]], states_all[index])

            if result is not None:
                cf_found += 1
                cf_features.append(result["n_features"])
                cf_distance.append(result["distance"])

                for feature in result["features"]:
                    feature_counter[feature] += 1

        # global methods use the decisions of all agents of the technique
        if model_name == "DQN":
            dqn_models = models

        pooled = PolicyModel(model_agents["I1"], model_name)

        importance = permutation_importance(pooled, states_all[:1500])
        surrogate = surrogate_rules(pooled, states_all[:2000])

        results["models"][model_name] = {
            "decisions_analyzed": int(len(sample_index)),
            "efficiency_error": efficiency,
            "mean_abs_margin_shap": dict(zip(STATE_FEATURES, map(float, mean_abs))),
            "shap_share": dict(zip(STATE_FEATURES, map(float, share))),
            "deletion": {str(k): v for k, v in deletion.items()},
            "domain_spearman": correlation,
            "opposing_queue_value_vs_shap": safe_spearman(opposing_values, opposing_shap),
            "active_queue_value_vs_shap": safe_spearman(active_values, active_shap),
            "close_call_share": close_calls,
            "chosen_action_share": {
                action_name(a): float((chosen_actions == a).mean()) for a in ACTION_NAMES
            },
            "counterfactual": {
                "decisions": int(len(cf_index)),
                "found": cf_found,
                "validity": cf_found / max(1, len(cf_index)),
                "mean_features_changed": float(np.mean(cf_features)) if cf_features else None,
                "share_single_feature": float(np.mean(np.array(cf_features) == 1)) if cf_features else None,
                "mean_distance": float(np.mean(cf_distance)) if cf_distance else None,
                "features_changed_count": feature_counter
            },
            "permutation_importance": importance,
            "surrogate": {
                "fidelity": surrogate["fidelity"],
                "majority_baseline": surrogate["majority_baseline"],
                "rules": surrogate["rules"]
            }
        }

        print(f"{level} {model_name}: analysed in {time.time() - start:.0f}s")

    # ---- local explanations of the same states by both techniques
    examples = []

    for title, row in choose_examples(dqn_trace_rows, dqn_models):
        entry = {
            "title": title,
            "intersection": row["intersection"],
            "seed": row["seed"],
            "step": row["step"],
            "state": row["state"].tolist(),
            "models": {}
        }

        for model_name in MODEL_NAMES:
            model_agents = agents[model_name]
            model = PolicyModel(model_agents[row["intersection"]], model_name)
            model.calibrate(np.array([r["state"] for r in dqn_trace_rows if r["intersection"] == row["intersection"]]))

            background_rows = collect(level, model_agents, VALIDATION_SEEDS[:2])
            background_states = np.array([r["state"] for r in background_rows])
            background = background_states[
                np.random.default_rng(1).choice(len(background_states), size=40, replace=False)
            ]

            explanation = explain_decision(ShapExplainer(model, background), row["state"])

            entry["models"][model_name] = {
                "chosen": action_name(explanation["chosen"]),
                "runner_up": action_name(explanation["runner_up"]),
                "q_values": explanation["q_values"].tolist(),
                "confidence": float(explanation["confidence"]),
                "margin_shap": explanation["margin_shap"].tolist(),
                "text": explanation["text"]
            }

        examples.append(entry)

    results["examples"] = examples

    write_json(xai_cache_path(level), results)

    return results


def stage_analyze(levels, n_decisions, cf_decisions):
    create_output_dirs()

    for level in levels:
        start = time.time()
        analyze_level(level, n_decisions, cf_decisions)
        print(f"{level}: finished in {time.time() - start:.0f}s")


# ------------------------------------------------------------------ report
def stage_report():
    create_output_dirs()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = {}

    for level in TRAFFIC_LEVELS:
        data = read_json(xai_cache_path(level))

        if data is None:
            raise SystemExit(f"Run the 'analyze' stage first (missing {level}).")

        results[level] = data

    colors = {"DQN": "#9467bd", "Q-Learning": "#1f77b4"}

    # ---- tables
    summary_rows = []

    for level in TRAFFIC_LEVELS:
        for model_name in MODEL_NAMES:
            m = results[level]["models"][model_name]
            cf = m["counterfactual"]

            summary_rows.append({
                "level": level,
                "model": model_name,
                "decisions_explained": m["decisions_analyzed"],
                "shap_efficiency_error": f"{m['efficiency_error']:.1e}",
                "deletion_top1_flip": round(m["deletion"]["1"]["top_shap"], 3),
                "deletion_random1_flip": round(m["deletion"]["1"]["random"], 3),
                "deletion_top2_flip": round(m["deletion"]["2"]["top_shap"], 3),
                "deletion_random2_flip": round(m["deletion"]["2"]["random"], 3),
                "deletion_top3_flip": round(m["deletion"]["3"]["top_shap"], 3),
                "deletion_random3_flip": round(m["deletion"]["3"]["random"], 3),
                "spearman_queue_gap_vs_switch_preference": None if m["domain_spearman"] is None else round(m["domain_spearman"], 3),
                "opposing_queue_value_vs_shap_spearman": None if m["opposing_queue_value_vs_shap"] is None else round(m["opposing_queue_value_vs_shap"], 3),
                "active_queue_value_vs_shap_spearman": None if m["active_queue_value_vs_shap"] is None else round(m["active_queue_value_vs_shap"], 3),
                "close_call_share": round(m["close_call_share"], 3),
                "counterfactual_validity": round(cf["validity"], 3),
                "counterfactual_mean_features": None if cf["mean_features_changed"] is None else round(cf["mean_features_changed"], 2),
                "counterfactual_single_feature_share": None if cf["share_single_feature"] is None else round(cf["share_single_feature"], 3),
                "surrogate_tree_fidelity": round(m["surrogate"]["fidelity"], 3),
                "surrogate_majority_baseline": round(m["surrogate"]["majority_baseline"], 3)
            })

    write_csv(LOGS_DIR / "xai_summary.csv", summary_rows)

    importance_rows = []

    for level in TRAFFIC_LEVELS:
        for model_name in MODEL_NAMES:
            m = results[level]["models"][model_name]

            for feature in STATE_FEATURES:
                importance_rows.append({
                    "level": level,
                    "model": model_name,
                    "feature": feature,
                    "shap_mean_abs_margin": round(m["mean_abs_margin_shap"][feature], 5),
                    "shap_share": round(m["shap_share"][feature], 4),
                    "permutation_importance": round(m["permutation_importance"][feature], 4)
                })

    write_csv(LOGS_DIR / "xai_feature_importance.csv", importance_rows)

    example_rows = []

    for level in TRAFFIC_LEVELS:
        for entry in results[level]["examples"]:
            for model_name in MODEL_NAMES:
                model_entry = entry["models"][model_name]

                example_rows.append({
                    "level": level,
                    "situation": entry["title"],
                    "intersection": entry["intersection"],
                    "step": entry["step"],
                    "model": model_name,
                    **{name: round(value, 2) for name, value in zip(STATE_FEATURES, entry["state"])},
                    "decision": model_entry["chosen"],
                    "explanation": model_entry["text"].replace("\n", " | ")
                })

    write_csv(LOGS_DIR / "xai_examples.csv", example_rows)

    # ---- figure: global importance (shares)
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)

    for axis, level in zip(axes, TRAFFIC_LEVELS):
        positions = np.arange(len(STATE_FEATURES))

        for offset, model_name in enumerate(MODEL_NAMES):
            share = [100 * results[level]["models"][model_name]["shap_share"][f] for f in STATE_FEATURES]
            axis.barh(positions + offset * 0.38, share, 0.38, color=colors[model_name], label=model_name)

        axis.set_yticks(positions + 0.19)
        axis.set_yticklabels([SHORT_LABELS[f] for f in STATE_FEATURES])
        axis.invert_yaxis()
        axis.set_title(f"{level.capitalize()} traffic")
        axis.set_xlabel("Share of total mean |SHAP| (%)")
        axis.grid(axis="x", alpha=0.3)

    axes[0].legend()
    figure.suptitle("Global SHAP importance of the state features (decision margin)")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "xai_shap_global_importance.png", dpi=150)
    plt.close(figure)

    # ---- figure: faithfulness (deletion test)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)

    for axis, level in zip(axes, TRAFFIC_LEVELS):
        width = 0.2

        for index, model_name in enumerate(MODEL_NAMES):
            m = results[level]["models"][model_name]

            top = [100 * m["deletion"][str(k)]["top_shap"] for k in (1, 2, 3)]
            rnd = [100 * m["deletion"][str(k)]["random"] for k in (1, 2, 3)]

            axis.bar(np.arange(3) + index * 2 * width, top, width, color=colors[model_name], label=f"{model_name}: top SHAP features")
            axis.bar(np.arange(3) + index * 2 * width + width, rnd, width, color=colors[model_name], alpha=0.35, hatch="//", label=f"{model_name}: random features")

        axis.set_xticks(np.arange(3) + 1.5 * width)
        axis.set_xticklabels(["1 feature", "2 features", "3 features"])
        axis.set_title(f"{level.capitalize()} traffic")
        axis.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Decisions that change (%)")
    axes[0].legend(fontsize=7)
    figure.suptitle("Faithfulness: replacing the most important SHAP features changes the decision more than replacing random ones")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "xai_faithfulness.png", dpi=150)
    plt.close(figure)

    # ---- figure: local explanations (medium traffic), same states for both techniques
    entries = results["medium"]["examples"]

    if entries:
        figure, axes = plt.subplots(2, len(entries), figsize=(4.6 * len(entries), 7.2), squeeze=False)

        for column, entry in enumerate(entries):
            for row, model_name in enumerate(MODEL_NAMES):
                axis = axes[row, column]
                model_entry = entry["models"][model_name]
                values = np.array(model_entry["margin_shap"])

                order = np.argsort(np.abs(values))
                axis.barh(
                    [f"{SHORT_LABELS[STATE_FEATURES[i]]} = {entry['state'][i]:g}" for i in order],
                    values[order],
                    color=["#2ca02c" if values[i] > 0 else "#d62728" for i in order]
                )
                axis.axvline(0, color="black", lw=0.8)
                axis.set_title(
                    f"{model_name}: {model_entry['chosen']} (vs {model_entry['runner_up']})",
                    fontsize=9
                )
                axis.tick_params(axis="y", labelsize=8)
                axis.grid(axis="x", alpha=0.3)

                if row == 0:
                    axis.text(0.5, 1.22, f"{entry['title']}\n({entry['intersection']}, step {entry['step']})",
                              transform=axis.transAxes, ha="center", fontsize=8.5, fontweight="bold")

                if row == 1:
                    axis.set_xlabel("SHAP contribution to the decision margin", fontsize=8)

        figure.suptitle("Local SHAP explanations of the same decisions (green = pushes towards the chosen action)", y=1.02)
        figure.tight_layout()
        figure.savefig(FIGURES_DIR / "xai_shap_local_examples.png", dpi=150, bbox_inches="tight")
        plt.close(figure)

    # ---- figure: counterfactual summary
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    width = 0.25

    for index, model_name in enumerate(MODEL_NAMES):
        validity = [100 * results[l]["models"][model_name]["counterfactual"]["validity"] for l in TRAFFIC_LEVELS]
        features = [results[l]["models"][model_name]["counterfactual"]["mean_features_changed"] or 0 for l in TRAFFIC_LEVELS]

        axes[0].bar(np.arange(3) + index * width, validity, width, color=colors[model_name], label=model_name)
        axes[1].bar(np.arange(3) + index * width, features, width, color=colors[model_name], label=model_name)

    for axis, label in zip(axes, ("Counterfactual found (%)", "Features changed (mean)")):
        axis.set_xticks(np.arange(3) + width / 2)
        axis.set_xticklabels([l.capitalize() for l in TRAFFIC_LEVELS])
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.3)

    axes[0].legend()
    figure.suptitle("Counterfactual explanations: validity and sparsity")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "xai_counterfactual_summary.png", dpi=150)
    plt.close(figure)

    # ---- markdown
    write_markdown(results, summary_rows)

    print("Report stage finished. See results/logs/xai_*.csv, results/figures/xai_*.png and results/XAI_RESULTS.md")


def write_markdown(results, summary_rows):
    lines = [
        "# XAI Results (auto-generated)",
        "",
        "Explained agents: DQN and Q-Learning (best trained models of each traffic level).",
        "Decisions: sampled from the test seeds. Decisions that the environment ignores (yellow light, switch before the minimum green time) are excluded.",
        "",
        "## Summary of the checks",
        "",
        "| Level | Model | Decisions | SHAP efficiency error | Flip top-1 / random-1 | Flip top-3 / random-3 | Spearman (queue gap vs switch preference) | Opposing queue: value vs SHAP | Active queue: value vs SHAP | Counterfactual found | Features changed | Surrogate fidelity (majority baseline) |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|"
    ]

    for row in summary_rows:
        lines.append(
            f"| {row['level']} | {row['model']} | {row['decisions_explained']} | {row['shap_efficiency_error']} "
            f"| {row['deletion_top1_flip']} / {row['deletion_random1_flip']} "
            f"| {row['deletion_top3_flip']} / {row['deletion_random3_flip']} "
            f"| {row['spearman_queue_gap_vs_switch_preference']} | {row['opposing_queue_value_vs_shap_spearman']} | {row['active_queue_value_vs_shap_spearman']} | {row['counterfactual_validity']} "
            f"| {row['counterfactual_mean_features']} | {row['surrogate_tree_fidelity']} ({row['surrogate_majority_baseline']}) |"
        )

    for level in TRAFFIC_LEVELS:
        lines += ["", f"## Global feature importance ({level} traffic)", "",
                  "| Feature | DQN SHAP share | Q-Learning SHAP share | DQN permutation | Q-Learning permutation |",
                  "|---|---:|---:|---:|---:|"]

        for feature in STATE_FEATURES:
            d = results[level]["models"]["DQN"]
            q = results[level]["models"]["Q-Learning"]

            lines.append(
                f"| {feature} | {100 * d['shap_share'][feature]:.1f}% | {100 * q['shap_share'][feature]:.1f}% "
                f"| {d['permutation_importance'][feature]:.3f} | {q['permutation_importance'][feature]:.3f} |"
            )

    for level in TRAFFIC_LEVELS:
        lines += ["", f"## Surrogate rules ({level} traffic)", ""]

        for model_name in MODEL_NAMES:
            m = results[level]["models"][model_name]["surrogate"]

            lines += [
                f"### {model_name} (fidelity {m['fidelity']:.2f}, majority baseline {m['majority_baseline']:.2f})",
                "", "```", m["rules"].rstrip(), "```", ""
            ]

    lines += ["", "## Local explanations (medium traffic)", ""]

    for entry in results["medium"]["examples"]:
        lines += [f"### {entry['title']} ({entry['intersection']}, step {entry['step']})", "",
                  "State: " + ", ".join(f"{n} = {v:g}" for n, v in zip(STATE_FEATURES, entry["state"])), ""]

        for model_name in MODEL_NAMES:
            lines += [f"**{model_name}**", "", "```", entry["models"][model_name]["text"], "```", ""]

    with open(RESULTS_DIR / "XAI_RESULTS.md", "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("analyze", "report"))
    parser.add_argument("--levels", nargs="+", default=list(TRAFFIC_LEVELS))
    parser.add_argument("--decisions", type=int, default=150, help="decisions explained with SHAP")
    parser.add_argument("--cf-decisions", type=int, default=100, help="decisions explained with counterfactuals")
    arguments = parser.parse_args()

    if arguments.stage == "analyze":
        stage_analyze(arguments.levels, arguments.decisions, arguments.cf_decisions)
    else:
        stage_report()


if __name__ == "__main__":
    main()
