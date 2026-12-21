"""Interactive graphical interface for the adaptive traffic RL project.

Run this file from any working directory. It imports and uses the actual
environment, trained agents, and baselines from Phase 3's final implementation.
"""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk


BONUS_DIR = Path(__file__).resolve().parent
PHASE3_DIR = BONUS_DIR.parent
PROJECT_DIR = PHASE3_DIR / "Final Project Implementation" / "Project"
if not PROJECT_DIR.is_dir():
    raise SystemExit(
        "Cannot find the Phase 3 Project folder. Expected it beside Bonus at:\n"
        f"{PROJECT_DIR}"
    )
sys.path.insert(0, str(PROJECT_DIR))

from agents.dqn_agent import load_dqn_agents  # noqa: E402
from agents.fixed_time_agent import FixedTimeAgent  # noqa: E402
from agents.random_agent import RandomAgent  # noqa: E402
from agents.rule_based_agent import LongestQueueAgent  # noqa: E402
from config import (  # noqa: E402
    ACTION_NAMES,
    INTERSECTION_IDS,
    MAX_EPISODE_STEPS,
    PHASES,
    STATE_FEATURES,
    TRAFFIC_LEVELS,
)
from environment.traffic_env import TrafficSignalEnv  # noqa: E402
from training.episode_runner import build_agents  # noqa: E402
from training.q_learning_trainer import load_agents as load_q_agents  # noqa: E402


COLORS = {
    "page": "#eef2f7",
    "card": "#ffffff",
    "ink": "#17263c",
    "muted": "#63738a",
    "navy": "#15365b",
    "blue": "#2b6cb0",
    "teal": "#0b8f83",
    "amber": "#bd7410",
    "red": "#c44646",
    "line": "#d9e1eb",
    "track": "#e8edf3",
}

CONTROLLERS = (
    "DQN",
    "Masked DQN",
    "Q-Learning",
    "LongestQueue",
    "Fixed-15s",
    "Fixed-30s",
    "Random",
)

SPEEDS = {
    "Slow": 180,
    "Normal": 90,
    "Fast": 28,
}


class TrafficGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Adaptive Traffic Signal Control | RL Project Bonus")
        self.root.geometry("1120x790")
        self.root.minsize(970, 700)
        self.root.configure(bg=COLORS["page"])

        self.env: TrafficSignalEnv | None = None
        self.controller = None
        self.states = None
        self.last_actions: dict[str, tuple[int, bool]] = {}
        self.total_reward = 0.0
        self.steps = 0
        self.running = False
        self.paused = False
        self.after_id = None

        self.controller_var = tk.StringVar(value="DQN")
        self.level_var = tk.StringVar(value="medium")
        self.seed_var = tk.StringVar(value="1000")
        self.speed_var = tk.StringVar(value="Normal")
        self.status_var = tk.StringVar(
            value="Choose a controller and traffic level, then start the simulation."
        )
        self.metric_vars = {
            key: tk.StringVar(value=value)
            for key, value in {
                "time": "0 / 600 s",
                "reward": "0.0",
                "wait": "0.0 s",
                "queue": "0.00",
                "trip": "0.0 s",
                "completion": "0%",
                "vehicles": "0 / 0",
            }.items()
        }
        self.card_vars: dict[str, dict[str, tk.StringVar]] = {}
        self.queue_bars: dict[str, tuple[ttk.Progressbar, ttk.Progressbar]] = {}
        self.phase_labels: dict[str, tk.Label] = {}

        self._configure_styles()
        self._build_header()
        self._build_controls()
        self._build_metrics()
        self._build_intersections()
        self._build_footer()
        self._refresh()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["card"],
            background=COLORS["card"],
            foreground=COLORS["ink"],
            padding=6,
        )
        style.configure(
            "Queue.Horizontal.TProgressbar",
            troughcolor=COLORS["track"],
            background=COLORS["blue"],
            bordercolor=COLORS["track"],
            lightcolor=COLORS["blue"],
            darkcolor=COLORS["blue"],
            thickness=8,
        )
        style.configure(
            "Episode.Horizontal.TProgressbar",
            troughcolor=COLORS["track"],
            background=COLORS["teal"],
            bordercolor=COLORS["track"],
            lightcolor=COLORS["teal"],
            darkcolor=COLORS["teal"],
            thickness=9,
        )

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=COLORS["navy"], padx=26, pady=19)
        header.pack(fill="x")

        title_block = tk.Frame(header, bg=COLORS["navy"])
        title_block.pack(side="left", fill="x", expand=True)
        tk.Label(
            title_block,
            text="Adaptive Traffic Signal Control",
            bg=COLORS["navy"],
            fg="white",
            font=("Segoe UI", 19, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_block,
            text="Multi-agent reinforcement learning · Interactive simulation",
            bg=COLORS["navy"],
            fg="#d6e4f4",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 0))

        badge = tk.Label(
            header,
            text="PHASE 3  ·  BONUS GUI",
            bg="#244b73",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=8,
        )
        badge.pack(side="right", anchor="center")

    def _build_controls(self) -> None:
        panel = tk.Frame(
            self.root,
            bg=COLORS["card"],
            padx=18,
            pady=13,
            highlightbackground=COLORS["line"],
            highlightthickness=1,
        )
        panel.pack(fill="x", padx=22, pady=(16, 12))

        fields = [
            ("Controller", self.controller_var, CONTROLLERS, 16),
            ("Traffic", self.level_var, TRAFFIC_LEVELS, 12),
            ("Seed", self.seed_var, None, 10),
            ("Speed", self.speed_var, tuple(SPEEDS), 10),
        ]
        for index, (label, variable, values, width) in enumerate(fields):
            field = tk.Frame(panel, bg=COLORS["card"])
            field.grid(row=0, column=index, sticky="w", padx=(0, 15))
            tk.Label(
                field,
                text=label.upper(),
                bg=COLORS["card"],
                fg=COLORS["muted"],
                font=("Segoe UI", 8, "bold"),
            ).pack(anchor="w", pady=(0, 4))
            if values is None:
                control = ttk.Entry(field, textvariable=variable, width=width)
            else:
                control = ttk.Combobox(
                    field,
                    textvariable=variable,
                    values=values,
                    state="readonly",
                    width=width,
                )
            control.pack(anchor="w", ipady=2)

        actions = tk.Frame(panel, bg=COLORS["card"])
        actions.grid(row=0, column=len(fields), sticky="e", padx=(4, 0))
        panel.grid_columnconfigure(len(fields), weight=1)
        self.start_button = tk.Button(
            actions,
            text="▶  Start simulation",
            command=self.start,
            bg=COLORS["teal"],
            fg="white",
            activebackground="#087c72",
            activeforeground="white",
            relief="flat",
            padx=15,
            pady=9,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.start_button.pack(side="left", padx=(0, 7))
        self.pause_button = tk.Button(
            actions,
            text="Pause",
            command=self.toggle_pause,
            state="disabled",
            bg="#edf2f7",
            fg=COLORS["ink"],
            activebackground="#dce5ef",
            relief="flat",
            padx=13,
            pady=9,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.pause_button.pack(side="left")

    def _metric_card(self, parent, title: str, key: str, column: int) -> None:
        card = tk.Frame(
            parent,
            bg=COLORS["card"],
            padx=13,
            pady=11,
            highlightbackground=COLORS["line"],
            highlightthickness=1,
        )
        card.grid(row=0, column=column, sticky="ew", padx=(0, 9))
        tk.Label(
            card,
            text=title.upper(),
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            card,
            textvariable=self.metric_vars[key],
            bg=COLORS["card"],
            fg=COLORS["ink"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w", pady=(3, 0))

    def _build_metrics(self) -> None:
        row = tk.Frame(self.root, bg=COLORS["page"])
        row.pack(fill="x", padx=22, pady=(0, 13))
        for column, (title, key) in enumerate(
            (
                ("Simulation time", "time"),
                ("Episode reward", "reward"),
                ("Average wait", "wait"),
                ("Average queue", "queue"),
            )
        ):
            self._metric_card(row, title, key, column)
            row.grid_columnconfigure(column, weight=1, uniform="metric")

    def _build_intersections(self) -> None:
        section = tk.Frame(self.root, bg=COLORS["page"])
        section.pack(fill="both", expand=True, padx=22)

        heading = tk.Frame(section, bg=COLORS["page"])
        heading.pack(fill="x", pady=(0, 8))
        tk.Label(
            heading,
            text="Intersection network",
            bg=COLORS["page"],
            fg=COLORS["ink"],
            font=("Segoe UI", 12, "bold"),
        ).pack(side="left")
        tk.Label(
            heading,
            text="Live queues, signal phase and agent decisions",
            bg=COLORS["page"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="right")

        grid = tk.Frame(section, bg=COLORS["page"])
        grid.pack(fill="both", expand=True)
        grid.grid_columnconfigure(0, weight=1, uniform="intersection")
        grid.grid_columnconfigure(1, weight=1, uniform="intersection")
        grid.grid_rowconfigure(0, weight=1, uniform="intersection")
        grid.grid_rowconfigure(1, weight=1, uniform="intersection")

        positions = ((0, 0), (0, 1), (1, 0), (1, 1))
        for intersection_id, (row, column) in zip(INTERSECTION_IDS, positions):
            self._build_intersection_card(grid, intersection_id, row, column)

    def _build_intersection_card(self, parent, intersection_id, row, column) -> None:
        card = tk.Frame(
            parent,
            bg=COLORS["card"],
            padx=15,
            pady=12,
            highlightbackground=COLORS["line"],
            highlightthickness=1,
        )
        card.grid(
            row=row,
            column=column,
            sticky="nsew",
            padx=(0, 9 if column == 0 else 0),
            pady=(0, 9 if row == 0 else 0),
        )

        values = {
            "phase": tk.StringVar(value="Waiting for simulation"),
            "elapsed": tk.StringVar(value="Green elapsed: 0 s"),
            "ns": tk.StringVar(value="0 vehicles"),
            "ew": tk.StringVar(value="0 vehicles"),
            "neighbor": tk.StringVar(value="Neighbor pressure: 0.0"),
            "action": tk.StringVar(value="No decision yet"),
        }
        self.card_vars[intersection_id] = values

        title = tk.Frame(card, bg=COLORS["card"])
        title.pack(fill="x")
        tk.Label(
            title,
            text=intersection_id,
            bg=COLORS["card"],
            fg=COLORS["ink"],
            font=("Segoe UI", 13, "bold"),
        ).pack(side="left")
        phase_label = tk.Label(
            title,
            textvariable=values["phase"],
            bg="#eaf4f3",
            fg=COLORS["teal"],
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
        )
        phase_label.pack(side="right")
        self.phase_labels[intersection_id] = phase_label

        tk.Label(
            card,
            textvariable=values["elapsed"],
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(3, 8))

        for direction, key, bar_key in (
            ("North–South", "ns", "ns"),
            ("East–West", "ew", "ew"),
        ):
            line = tk.Frame(card, bg=COLORS["card"])
            line.pack(fill="x", pady=2)
            tk.Label(
                line,
                text=direction,
                width=14,
                anchor="w",
                bg=COLORS["card"],
                fg=COLORS["ink"],
                font=("Segoe UI", 8),
            ).pack(side="left")
            bar = ttk.Progressbar(
                line,
                style="Queue.Horizontal.TProgressbar",
                maximum=20,
                value=0,
            )
            bar.pack(side="left", fill="x", expand=True, padx=6)
            tk.Label(
                line,
                textvariable=values[key],
                width=12,
                anchor="e",
                bg=COLORS["card"],
                fg=COLORS["muted"],
                font=("Segoe UI", 8),
            ).pack(side="right")
            existing = self.queue_bars.get(intersection_id, (None, None))
            self.queue_bars[intersection_id] = (
                bar if bar_key == "ns" else existing[0],
                bar if bar_key == "ew" else existing[1],
            )

        tk.Label(
            card,
            textvariable=values["neighbor"],
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(6, 0))
        tk.Label(
            card,
            textvariable=values["action"],
            bg=COLORS["card"],
            fg=COLORS["blue"],
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(3, 0))

    def _build_footer(self) -> None:
        footer = tk.Frame(self.root, bg=COLORS["card"], padx=22, pady=11)
        footer.pack(fill="x", side="bottom", padx=22, pady=(10, 16))

        self.progress = ttk.Progressbar(
            footer,
            style="Episode.Horizontal.TProgressbar",
            maximum=MAX_EPISODE_STEPS,
            value=0,
        )
        self.progress.pack(fill="x", pady=(0, 8))
        bottom = tk.Frame(footer, bg=COLORS["card"])
        bottom.pack(fill="x")
        tk.Label(
            bottom,
            textvariable=self.status_var,
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(side="left", fill="x", expand=True)
        summary = tk.Frame(bottom, bg=COLORS["card"])
        summary.pack(side="right")
        tk.Label(
            summary,
            text="Trip time",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 5))
        tk.Label(
            summary,
            textvariable=self.metric_vars["trip"],
            bg=COLORS["card"],
            fg=COLORS["ink"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 14))
        tk.Label(
            summary,
            text="Completed",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 5))
        tk.Label(
            summary,
            textvariable=self.metric_vars["completion"],
            bg=COLORS["card"],
            fg=COLORS["ink"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 14))
        tk.Label(
            summary,
            text="Arrived / generated",
            bg=COLORS["card"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 5))
        tk.Label(
            summary,
            textvariable=self.metric_vars["vehicles"],
            bg=COLORS["card"],
            fg=COLORS["ink"],
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")

    def _make_controller(self, name: str, level: str, seed: int):
        model_dir = PROJECT_DIR / "results" / "models"
        if name in ("DQN", "Masked DQN"):
            model_name = "masked_dqn" if name == "Masked DQN" else "dqn"
            prefix = model_dir / f"{model_name}_{level}"
            if not Path(f"{prefix}_shared.npz").is_file():
                raise FileNotFoundError(
                    f"The trained {name} model for {level} traffic is missing."
                )
            return load_dqn_agents(str(prefix), INTERSECTION_IDS)
        if name == "Q-Learning":
            prefix = model_dir / f"q_learning_{level}"
            missing = [
                f"{prefix}_{intersection_id}.npz"
                for intersection_id in INTERSECTION_IDS
                if not Path(f"{prefix}_{intersection_id}.npz").is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"The trained Q-Learning model for {level} traffic is missing."
                )
            return load_q_agents(str(prefix))
        if name == "LongestQueue":
            return build_agents(LongestQueueAgent)
        if name == "Fixed-15s":
            return FixedTimeAgent(green_time=15)
        if name == "Fixed-30s":
            return FixedTimeAgent(green_time=30)
        if name == "Random":
            return build_agents(RandomAgent, seed=seed)
        raise ValueError(f"Unsupported controller: {name}")

    def start(self) -> None:
        try:
            seed = int(self.seed_var.get().strip())
            if seed < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid seed", "Enter a non-negative whole-number seed.")
            return

        self._cancel_tick()
        self.status_var.set("Loading controller and resetting the network…")
        self.root.update_idletasks()
        try:
            selected_level = self.level_var.get()
            selected_controller = self.controller_var.get()
            self.env = TrafficSignalEnv(traffic_level=selected_level, seed=seed)
            self.controller = self._make_controller(selected_controller, selected_level, seed)
            self.states, initial_info = self.env.reset(seed=seed)
            if isinstance(self.controller, dict):
                for agent in self.controller.values():
                    agent.set_training(False)
                    agent.reset()
            else:
                self.controller.set_training(False)
                self.controller.reset()
        except Exception as error:
            self.env = None
            self.controller = None
            self.status_var.set("Could not start the simulation.")
            messagebox.showerror(
                "Simulation could not start",
                f"{error}\n\nCheck that the required models and project libraries are available.",
            )
            return

        self.total_reward = 0.0
        self.steps = 0
        self.last_actions = {}
        self.running = True
        self.paused = False
        self.pause_button.configure(text="Pause", state="normal")
        self.start_button.configure(text="↻  Restart simulation")
        self.status_var.set(
            f"Running {selected_controller} on {selected_level} traffic · seed {seed}."
        )
        self.progress.configure(value=0)
        self._refresh(initial_info)
        self._schedule_tick(80)

    def _schedule_tick(self, delay: int | None = None) -> None:
        if self.running and not self.paused:
            wait = SPEEDS[self.speed_var.get()] if delay is None else delay
            self.after_id = self.root.after(wait, self._tick)

    def _cancel_tick(self) -> None:
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None

    def toggle_pause(self) -> None:
        if not self.running:
            return
        self.paused = not self.paused
        if self.paused:
            self._cancel_tick()
            self.pause_button.configure(text="Resume")
            self.status_var.set("Simulation paused. Resume to continue.")
        else:
            self.pause_button.configure(text="Pause")
            self.status_var.set("Simulation resumed.")
            self._schedule_tick(1)

    def _tick(self) -> None:
        self.after_id = None
        if not self.running or self.paused or self.env is None:
            return

        if isinstance(self.controller, dict):
            actions = {
                intersection_id: self.controller[intersection_id].select_action(
                    self.states[intersection_id]
                )
                for intersection_id in INTERSECTION_IDS
            }
        else:
            actions = self.controller.get_actions(self.env)

        next_states, rewards, terminated, truncated, info = self.env.step(actions)
        self.total_reward += sum(rewards.values())
        self.steps += 1
        self.states = next_states
        self.last_actions = {
            intersection_id: (
                actions[intersection_id],
                info["actions_applied"][intersection_id],
            )
            for intersection_id in INTERSECTION_IDS
        }
        self.progress.configure(value=self.steps)
        self._refresh(info)

        if terminated or truncated or self.steps >= MAX_EPISODE_STEPS:
            self.running = False
            self.paused = False
            self.pause_button.configure(text="Pause", state="disabled")
            self.status_var.set(
                f"Episode complete · {self.steps} decisions · "
                f"{self.level_var.get()} traffic · seed {self.seed_var.get()}."
            )
            return

        self._schedule_tick()

    def _refresh(self, info=None) -> None:
        metrics = info.get("network_metrics", {}) if info else {}
        current_time = self.env.current_time if self.env is not None else 0
        self.metric_vars["time"].set(f"{current_time} / 600 s")
        self.metric_vars["reward"].set(f"{self.total_reward:,.1f}")
        self.metric_vars["wait"].set(
            f"{metrics.get('average_waiting_time', 0.0):.2f} s"
        )
        self.metric_vars["queue"].set(
            f"{metrics.get('episode_average_queue_length', 0.0):.2f}"
        )
        self.metric_vars["trip"].set(
            f"{metrics.get('average_trip_time', 0.0):.2f} s"
        )
        arrived = metrics.get("total_vehicles_arrived", 0)
        generated = metrics.get("total_vehicles_generated", 0)
        completion = 100 * arrived / max(1, generated)
        self.metric_vars["completion"].set(f"{completion:.1f}%")
        self.metric_vars["vehicles"].set(f"{arrived} / {generated}")

        if self.env is None or self.states is None:
            return

        neighbor_index = STATE_FEATURES.index("neighbor_queue_pressure")
        for intersection_id in INTERSECTION_IDS:
            intersection = self.env.intersections[intersection_id]
            values = self.card_vars[intersection_id]
            north_south = len(intersection.queues["north_south"])
            east_west = len(intersection.queues["east_west"])

            if intersection.is_yellow:
                phase_text = "YELLOW"
                phase_color = COLORS["amber"]
            else:
                phase_text = PHASES[intersection.current_phase].replace("_", "–").upper()
                phase_color = COLORS["teal"]
            values["phase"].set(phase_text)
            self.phase_labels[intersection_id].configure(
                fg=phase_color,
                bg="#fff3df" if intersection.is_yellow else "#eaf4f3",
            )
            values["elapsed"].set(
                f"Green elapsed: {intersection.green_elapsed} s"
            )
            values["ns"].set(f"{north_south} vehicles")
            values["ew"].set(f"{east_west} vehicles")
            pressure = float(self.states[intersection_id][neighbor_index])
            values["neighbor"].set(f"Neighbor pressure: {pressure:.1f}")
            ns_bar, ew_bar = self.queue_bars[intersection_id]
            ns_bar.configure(value=min(20, north_south))
            ew_bar.configure(value=min(20, east_west))

            if intersection_id in self.last_actions:
                action, applied = self.last_actions[intersection_id]
                action_text = ACTION_NAMES[action].title()
                suffix = "applied" if applied else "ignored by signal rules"
                values["action"].set(f"Agent action: {action_text} · {suffix}")
            else:
                values["action"].set("Agent action: waiting for first decision")
def main() -> None:
    root = tk.Tk()
    TrafficGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
