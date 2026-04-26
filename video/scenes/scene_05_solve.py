"""
Scene 5: Solving for the ratings.

We have the property:  σ(r_a − r_b) ≈ w(a, b)   on every edge.

This scene finds r — and reveals that *Elo was doing exactly one gradient
step on this objective, one fight at a time, in time order.*

Render:
    manim -ql video/scenes/scene_05_solve.py Solve
"""

from manim import *
import numpy as np


BG          = "#0d1117"
FG          = "#e6edf3"
MUTED       = "#8b949e"
ACCENT      = "#f0b429"
WIN_COLOR   = "#3fb950"
LOSS_COLOR  = "#f85149"
BAR_ACTIVE  = "#58a6ff"
ELO_COLOR   = "#a371f7"
BT_COLOR    = "#3fb950"


# Top-10 leaderboards (real numbers)
ELO_TOP10 = [   # from scene 1, baseline Elo on 4_12_26.csv
    ("Jon Jones",            1354.5),
    ("Islam Makhachev",      1320.2),
    ("Georges St-Pierre",    1313.4),
    ("Charles Oliveira",     1255.0),
    ("Khabib Nurmagomedov",  1254.9),
    ("Francis Ngannou",      1234.0),
    ("Kamaru Usman",         1229.5),
    ("Max Holloway",         1228.3),
    ("Alexander Volkanovski",1227.6),
    ("Amanda Nunes",         1223.5),
]

BT_TOP10 = [    # from bt/bt_ratings.csv
    ("Ilia Topuria",         2278.7),
    ("Islam Makhachev",      2277.9),
    ("Khamzat Chimaev",      2273.5),
    ("Jon Jones",            2256.9),
    ("Movsar Evloev",        2229.9),
    ("Khabib Nurmagomedov",  2215.6),
    ("Alexander Volkanovski",2209.9),
    ("Shavkat Rakhmonov",    2199.4),
    ("Dricus Du Plessis",    2196.1),
    ("Ian Machado Garry",    2172.7),
]


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    e = np.exp(x)
    return e / (1.0 + e)


def neg_log_sigma(x):
    """−log σ(x), numerically stable. The single-fight loss when the
    winner had rating advantage Δ = x."""
    if x >= 0:
        return float(np.log1p(np.exp(-x)))
    return float(-x + np.log1p(np.exp(x)))


class Solve(Scene):
    def construct(self):
        self.camera.background_color = BG

        self.beat_recap()
        self.beat_one_fight_loss()
        self.beat_total_loss()
        self.beat_gradient()
        self.beat_step()
        self.beat_elo_shock()
        self.beat_compare()
        self.beat_tease_time()

    # ----------------------------------------------------------------- beat 1
    def beat_recap(self):
        prop = MathTex(
            r"\sigma(r_a - r_b) \;\approx\; w(a, b)",
            color=ACCENT,
        ).scale(0.95)

        sub = Text("on every edge of the graph",
                   font="Helvetica", color=MUTED).scale(0.5)
        sub.next_to(prop, DOWN, buff=0.4)

        ask = Text("Now find r.", font="Helvetica",
                   weight=BOLD, color=FG).scale(0.85)
        ask.next_to(sub, DOWN, buff=0.9)

        block = VGroup(prop, sub, ask).move_to(ORIGIN)

        self.play(Write(prop), run_time=1.0)
        self.play(FadeIn(sub), run_time=0.4)
        self.wait(0.4)
        self.play(Write(ask), run_time=0.7)
        self.wait(1.2)
        self.play(FadeOut(block), run_time=0.5)

    # ----------------------------------------------------------------- beat 2
    def beat_one_fight_loss(self):
        title = Text("One fight: how wrong are we?",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        # Setup: A beat B. We want σ(Δ) close to 1.
        setup = MathTex(
            r"\Delta \,=\, r_{\text{winner}} - r_{\text{loser}}",
            color=MUTED,
        ).scale(0.55)
        want = MathTex(
            r"\text{want } \sigma(\Delta) \;\to\; 1",
            color=FG,
        ).scale(0.6)
        loss_def = MathTex(
            r"\text{loss}(\Delta) \;=\; -\log \sigma(\Delta)",
            color=ACCENT,
        ).scale(0.7)

        defs = VGroup(setup, want, loss_def).arrange(DOWN, buff=0.35)
        defs.to_edge(LEFT, buff=0.8).shift(UP * 0.1)

        self.play(Write(setup), run_time=0.6)
        self.play(Write(want), run_time=0.6)
        self.play(Write(loss_def), run_time=0.9)

        # Plot the loss curve
        axes = Axes(
            x_range=[-4, 4, 1],
            y_range=[0, 4, 1],
            x_length=5.5,
            y_length=3.0,
            axis_config={"color": MUTED, "stroke_width": 2,
                         "include_ticks": True, "tick_size": 0.05},
            tips=False,
        )
        axes.to_edge(RIGHT, buff=0.8).shift(UP * 0.0)
        x_label = MathTex(r"\Delta", color=MUTED).scale(0.55)
        x_label.next_to(axes.x_axis.get_right(), DOWN, buff=0.2)
        y_label = MathTex(r"-\log\sigma(\Delta)", color=MUTED).scale(0.5)
        y_label.next_to(axes.y_axis.get_top(), UP, buff=0.1)

        curve = axes.plot(neg_log_sigma, color=ACCENT, stroke_width=3,
                          x_range=[-4, 4])

        self.play(Create(axes), FadeIn(x_label), FadeIn(y_label),
                  run_time=0.7)
        self.play(Create(curve), run_time=1.2)

        # Two annotated regions
        bad_dot = Dot(axes.c2p(-2.5, neg_log_sigma(-2.5)),
                      color=LOSS_COLOR, radius=0.07)
        bad_lbl = Text("we predicted the wrong fighter",
                       font="Helvetica", color=LOSS_COLOR).scale(0.35)
        bad_lbl.next_to(bad_dot, UP, buff=0.15)

        good_dot = Dot(axes.c2p(2.5, neg_log_sigma(2.5)),
                       color=WIN_COLOR, radius=0.07)
        good_lbl = Text("our ratings agree with the result",
                        font="Helvetica", color=WIN_COLOR).scale(0.35)
        good_lbl.next_to(good_dot, UR, buff=0.15)

        self.play(FadeIn(bad_dot), FadeIn(bad_lbl), run_time=0.6)
        self.wait(0.6)
        self.play(FadeIn(good_dot), FadeIn(good_lbl), run_time=0.6)
        self.wait(1.4)

        self._beat2_group = VGroup(
            title, defs, axes, x_label, y_label, curve,
            bad_dot, bad_lbl, good_dot, good_lbl,
        )

    # ----------------------------------------------------------------- beat 3
    def beat_total_loss(self):
        new_title = Text("Sum across all fights.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        new_title.to_edge(UP, buff=0.6)
        self.play(
            Transform(self._beat2_group[0], new_title),
            FadeOut(VGroup(*self._beat2_group[1:])),
            run_time=0.6,
        )

        big_loss = MathTex(
            r"L(r) \;=\; -\!\sum_{\text{fights}} "
            r"\log \sigma(r_{\text{winner}} - r_{\text{loser}})",
            color=FG,
        ).scale(0.95)
        big_loss.move_to(UP * 0.4)

        objective = Text("Pick r that minimizes L.",
                         font="Helvetica", color=ACCENT).scale(0.6)
        objective.next_to(big_loss, DOWN, buff=0.7)

        self.play(Write(big_loss), run_time=1.4)
        self.play(FadeIn(objective, shift=UP * 0.15), run_time=0.6)
        self.wait(1.6)

        self._loss_group = VGroup(self._beat2_group[0], big_loss, objective)
        self.play(FadeOut(self._loss_group), run_time=0.5)

    # ----------------------------------------------------------------- beat 4
    def beat_gradient(self):
        title = Text("Which way is downhill?",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        # Differentiate one term wrt r_winner
        line1 = MathTex(
            r"\frac{\partial \,\text{loss}}{\partial r_{\text{winner}}} "
            r"\;=\; -\bigl(1 - \sigma(\Delta)\bigr)",
            color=FG,
        ).scale(0.85)
        line1.move_to(UP * 0.6)

        explain = Text(
            "the surprise: how much our σ underpredicted the actual win",
            font="Helvetica", color=MUTED,
        ).scale(0.45)
        explain.next_to(line1, DOWN, buff=0.5)

        self.play(Write(line1), run_time=1.4)
        self.play(FadeIn(explain), run_time=0.5)
        self.wait(1.0)

        # Symmetric for loser
        line2 = MathTex(
            r"\frac{\partial \,\text{loss}}{\partial r_{\text{loser}}} "
            r"\;=\; +\bigl(1 - \sigma(\Delta)\bigr)",
            color=FG,
        ).scale(0.85)
        line2.next_to(explain, DOWN, buff=0.6)

        self.play(Write(line2), run_time=1.0)
        self.wait(1.4)

        self._grad_group = VGroup(title, line1, explain, line2)
        self.play(FadeOut(self._grad_group), run_time=0.5)

    # ----------------------------------------------------------------- beat 5
    def beat_step(self):
        title = Text("So step in the descent direction.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        update_w = MathTex(
            r"r_{\text{winner}} \;\leftarrow\; "
            r"r_{\text{winner}} + \eta\,(1 - \sigma(\Delta))",
            color=BT_COLOR,
        ).scale(0.85)
        update_l = MathTex(
            r"r_{\text{loser}}\;\;\, \leftarrow\; "
            r"r_{\text{loser}}\;\, - \eta\,(1 - \sigma(\Delta))",
            color=LOSS_COLOR,
        ).scale(0.85)
        block = VGroup(update_w, update_l).arrange(DOWN, buff=0.5)
        block.move_to(ORIGIN)

        self.play(Write(update_w), run_time=1.2)
        self.play(Write(update_l), run_time=1.0)
        self.wait(1.6)

        self._step_group = VGroup(title, block)
        # Keep around for the next beat — it'll morph into the Elo update.
        self._step_block = block
        self._step_title = title

    # ----------------------------------------------------------------- beat 6
    def beat_elo_shock(self):
        # Replace title
        new_title = Text("…wait. We've seen this before.",
                         font="Helvetica", weight=BOLD,
                         color=ACCENT).scale(0.62)
        new_title.to_edge(UP, buff=0.6)
        self.play(Transform(self._step_title, new_title), run_time=0.6)

        # Show the Elo update beside it
        bt_label = Text("BT gradient step",
                        font="Helvetica", color=BT_COLOR).scale(0.45)
        bt_label.next_to(self._step_block, UP, buff=0.4, aligned_edge=LEFT)

        elo_update = MathTex(
            r"R \;\leftarrow\; R + K\,(S - E)",
            color=ELO_COLOR,
        ).scale(0.95)

        elo_label = Text("Elo update (scene 1)",
                         font="Helvetica", color=ELO_COLOR).scale(0.45)

        elo_box = VGroup(elo_label, elo_update).arrange(DOWN, buff=0.3,
                                                         aligned_edge=LEFT)

        # Move the BT block to the left, place Elo to the right
        self.play(
            self._step_block.animate.scale(0.85).to_edge(LEFT, buff=0.8)
            .shift(DOWN * 0.2),
            FadeIn(bt_label.move_to(self._step_block.get_top() + UP * 0.5
                                    + LEFT * 1.5),
                   shift=UP * 0.1),
            run_time=0.7,
        )
        elo_box.to_edge(RIGHT, buff=1.0).shift(DOWN * 0.2)
        self.play(FadeIn(elo_box, shift=UP * 0.2), run_time=0.7)
        self.wait(0.6)

        # The mapping
        mapping = MathTex(
            r"\eta = K, \quad S = 1, \quad E = \sigma(\Delta)",
            color=FG,
        ).scale(0.65)
        mapping.to_edge(DOWN, buff=1.4)
        self.play(Write(mapping), run_time=1.2)
        self.wait(1.0)

        punch = Text(
            "Elo is one gradient step on this loss — for one fight, "
            "in time order, never revisited.",
            font="Helvetica", weight=BOLD, color=FG,
        ).scale(0.48)
        punch.to_edge(DOWN, buff=0.5)
        self.play(Write(punch), run_time=1.4)
        self.wait(2.0)

        self._shock_group = VGroup(
            self._step_title, self._step_block, bt_label,
            elo_box, mapping, punch,
        )
        self.play(FadeOut(self._shock_group), run_time=0.6)

    # ----------------------------------------------------------------- beat 7
    def beat_compare(self):
        title = Text("Iterate over all fights, until convergence.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.55)
        title.to_edge(UP, buff=0.5)
        self.play(FadeIn(title), run_time=0.5)

        sub = Text("(per-coordinate Newton on L, ~90 sweeps, < 1 second)",
                   font="Helvetica", color=MUTED).scale(0.4)
        sub.next_to(title, DOWN, buff=0.2)
        self.play(FadeIn(sub), run_time=0.4)

        # Two leaderboards: Elo on the left, BT on the right
        elo_header = Text("Baseline Elo (scene 1)",
                          font="Helvetica", weight=BOLD,
                          color=ELO_COLOR).scale(0.5)
        bt_header  = Text("Bradley-Terry (this scene)",
                          font="Helvetica", weight=BOLD,
                          color=BT_COLOR).scale(0.5)

        elo_rows = self._make_leaderboard(ELO_TOP10, ELO_COLOR,
                                          baseline=1000)
        bt_rows  = self._make_leaderboard(BT_TOP10, BT_COLOR,
                                          baseline=1500)

        elo_block = VGroup(elo_header, elo_rows).arrange(DOWN, buff=0.3,
                                                          aligned_edge=LEFT)
        bt_block  = VGroup(bt_header, bt_rows).arrange(DOWN, buff=0.3,
                                                       aligned_edge=LEFT)

        elo_block.to_edge(LEFT, buff=0.7).shift(DOWN * 0.4)
        bt_block.to_edge(RIGHT, buff=0.7).shift(DOWN * 0.4)

        self.play(FadeIn(elo_header), FadeIn(bt_header), run_time=0.5)
        self.play(
            LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in elo_rows],
                        lag_ratio=0.08),
            LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in bt_rows],
                        lag_ratio=0.08),
            run_time=2.0,
        )
        self.wait(1.5)

        # Spread annotation
        spread_elo = Text("spread: +355",
                          font="Menlo", color=ELO_COLOR).scale(0.4)
        spread_bt  = Text("spread: +779",
                          font="Menlo", color=BT_COLOR).scale(0.4)
        spread_elo.next_to(elo_block, DOWN, buff=0.4, aligned_edge=LEFT)
        spread_bt.next_to(bt_block,  DOWN, buff=0.4, aligned_edge=LEFT)
        self.play(FadeIn(spread_elo), FadeIn(spread_bt), run_time=0.6)
        self.wait(1.6)

        self._compare_group = VGroup(
            title, sub, elo_block, bt_block, spread_elo, spread_bt,
        )

    def _make_leaderboard(self, top10, color, baseline):
        rows = VGroup()
        for i, (name, rating) in enumerate(top10, start=1):
            rank = Text(f"{i:>2}", font="Menlo", color=MUTED).scale(0.36)
            nm = Text(name, font="Helvetica",
                      color=color if i == 1 else FG).scale(0.42)
            val = Text(f"{rating:.0f}", font="Menlo",
                       color=color if i == 1 else FG).scale(0.40)
            row = VGroup(rank, nm, val).arrange(RIGHT, buff=0.35)
            rows.add(row)
        rows.arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        return rows

    # ----------------------------------------------------------------- beat 8
    def beat_tease_time(self):
        # Highlight the absences in BT
        # (GSP and Anderson Silva are missing; BT favors active stars.)
        self.play(FadeOut(self._compare_group), run_time=0.6)

        line_1 = Text("Bigger spread. Every fight used.",
                      font="Helvetica", color=MUTED).scale(0.55)
        line_2 = Text("But the model still treats every fight as equally "
                      "informative…",
                      font="Helvetica", color=FG).scale(0.55)
        line_3 = Text("…even ones from twenty years ago.",
                      font="Helvetica", weight=BOLD,
                      color=ACCENT).scale(0.65)

        block = VGroup(line_1, line_2, line_3).arrange(DOWN, buff=0.45)
        block.move_to(ORIGIN)

        self.play(FadeIn(line_1), run_time=0.6)
        self.wait(0.4)
        self.play(FadeIn(line_2), run_time=0.7)
        self.wait(0.6)
        self.play(Write(line_3), run_time=1.0)
        self.wait(1.8)

        next_up = Text("Next: time.",
                       font="Helvetica", weight=BOLD, color=FG).scale(0.85)
        self.play(
            block.animate.scale(0.7).to_edge(UP, buff=1.5),
            run_time=0.7,
        )
        self.play(Write(next_up), run_time=0.8)
        self.wait(1.6)
        self.play(FadeOut(block), FadeOut(next_up), run_time=0.6)
