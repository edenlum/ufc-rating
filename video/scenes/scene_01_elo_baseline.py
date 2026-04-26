"""
Scene 1: The Elo baseline.

Shows chess Elo applied to UFC and the "compressed rating" problem:
even the all-time #1 barely breaks 1350.

Render:
    manim -pql video/scenes/scene_01_elo_baseline.py EloBaseline
"""

from manim import *


# Palette
BG          = "#0d1117"
FG          = "#e6edf3"
MUTED       = "#8b949e"
ACCENT      = "#f0b429"   # gold — champions
WIN_COLOR   = "#3fb950"
LOSS_COLOR  = "#f85149"
BAR_BASE    = "#30363d"
BAR_ACTIVE  = "#58a6ff"
CHESS_COLOR = "#a371f7"


# Real output from running UPDATEDufceloengine.py on 4_12_26.csv
TOP_10 = [
    ("Jon Jones",            1354.54),
    ("Islam Makhachev",      1320.20),
    ("Georges St-Pierre",    1313.42),
    ("Charles Oliveira",     1254.97),
    ("Khabib Nurmagomedov",  1254.88),
    ("Francis Ngannou",      1233.95),
    ("Kamaru Usman",         1229.45),
    ("Max Holloway",         1228.32),
    ("Alexander Volkanovski",1227.56),
    ("Amanda Nunes",         1223.49),
]


def rating_bar(rating, max_rating=3000, width=6.0, height=0.35,
               active_color=BAR_ACTIVE):
    """A rating bar: a muted track plus a filled portion proportional to rating."""
    track = Rectangle(width=width, height=height,
                      stroke_color=MUTED, stroke_width=1,
                      fill_color=BAR_BASE, fill_opacity=1)
    frac = max(0.0, min(1.0, rating / max_rating))
    fill_w = max(0.01, width * frac)
    fill = Rectangle(width=fill_w, height=height,
                     stroke_width=0,
                     fill_color=active_color, fill_opacity=1)
    fill.align_to(track, LEFT)
    fill.move_to(track.get_left() + RIGHT * fill_w / 2)
    return VGroup(track, fill)


class EloBaseline(Scene):
    def construct(self):
        self.camera.background_color = BG

        self.beat_hook()
        self.beat_formula()
        self.beat_single_fight()
        self.beat_scale_up()
        self.beat_leaderboard()
        self.beat_compression()
        self.beat_fights_per_year()
        self.beat_tease()

    # ----------------------------------------------------------------- beat 1
    def beat_hook(self):
        title = Text("Who is the UFC GOAT?", font="Helvetica",
                     weight=BOLD, color=FG).scale(1.1)
        sub = Text("Let's try the same idea chess uses: Elo.",
                   font="Helvetica", color=MUTED).scale(0.55)
        sub.next_to(title, DOWN, buff=0.4)

        self.play(Write(title), run_time=1.2)
        self.play(FadeIn(sub, shift=UP * 0.2), run_time=0.8)
        self.wait(1.0)
        self.play(FadeOut(title), FadeOut(sub), run_time=0.6)

    # ----------------------------------------------------------------- beat 2
    def beat_formula(self):
        """Motivate Elo from a number line + win-probability curve.

        We build up the intuition in three stages:
          (a) a rating is just a number on a line; two fighters are two dots;
          (b) the *gap* between them should predict who wins — close ratings
              mean uncertainty, a big gap means the favorite is near-certain;
          (c) a sigmoid curve captures that — and *that* curve is the Elo
              expected-score formula.  The update rule then just nudges
              ratings by how surprising the actual result was.
        """
        # ------- (a) the number line with two fighters --------------------
        axis = NumberLine(
            x_range=[800, 1600, 100],
            length=10,
            color=MUTED,
            include_numbers=False,
            include_tip=False,
        )
        axis.shift(DOWN * 0.8)
        # Hand-built tick labels (avoid LaTeX dependency)
        axis_ticks = VGroup()
        for v in (800, 1000, 1200, 1400, 1600):
            t = Text(str(v), font="Menlo", color=MUTED).scale(0.32)
            t.next_to(axis.n2p(v), DOWN, buff=0.18)
            axis_ticks.add(t)
        axis_label = Text("rating",
                          font="Helvetica", color=MUTED).scale(0.4)
        axis_label.next_to(axis, DOWN, buff=0.7)

        dot_a = Dot(axis.n2p(1200), color=WIN_COLOR, radius=0.1)
        dot_b = Dot(axis.n2p(1100), color=BAR_ACTIVE, radius=0.1)
        lbl_a = Text("A", font="Helvetica", weight=BOLD,
                     color=WIN_COLOR).scale(0.5).next_to(dot_a, UP, buff=0.15)
        lbl_b = Text("B", font="Helvetica", weight=BOLD,
                     color=BAR_ACTIVE).scale(0.5).next_to(dot_b, UP, buff=0.15)

        prompt = Text("Two fighters. Their ratings are just numbers.",
                      font="Helvetica", color=FG).scale(0.55)
        prompt.to_edge(UP, buff=1.0)

        self.play(FadeIn(prompt), run_time=0.5)
        self.play(Create(axis), FadeIn(axis_ticks), FadeIn(axis_label),
                  run_time=1.0)
        self.play(FadeIn(dot_a, scale=0.3), FadeIn(lbl_a),
                  FadeIn(dot_b, scale=0.3), FadeIn(lbl_b), run_time=0.7)
        self.wait(0.6)

        # ------- (b) the gap matters -------------------------------------
        prompt_2 = Text("The gap between them should tell us who's favored.",
                        font="Helvetica", color=FG).scale(0.55)
        prompt_2.to_edge(UP, buff=1.0)
        self.play(Transform(prompt, prompt_2), run_time=0.5)

        # Brace under the gap between A and B
        gap_brace = Brace(
            Line(dot_b.get_center(), dot_a.get_center()),
            direction=UP, color=ACCENT, buff=0.1,
        )
        gap_label = MathTex(r"\text{gap} = R_A - R_B = 100",
                            color=ACCENT).scale(0.55)
        gap_label.next_to(gap_brace, UP, buff=0.15)
        self.play(GrowFromCenter(gap_brace), FadeIn(gap_label), run_time=0.8)
        self.wait(0.8)

        # ------- (c) the sigmoid curve -----------------------------------
        prompt_3 = Text("Bigger gap → more certain result.  "
                        "The shape of that relationship *is* Elo.",
                        font="Helvetica", color=FG).scale(0.52)
        prompt_3.to_edge(UP, buff=1.0)
        self.play(Transform(prompt, prompt_3), run_time=0.5)

        # Fade the number line + dots to make room for a P(A wins) plot.
        number_line_group = VGroup(axis, axis_ticks, axis_label,
                                   dot_a, dot_b, lbl_a, lbl_b,
                                   gap_brace, gap_label)
        self.play(
            number_line_group.animate.scale(0.45).to_edge(DOWN, buff=0.4),
            run_time=0.7,
        )

        # Axes for the probability plot
        plot_axes = Axes(
            x_range=[-400, 400, 200],
            y_range=[0, 1, 0.25],
            x_length=6.8,
            y_length=2.3,
            axis_config={"color": MUTED, "stroke_width": 2,
                         "include_ticks": True, "tick_size": 0.05},
            tips=False,
        )
        plot_axes.shift(UP * 0.4)
        x_label = MathTex(r"R_A - R_B", color=MUTED).scale(0.5)
        x_label.next_to(plot_axes.x_axis.get_right(), DOWN, buff=0.2)
        y_label = MathTex(r"P(A\ \text{wins})", color=MUTED).scale(0.5)
        y_label.next_to(plot_axes.y_axis.get_top(), LEFT, buff=0.2)

        curve = plot_axes.plot(
            lambda x: 1.0 / (1.0 + 10 ** (-x / 400.0)),
            color=ACCENT, stroke_width=3,
        )

        self.play(Create(plot_axes), FadeIn(x_label), FadeIn(y_label),
                  run_time=0.8)
        self.play(Create(curve), run_time=1.2)

        # Mark the gap=100 point on the curve
        gap_x = 100
        gap_y = 1.0 / (1.0 + 10 ** (-gap_x / 400.0))
        marker = Dot(plot_axes.c2p(gap_x, gap_y), color=ACCENT, radius=0.09)
        marker_line_x = DashedLine(
            plot_axes.c2p(gap_x, 0), plot_axes.c2p(gap_x, gap_y),
            color=ACCENT, stroke_width=2, dash_length=0.08,
        )
        marker_line_y = DashedLine(
            plot_axes.c2p(gap_x, gap_y), plot_axes.c2p(0, gap_y),
            color=ACCENT, stroke_width=2, dash_length=0.08,
        )
        marker_value = MathTex(rf"P \approx {gap_y:.2f}",
                               color=ACCENT).scale(0.55)
        marker_value.next_to(marker, UR, buff=0.1)

        self.play(Create(marker_line_x), Create(marker_line_y),
                  FadeIn(marker), FadeIn(marker_value), run_time=0.8)
        self.wait(1.0)

        # ------- (d) the formula itself ----------------------------------
        formula = MathTex(
            r"E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}",
            color=FG,
        ).scale(0.95)
        formula.move_to(DOWN * 2.5)

        self.play(
            FadeOut(number_line_group),
            run_time=0.5,
        )
        self.play(
            plot_axes.animate.shift(UP * 0.4),
            curve.animate.shift(UP * 0.4),
            marker.animate.shift(UP * 0.4),
            marker_line_x.animate.shift(UP * 0.4),
            marker_line_y.animate.shift(UP * 0.4),
            marker_value.animate.shift(UP * 0.4),
            x_label.animate.shift(UP * 0.4),
            y_label.animate.shift(UP * 0.4),
            run_time=0.5,
        )
        self.play(Write(formula), run_time=1.1)
        self.wait(1.2)

        # ------- (e) the update rule -------------------------------------
        prompt_4 = Text("After the fight, nudge ratings by the surprise.",
                        font="Helvetica", color=FG).scale(0.55)
        prompt_4.to_edge(UP, buff=1.0)
        self.play(Transform(prompt, prompt_4), run_time=0.5)

        update_line = MathTex(
            r"\Delta R \;=\; K \cdot (S - E)",
            color=FG,
        ).scale(1.1)
        update_line.move_to(DOWN * 1.2)

        note = MathTex(
            r"S \in \{1,\,0.5,\,0\} \quad \text{(win / draw / loss)} "
            r"\qquad K = 40",
            color=MUTED,
        ).scale(0.55)
        note.next_to(update_line, DOWN, buff=0.5)

        # Fade out the plot to make room
        plot_group = VGroup(plot_axes, curve, marker, marker_line_x,
                            marker_line_y, marker_value, x_label, y_label)
        self.play(FadeOut(plot_group), FadeOut(formula), run_time=0.5)
        self.play(Write(update_line), run_time=1.0)
        self.play(FadeIn(note, shift=UP * 0.15), run_time=0.5)
        self.wait(1.4)

        self.play(FadeOut(prompt), FadeOut(update_line), FadeOut(note),
                  run_time=0.5)

    # ----------------------------------------------------------------- beat 3
    def beat_single_fight(self):
        """Two fighters, ratings shown as bars, one fight, update the bars."""
        # Left fighter
        name_a = Text("Fighter A", font="Helvetica", color=FG).scale(0.55)
        elo_a  = Text("1200", font="Menlo", color=FG).scale(0.55)
        bar_a  = rating_bar(1200, max_rating=2000, width=4.0)
        col_a = VGroup(name_a, bar_a, elo_a).arrange(DOWN, buff=0.25)
        col_a.to_edge(LEFT, buff=1.2).shift(UP * 0.3)

        # Right fighter
        name_b = Text("Fighter B", font="Helvetica", color=FG).scale(0.55)
        elo_b  = Text("1100", font="Menlo", color=FG).scale(0.55)
        bar_b  = rating_bar(1100, max_rating=2000, width=4.0)
        col_b = VGroup(name_b, bar_b, elo_b).arrange(DOWN, buff=0.25)
        col_b.to_edge(RIGHT, buff=1.2).shift(UP * 0.3)

        vs = Text("vs", font="Helvetica", weight=BOLD, color=MUTED).scale(0.7)
        vs.move_to(ORIGIN + UP * 0.3)

        self.play(FadeIn(col_a, shift=RIGHT * 0.2),
                  FadeIn(col_b, shift=LEFT * 0.2),
                  FadeIn(vs), run_time=0.8)
        self.wait(0.4)

        # "Fight" — simple flash
        flash = Text("FIGHT", font="Helvetica", weight=BOLD,
                     color=ACCENT).scale(0.9).move_to(vs)
        self.play(Transform(vs, flash), run_time=0.4)
        self.wait(0.25)

        # Compute the Elo update with K=40, A wins
        R_a, R_b, K = 1200, 1100, 40
        E_a = 1 / (1 + 10 ** ((R_b - R_a) / 400))
        delta = round(K * (1 - E_a), 1)
        new_a = R_a + delta
        new_b = R_b - delta

        # Result banner
        result = Text(f"A wins  →  +{delta:.1f}  /  −{delta:.1f}",
                      font="Menlo", color=FG).scale(0.55)
        result.next_to(vs, DOWN, buff=1.8)

        new_bar_a = rating_bar(new_a, max_rating=2000, width=4.0,
                               active_color=WIN_COLOR)
        new_bar_a.move_to(bar_a)
        new_bar_b = rating_bar(new_b, max_rating=2000, width=4.0,
                               active_color=LOSS_COLOR)
        new_bar_b.move_to(bar_b)
        new_elo_a = Text(f"{new_a:.1f}", font="Menlo",
                         color=WIN_COLOR).scale(0.55).move_to(elo_a)
        new_elo_b = Text(f"{new_b:.1f}", font="Menlo",
                         color=LOSS_COLOR).scale(0.55).move_to(elo_b)

        self.play(
            Transform(bar_a, new_bar_a),
            Transform(bar_b, new_bar_b),
            Transform(elo_a, new_elo_a),
            Transform(elo_b, new_elo_b),
            FadeIn(result, shift=UP * 0.15),
            run_time=1.0,
        )
        self.wait(1.4)

        fight_group = VGroup(col_a, col_b, vs, result)
        self.play(FadeOut(fight_group), run_time=0.5)

    # ----------------------------------------------------------------- beat 4
    def beat_scale_up(self):
        """Apply to every UFC fight — cascade of bars shrinking to the list."""
        caption = Text("Apply this to every UFC fight ever.",
                       font="Helvetica", color=MUTED).scale(0.55)
        caption.to_edge(UP, buff=0.9)

        # A grid of small rating bars representing "many fights"
        rows, cols = 6, 12
        grid = VGroup()
        rng = np.random.default_rng(42)
        for _ in range(rows * cols):
            r = rng.integers(800, 1600)
            color = ACCENT if rng.random() < 0.12 else BAR_ACTIVE
            g = rating_bar(r, max_rating=2000, width=0.7, height=0.12,
                           active_color=color)
            grid.add(g)
        grid.arrange_in_grid(rows=rows, cols=cols, buff=0.15)
        grid.scale(0.9).next_to(caption, DOWN, buff=0.6)

        self.play(FadeIn(caption), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.05) for b in grid],
                              lag_ratio=0.015), run_time=1.6)
        self.wait(0.8)

        self.play(FadeOut(grid), FadeOut(caption), run_time=0.5)

    # ----------------------------------------------------------------- beat 5
    def beat_leaderboard(self):
        """Reveal the actual top-10 from our Elo run."""
        header = Text("UFC Elo — Top 10 (current)",
                      font="Helvetica", weight=BOLD, color=FG).scale(0.7)
        header.to_edge(UP, buff=0.6)

        rows = VGroup()
        for i, (name, rating) in enumerate(TOP_10, start=1):
            rank = Text(f"{i:>2}", font="Menlo", color=MUTED).scale(0.45)
            nm   = Text(name, font="Helvetica",
                        color=ACCENT if i == 1 else FG).scale(0.5)
            val  = Text(f"{rating:.2f}", font="Menlo",
                        color=ACCENT if i == 1 else FG).scale(0.5)
            row = VGroup(rank, nm, val)
            # Manual layout: rank left, name middle, rating right
            rank.move_to(LEFT * 4.2)
            nm.move_to(LEFT * 1.2, aligned_edge=LEFT)
            nm.align_to(LEFT * 2.8, LEFT)
            val.move_to(RIGHT * 3.8)
            rows.add(row)
        rows.arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        rows.next_to(header, DOWN, buff=0.4)

        self.play(FadeIn(header), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.15) for r in rows],
                              lag_ratio=0.12), run_time=2.0)
        self.wait(1.2)

        # Keep header + top row visible; move rest off
        self.leaderboard = VGroup(header, rows)
        top_row = rows[0]

        # Pin top row and fade the rest
        self.play(
            *[FadeOut(rows[i]) for i in range(1, len(rows))],
            FadeOut(header),
            run_time=0.6,
        )
        # Center the surviving top row
        self.play(top_row.animate.move_to(UP * 0.5).scale(1.4), run_time=0.7)
        self.jones_row = top_row

    # ----------------------------------------------------------------- beat 6
    def beat_compression(self):
        """Highlight the 1354 vs 2830 gap."""
        # Annotation under Jon Jones
        annot = Text("…only +354 above a debutant (1000).",
                     font="Helvetica", color=MUTED).scale(0.5)
        annot.next_to(self.jones_row, DOWN, buff=0.6)

        self.play(FadeIn(annot, shift=UP * 0.2), run_time=0.7)
        self.wait(1.1)

        # Move Jones row up, reveal chess comparison below
        self.play(
            VGroup(self.jones_row, annot).animate.to_edge(UP, buff=1.0),
            run_time=0.7,
        )

        chess_name = Text("Magnus Carlsen (chess)",
                          font="Helvetica", color=CHESS_COLOR).scale(0.7)
        chess_val  = Text("≈ 2830",
                          font="Menlo", color=CHESS_COLOR).scale(0.7)
        chess_row = VGroup(chess_name, chess_val).arrange(RIGHT, buff=1.2)
        chess_row.move_to(DOWN * 0.5)

        chess_annot = Text("…+1830 above a beginner.",
                           font="Helvetica", color=MUTED).scale(0.5)
        chess_annot.next_to(chess_row, DOWN, buff=0.4)

        self.play(FadeIn(chess_row, shift=UP * 0.2), run_time=0.8)
        self.play(FadeIn(chess_annot, shift=UP * 0.15), run_time=0.5)
        self.wait(1.6)

        # The rhetorical jab
        punch = Text("Why is UFC's GOAT so compressed?",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        punch.to_edge(DOWN, buff=0.9)
        self.play(Write(punch), run_time=1.0)
        self.wait(1.4)

        self.play(
            FadeOut(self.jones_row), FadeOut(annot),
            FadeOut(chess_row), FadeOut(chess_annot),
            FadeOut(punch),
            run_time=0.6,
        )

    # ----------------------------------------------------------------- beat 7
    def beat_fights_per_year(self):
        """Stat: UFC fighters get ~1.68 fights/year; chess GM 50–100."""
        header = Text("How much data do we actually have?",
                      font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        header.to_edge(UP, buff=0.7)

        # Two stat cards side by side
        # UFC card
        ufc_label = Text("UFC fighter", font="Helvetica",
                         color=ACCENT).scale(0.55)
        ufc_big   = Text("1.68", font="Helvetica",
                         weight=BOLD, color=ACCENT).scale(2.4)
        ufc_unit  = Text("fights / active year",
                         font="Helvetica", color=MUTED).scale(0.45)
        ufc_card = VGroup(ufc_label, ufc_big, ufc_unit).arrange(DOWN, buff=0.3)

        # Chess card
        chess_label = Text("Chess GM", font="Helvetica",
                           color=CHESS_COLOR).scale(0.55)
        chess_big   = Text("50–100", font="Helvetica",
                           weight=BOLD, color=CHESS_COLOR).scale(2.4)
        chess_unit  = Text("rated games / year",
                           font="Helvetica", color=MUTED).scale(0.45)
        chess_card = VGroup(chess_label, chess_big, chess_unit).arrange(DOWN, buff=0.3)

        cards = VGroup(ufc_card, chess_card).arrange(RIGHT, buff=3.0)
        cards.next_to(header, DOWN, buff=0.8)

        self.play(FadeIn(header), run_time=0.5)
        self.play(FadeIn(ufc_card, shift=UP * 0.2), run_time=0.8)
        self.wait(0.3)
        self.play(FadeIn(chess_card, shift=UP * 0.2), run_time=0.8)
        self.wait(1.4)

        takeaway = Text(
            "Each fighter gives us a handful of data points.  "
            "Per-fight noise never averages out.",
            font="Helvetica", color=MUTED).scale(0.5)
        takeaway.to_edge(DOWN, buff=1.0)
        self.play(FadeIn(takeaway), run_time=0.8)
        self.wait(1.8)

        self.play(FadeOut(header), FadeOut(cards), FadeOut(takeaway),
                  run_time=0.6)

    # ----------------------------------------------------------------- beat 8
    def beat_tease(self):
        line_1 = Text("We can't make fighters fight more.",
                      font="Helvetica", color=MUTED).scale(0.65)
        line_2 = Text("So we have to use each fight better.",
                      font="Helvetica", weight=BOLD, color=FG).scale(0.75)

        block = VGroup(line_1, line_2).arrange(DOWN, buff=0.5)

        self.play(Write(line_1), run_time=0.9)
        self.wait(0.5)
        self.play(Write(line_2), run_time=1.0)
        self.wait(1.8)
        self.play(FadeOut(block), run_time=0.6)
