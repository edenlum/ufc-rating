"""
Scene 7: Method weight — not every win pushes the same.

Scene 6 fixed time. But the loss it minimized still treated a 3-second
KO and a razor-thin split decision as the same evidence (w = 1). This
scene replaces the binary score with a continuous weight per fight:
KO = 1.00, U-DEC = 0.85, M-DEC = 0.75, S-DEC = 0.65, DQ = 0.55,
Draw = 0.50.

The two leaderboards in beat 5 are real outputs:
  binary peak top-10           rolling_bt/rolling_ratings_binary.csv
  method-weighted peak top-10  rolling_bt/rolling_ratings.csv

Render:
    manim -ql video/scenes/scene_07_method_weight.py MethodWeight
"""

from manim import *


BG          = "#0d1117"
FG          = "#e6edf3"
MUTED       = "#8b949e"
ACCENT      = "#f0b429"
WIN_COLOR   = "#3fb950"
LOSS_COLOR  = "#f85149"
JONES_COLOR = "#58a6ff"


METHOD_W_TABLE = [
    ("KO / TKO",            "1.00", WIN_COLOR),
    ("Submission",          "1.00", WIN_COLOR),
    ("Unanimous Decision",  "0.85", FG),
    ("Majority Decision",   "0.75", FG),
    ("Split Decision",      "0.65", LOSS_COLOR),
    ("Draw",                "0.50", MUTED),
]

# Top-10 by peak rating, rolling-BT, ≥10 fights.
# binary  → rolling_ratings_binary.csv  (every win = 1.0)
# method  → rolling_ratings.csv         (continuous w)
BINARY_PEAK = [
    ("Islam Makhachev",      2277),
    ("Kamaru Usman",         2233),
    ("Merab Dvalishvili",    2226),
    ("Jon Jones",            2217),
    ("Georges St-Pierre",    2216),
    ("Daniel Cormier",       2206),
    ("Anderson Silva",       2205),
    ("Khabib Nurmagomedov",  2198),
    ("Tony Ferguson",        2186),
    ("Francis Ngannou",      2173),
]
METHOD_PEAK = [
    ("Islam Makhachev",      2174),
    ("Daniel Cormier",       2145),
    ("Anderson Silva",       2136),
    ("Khabib Nurmagomedov",  2126),
    ("Kamaru Usman",         2122),
    ("Jon Jones",            2116),
    ("Georges St-Pierre",    2104),
    ("Cain Velasquez",       2098),
    ("Tony Ferguson",        2098),
    ("Francis Ngannou",      2093),
]


class MethodWeight(Scene):
    def construct(self):
        self.camera.background_color = BG

        self.beat_recap()
        self.beat_two_fights()
        self.beat_method_table()
        self.beat_updated_objective()
        self.beat_leaderboards()
        self.beat_wrap()

    # ----------------------------------------------------------------- beat 1
    def beat_recap(self):
        line1 = Text("Time is fixed.", font="Helvetica",
                     weight=BOLD, color=FG).scale(0.85)
        line2 = Text("But every win still counts the same.",
                     font="Helvetica", color=MUTED).scale(0.6)
        line2.next_to(line1, DOWN, buff=0.5)

        self.play(Write(line1), run_time=0.7)
        self.play(FadeIn(line2, shift=UP * 0.15), run_time=0.5)
        self.wait(1.4)
        self.play(FadeOut(VGroup(line1, line2)), run_time=0.4)

    # ----------------------------------------------------------------- beat 2
    def beat_two_fights(self):
        title = Text("Two wins. Different evidence.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        # KO box (left)
        ko_box = RoundedRectangle(width=5.5, height=2.0, corner_radius=0.15,
                                  stroke_color=WIN_COLOR, stroke_width=2,
                                  fill_color=BG, fill_opacity=1)
        ko_lbl = Text("Silva KOs Forrest in 3:23",
                      font="Helvetica", color=WIN_COLOR).scale(0.5)
        ko_w   = MathTex(r"w = 1", color=WIN_COLOR).scale(0.7)
        ko_inner = VGroup(ko_lbl, ko_w).arrange(DOWN, buff=0.3)
        ko_inner.move_to(ko_box.get_center())
        ko_group = VGroup(ko_box, ko_inner).to_edge(LEFT, buff=1.0).shift(UP * 0.3)

        # Split decision box (right)
        sd_box = RoundedRectangle(width=5.5, height=2.0, corner_radius=0.15,
                                  stroke_color=LOSS_COLOR, stroke_width=2,
                                  fill_color=BG, fill_opacity=1)
        sd_lbl = Text("Bonfim wins 29-28, 28-29, 29-28",
                      font="Helvetica", color=LOSS_COLOR).scale(0.5)
        sd_w  = MathTex(r"w = 1\ ?", color=LOSS_COLOR).scale(0.7)
        sd_inner = VGroup(sd_lbl, sd_w).arrange(DOWN, buff=0.3)
        sd_inner.move_to(sd_box.get_center())
        sd_group = VGroup(sd_box, sd_inner).to_edge(RIGHT, buff=1.0).shift(UP * 0.3)

        self.play(FadeIn(ko_group, shift=UP * 0.2),
                  FadeIn(sd_group, shift=UP * 0.2), run_time=0.9)

        gripe = Text(
            "Same w. Same push on the rating. We're throwing away the method.",
            font="Helvetica", color=MUTED,
        ).scale(0.48)
        gripe.to_edge(DOWN, buff=0.7)
        self.play(FadeIn(gripe), run_time=0.7)
        self.wait(1.8)

        self._beat2 = VGroup(title, ko_group, sd_group, gripe)
        self.play(FadeOut(self._beat2), run_time=0.5)

    # ----------------------------------------------------------------- beat 3
    def beat_method_table(self):
        title = Text("Let w depend on how decisive the win was.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        rows = VGroup()
        for method, w_val, color in METHOD_W_TABLE:
            method_t = Text(method, font="Helvetica", color=color).scale(0.55)
            arrow = MathTex(r"\Rightarrow", color=MUTED).scale(0.6)
            w_t = MathTex(rf"w = {w_val}", color=color).scale(0.6)
            row = VGroup(method_t, arrow, w_t).arrange(RIGHT, buff=0.35)
            rows.add(row)
        rows.arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        rows.move_to(ORIGIN).shift(DOWN * 0.1)

        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows],
                              lag_ratio=0.12), run_time=2.0)
        self.wait(1.4)

        sub = Text(
            "Decisive finishes push the rating harder than razor-thin decisions.",
            font="Helvetica", color=MUTED,
        ).scale(0.45)
        sub.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(sub), run_time=0.6)
        self.wait(1.4)

        self._beat3 = VGroup(title, rows, sub)
        self.play(FadeOut(self._beat3), run_time=0.5)

    # ----------------------------------------------------------------- beat 4
    def beat_updated_objective(self):
        title = Text("The loss, with continuous w.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        # Old binary loss (greyed out)
        old_lbl = Text("before:", font="Helvetica", color=MUTED).scale(0.45)
        old_eq = MathTex(
            r"-\,\log \sigma\bigl(r_{\text{winner}} - r_{\text{loser}}\bigr)",
            color=MUTED,
        ).scale(0.75)
        old_row = VGroup(old_lbl, old_eq).arrange(RIGHT, buff=0.5)

        # New cross-entropy loss with w
        new_lbl = Text("now:", font="Helvetica", color=ACCENT).scale(0.5)
        new_eq = MathTex(
            r"-\bigl[\,w\,\log \sigma(\Delta) + (1 - w)\,\log \sigma(-\Delta)\,\bigr]",
            color=ACCENT,
        ).scale(0.85)
        new_row = VGroup(new_lbl, new_eq).arrange(RIGHT, buff=0.5)

        stack = VGroup(old_row, new_row).arrange(DOWN, buff=0.9, aligned_edge=LEFT)
        stack.move_to(ORIGIN)

        self.play(FadeIn(old_row), run_time=0.6)
        self.wait(0.4)
        self.play(FadeIn(new_lbl), Write(new_eq), run_time=1.4)
        self.wait(0.6)

        # Tiny callouts: w → 1 vs w = 0.65
        callouts = VGroup(
            Text("w = 1.00 → all the push", font="Helvetica",
                 color=WIN_COLOR).scale(0.42),
            Text("w = 0.65 → 65% of the push", font="Helvetica",
                 color=LOSS_COLOR).scale(0.42),
        ).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        callouts.next_to(stack, DOWN, buff=0.7)
        self.play(FadeIn(callouts), run_time=0.7)
        self.wait(1.6)

        self._beat4 = VGroup(title, stack, callouts)
        self.play(FadeOut(self._beat4), run_time=0.5)

    # ----------------------------------------------------------------- beat 5
    def beat_leaderboards(self):
        title = Text("Top-10 peak: same fights, two scoring rules.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.55)
        title.to_edge(UP, buff=0.5)
        self.play(FadeIn(title), run_time=0.4)

        # Track rank changes
        binary_ranks = {name: i for i, (name, _) in enumerate(BINARY_PEAK, 1)}
        method_ranks = {name: i for i, (name, _) in enumerate(METHOD_PEAK, 1)}

        def build_column(data, header_text, ranks_lookup_other,
                         show_arrows: bool):
            header = Text(header_text, font="Helvetica",
                          weight=BOLD, color=MUTED).scale(0.42)
            rows = VGroup()
            for i, (name, rating) in enumerate(data, 1):
                rank_t = Text(f"{i:>2}", font="Menlo",
                              color=MUTED).scale(0.36)
                nm_t = Text(name, font="Helvetica", color=FG).scale(0.4)
                val_t = Text(f"{rating}", font="Menlo", color=FG).scale(0.4)

                # arrow showing how this fighter moved relative to other column
                arrow_t = Text("", font="Menlo", color=MUTED).scale(0.36)
                if show_arrows:
                    other = ranks_lookup_other.get(name)
                    if other is None:
                        arrow_t = Text("NEW", font="Menlo",
                                       color=WIN_COLOR).scale(0.32)
                    else:
                        delta = other - i  # positive = climbed
                        if delta > 0:
                            arrow_t = Text(f"▲{delta}", font="Menlo",
                                           color=WIN_COLOR).scale(0.36)
                        elif delta < 0:
                            arrow_t = Text(f"▼{-delta}", font="Menlo",
                                           color=LOSS_COLOR).scale(0.36)
                        else:
                            arrow_t = Text("—", font="Menlo",
                                           color=MUTED).scale(0.36)

                row = VGroup(rank_t, nm_t, val_t, arrow_t)\
                    .arrange(RIGHT, buff=0.25)
                rows.add(row)
            rows.arrange(DOWN, buff=0.18, aligned_edge=LEFT)
            col = VGroup(header, rows).arrange(DOWN, buff=0.35,
                                                aligned_edge=LEFT)
            return col

        left = build_column(
            BINARY_PEAK, "binary  w ∈ {0, 1}",
            method_ranks, show_arrows=False,
        )
        right = build_column(
            METHOD_PEAK, "method-weighted  w ∈ [0.5, 1]",
            binary_ranks, show_arrows=True,
        )

        cols = VGroup(left, right).arrange(RIGHT, buff=1.2, aligned_edge=UP)
        cols.next_to(title, DOWN, buff=0.5)

        self.play(FadeIn(left), run_time=0.8)
        self.wait(0.4)
        self.play(FadeIn(right), run_time=1.0)
        self.wait(2.0)

        sub = Text(
            "Finishers climb (Cormier, Silva, Khabib, Cain). "
            "Decision-heavy resumes drift down.",
            font="Helvetica", color=MUTED,
        ).scale(0.42)
        sub.to_edge(DOWN, buff=0.4)
        self.play(FadeIn(sub), run_time=0.7)
        self.wait(2.2)

        self._beat5 = VGroup(title, cols, sub)
        self.play(FadeOut(self._beat5), run_time=0.5)

    # ----------------------------------------------------------------- beat 6
    def beat_wrap(self):
        line1 = Text("Time + method.", font="Helvetica",
                     weight=BOLD, color=FG).scale(0.85)
        line2 = Text(
            "Each fight pushes ratings by how recent — and how decisive — it is.",
            font="Helvetica", color=MUTED,
        ).scale(0.5)
        line2.next_to(line1, DOWN, buff=0.5)

        self.play(Write(line1), run_time=0.8)
        self.play(FadeIn(line2, shift=UP * 0.15), run_time=0.6)
        self.wait(2.0)
        self.play(FadeOut(VGroup(line1, line2)), run_time=0.5)
