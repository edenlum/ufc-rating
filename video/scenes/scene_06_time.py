"""
Scene 6: Time, the simple way (rolling-window forward only).

Static BT collapses a fighter's prime and decline into one number.
Fix: process fights chronologically by year. Each year is its own BT
fit, anchored to last year's ratings. Forward only — no smoother, no
future-touching-past confusion.

Method weight is the *next* scene; this scene keeps every win equal
(binary w) so the only new idea on screen is time.

The trajectory data plotted in beats 4–5 is the real output of
`rolling_bt/rolling_solver.py --binary`.

Render:
    manim -ql video/scenes/scene_06_time.py Time
"""

from manim import *
import numpy as np


BG          = "#0d1117"
FG          = "#e6edf3"
MUTED       = "#8b949e"
ACCENT      = "#f0b429"
WIN_COLOR   = "#3fb950"
LOSS_COLOR  = "#f85149"

SILVA_COLOR = "#f0b429"
JONES_COLOR = "#58a6ff"
GSP_COLOR   = "#a371f7"


# Real rolling-BT trajectories with BINARY w (time-only baseline).
# Source: rolling_bt/rolling_graph_binary.json
SILVA_TRAJ = [
    ("2006-10-14", 1913.8), ("2007-10-20", 2109.3), ("2008-10-25", 2137.5),
    ("2009-10-24", 2096.9), ("2010-10-23", 2175.6), ("2011-11-05", 2191.8),
    ("2012-10-13", 2205.3), ("2013-11-06", 1929.8), ("2014-10-25", 1792.4),
    ("2016-11-05", 1626.3), ("2017-11-04", 1866.7), ("2019-11-02", 1659.4),
    ("2020-10-31", 1530.4),
]
JONES_TRAJ = [
    ("2008-10-25", 1618.2), ("2009-10-24", 1781.0), ("2010-10-23", 1827.3),
    ("2011-11-05", 2057.0), ("2012-10-13", 2190.4), ("2013-11-06", 2217.0),
    ("2014-10-25", 2134.1), ("2015-10-24", 2175.6), ("2016-11-05", 2099.9),
    ("2019-11-02", 2190.4), ("2020-10-31", 2129.4), ("2023-11-04", 2155.6),
    ("2025-11-01", 2108.0),
]
GSP_TRAJ = [
    ("2004-10-22", 1693.4), ("2005-11-05", 1808.3), ("2006-10-14", 1988.0),
    ("2007-10-20", 1943.1), ("2008-10-25", 2103.8), ("2009-10-24", 2215.6),
    ("2010-10-23", 2142.0), ("2011-11-05", 2150.9), ("2013-11-06", 2158.5),
    ("2014-10-25", 2215.7), ("2017-11-04", 2179.0),
]

# Top-10 by peak rating (rolling-BT, binary w, ≥10 fights),
# from rolling_ratings_binary.csv
PEAK_TOP10 = [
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


def _date_to_year(s):
    y, m, d = (int(x) for x in s.split("-"))
    return y + (m - 1) / 12.0 + (d - 1) / 365.0


class Time(Scene):
    def construct(self):
        self.camera.background_color = BG

        self.beat_static_failed_silva()
        self.beat_forward_idea()
        self.beat_period_objective()
        self.beat_silva_trajectory()
        self.beat_jones_and_gsp()
        self.beat_peak_leaderboard()

    # ----------------------------------------------------------------- beat 1
    def beat_static_failed_silva(self):
        name = Text("Anderson Silva", font="Helvetica",
                    weight=BOLD, color=SILVA_COLOR).scale(0.95)
        record = Text("17 wins  •  7 losses",
                      font="Menlo", color=MUTED).scale(0.5)
        record.next_to(name, DOWN, buff=0.35)

        bt_line = Text("Static BT rank:  105.",
                       font="Helvetica", color=LOSS_COLOR).scale(0.6)
        bt_line.next_to(record, DOWN, buff=0.6)

        why = Text("His prime can't share a rating with his decline.",
                   font="Helvetica", color=FG).scale(0.55)
        why.next_to(bt_line, DOWN, buff=0.6)

        self.play(Write(name), run_time=0.9)
        self.play(FadeIn(record, shift=UP * 0.15), run_time=0.4)
        self.wait(0.4)
        self.play(FadeIn(bt_line, shift=UP * 0.15), run_time=0.5)
        self.wait(0.5)
        self.play(FadeIn(why, shift=UP * 0.15), run_time=0.6)
        self.wait(1.6)
        self.play(FadeOut(VGroup(name, record, bt_line, why)), run_time=0.5)

    # ----------------------------------------------------------------- beat 2
    def beat_forward_idea(self):
        title = Text("Solve forward in time, one year at a time.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        # Timeline 2006 → 2025 with year tick marks; sweep highlight
        axis = NumberLine(
            x_range=[2006, 2026, 1],
            length=11.0, color=MUTED,
            include_numbers=False, include_tip=False,
        )
        axis.shift(DOWN * 0.4)
        ticks = VGroup()
        for y in range(2006, 2026):
            t = Line(axis.n2p(y) + DOWN * 0.07, axis.n2p(y) + UP * 0.07,
                     color=MUTED, stroke_width=1.5)
            ticks.add(t)
        labels = VGroup()
        for y in (2006, 2010, 2015, 2020, 2025):
            lab = Text(str(y), font="Menlo", color=MUTED).scale(0.32)
            lab.next_to(axis.n2p(y), DOWN, buff=0.18)
            labels.add(lab)

        self.play(Create(axis), FadeIn(ticks), FadeIn(labels), run_time=0.7)

        # Animate a "highlight band" sweeping period by period
        # Show 4 representative years to keep it brisk
        sweep_years = [2008, 2012, 2016, 2020]
        for i, yr in enumerate(sweep_years):
            band = Rectangle(
                width=axis.n2p(yr + 1)[0] - axis.n2p(yr)[0],
                height=0.7, color=ACCENT, fill_color=ACCENT, fill_opacity=0.25,
                stroke_width=0,
            )
            band.move_to([(axis.n2p(yr)[0] + axis.n2p(yr + 1)[0]) / 2,
                          axis.n2p(yr)[1], 0])
            label = Text(f"period {yr}", font="Menlo",
                         color=ACCENT).scale(0.35)
            label.next_to(band, UP, buff=0.18)
            self.play(FadeIn(band), FadeIn(label), run_time=0.3)
            self.play(FadeOut(band), FadeOut(label), run_time=0.25)

        # Persistent caption
        caption = Text(
            "Each year: take last year's ratings as a starting point, "
            "fit this year's fights, save.",
            font="Helvetica", color=MUTED,
        ).scale(0.45)
        caption.to_edge(DOWN, buff=0.6)
        self.play(FadeIn(caption), run_time=0.6)
        self.wait(1.4)

        self._beat2 = VGroup(title, axis, ticks, labels, caption)
        self.play(FadeOut(self._beat2), run_time=0.5)

    # ----------------------------------------------------------------- beat 3
    def beat_period_objective(self):
        title = Text("One year's objective.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        # Match-this-year-s-fights term (binary: just Σ over winner→loser)
        eq_fights = MathTex(
            r"-\!\!\sum_{\text{fights in year}}\!\!"
            r"\log \sigma\bigl(r_{\text{winner}} - r_{\text{loser}}\bigr)",
            color=ACCENT,
        ).scale(0.85)
        lbl_fights = Text("match this year's fights",
                          font="Helvetica", color=ACCENT).scale(0.45)

        eq_anchor = MathTex(
            r"+\,\frac{\lambda}{2} \sum_i \bigl(r_i - r_i^{\text{prev}}\bigr)^2",
            color=JONES_COLOR,
        ).scale(0.85)
        lbl_anchor = Text("stay close to last year's rating",
                          font="Helvetica", color=JONES_COLOR).scale(0.45)

        col_fights = VGroup(lbl_fights, eq_fights).arrange(DOWN, buff=0.35)
        col_anchor = VGroup(lbl_anchor, eq_anchor).arrange(DOWN, buff=0.35)

        col_fights.move_to(UP * 0.4)
        col_anchor.next_to(col_fights, DOWN, buff=0.7)

        self.play(FadeIn(lbl_fights), Write(eq_fights), run_time=1.2)
        self.play(FadeIn(lbl_anchor), Write(eq_anchor), run_time=1.2)
        self.wait(1.2)

        # The forward-only emphasis
        sub = Text(
            "→ solve.  Save.  Move to next year.  No looking back.",
            font="Helvetica", color=MUTED,
        ).scale(0.45)
        sub.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(sub), run_time=0.6)
        self.wait(1.4)

        self._beat3 = VGroup(title, col_fights, col_anchor, sub)
        self.play(FadeOut(self._beat3), run_time=0.5)

    # ----------------------------------------------------------------- beat 4
    def beat_silva_trajectory(self):
        title = Text("Anderson Silva, year by year.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        title.to_edge(UP, buff=0.5)
        self.play(FadeIn(title), run_time=0.4)

        # Axes covering 2004-2026, ratings 1480-2300
        axes = Axes(
            x_range=[2004, 2026, 1],
            y_range=[1480, 2300, 100],
            x_length=10.5,
            y_length=4.5,
            axis_config={"color": MUTED, "stroke_width": 2,
                         "include_ticks": False},
            tips=False,
        )
        axes.shift(DOWN * 0.4)

        x_ticks = VGroup()
        for x in (2005, 2010, 2015, 2020, 2025):
            t = Text(str(x), font="Menlo", color=MUTED).scale(0.32)
            t.next_to(axes.c2p(x, 1480), DOWN, buff=0.15)
            x_ticks.add(t)

        y_ticks = VGroup()
        for y in (1500, 1700, 1900, 2100, 2300):
            t = Text(str(y), font="Menlo", color=MUTED).scale(0.32)
            t.next_to(axes.c2p(2004, y), LEFT, buff=0.15)
            y_ticks.add(t)

        self.play(Create(axes), FadeIn(x_ticks), FadeIn(y_ticks),
                  run_time=0.8)

        silva_pts = [axes.c2p(_date_to_year(d), r) for d, r in SILVA_TRAJ]
        silva_curve = VMobject(color=SILVA_COLOR, stroke_width=3.5)\
            .set_points_smoothly(silva_pts)
        silva_dots = VGroup(*[Dot(p, color=SILVA_COLOR, radius=0.07)
                              for p in silva_pts])
        silva_label = Text("Anderson Silva",
                           font="Helvetica", color=SILVA_COLOR).scale(0.42)
        silva_label.next_to(silva_pts[0], UR, buff=0.15)

        self.play(Create(silva_curve), run_time=2.4)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in silva_dots],
                              lag_ratio=0.05), run_time=0.8)
        self.play(FadeIn(silva_label), run_time=0.3)

        # Annotate peak and current
        peak_pt = max(SILVA_TRAJ, key=lambda x: x[1])
        peak_dot = Dot(axes.c2p(_date_to_year(peak_pt[0]), peak_pt[1]),
                       color=ACCENT, radius=0.10, stroke_color=ACCENT,
                       stroke_width=2)
        peak_lbl = MathTex(rf"\text{{peak}} = {peak_pt[1]:.0f}",
                           color=ACCENT).scale(0.5)
        peak_lbl.next_to(peak_dot, UP, buff=0.18)

        cur_pt = SILVA_TRAJ[-1]
        cur_dot = Dot(axes.c2p(_date_to_year(cur_pt[0]), cur_pt[1]),
                      color=LOSS_COLOR, radius=0.10, stroke_color=LOSS_COLOR,
                      stroke_width=2)
        cur_lbl = MathTex(rf"\text{{2020}} = {cur_pt[1]:.0f}",
                          color=LOSS_COLOR).scale(0.5)
        cur_lbl.next_to(cur_dot, DR, buff=0.18)

        self.play(FadeIn(peak_dot), FadeIn(peak_lbl),
                  FadeIn(cur_dot), FadeIn(cur_lbl), run_time=0.8)

        bt_callback = Text("Static BT had him at 1916 — flat.",
                           font="Helvetica", color=MUTED).scale(0.42)
        bt_callback.to_edge(DOWN, buff=0.4)
        self.play(FadeIn(bt_callback), run_time=0.5)
        self.wait(1.6)

        # Save chart for next beat
        self._chart_axes = axes
        self._chart_xticks = x_ticks
        self._chart_yticks = y_ticks
        self._chart_title = title
        self._silva_artifacts = VGroup(silva_curve, silva_dots, silva_label,
                                       peak_dot, peak_lbl, cur_dot, cur_lbl,
                                       bt_callback)

    # ----------------------------------------------------------------- beat 5
    def beat_jones_and_gsp(self):
        new_title = Text("Two more careers, three different shapes.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.55)
        new_title.to_edge(UP, buff=0.5)
        self.play(Transform(self._chart_title, new_title), run_time=0.5)

        # Fade peak/current/bt-callback annotations to declutter
        cleanup = VGroup(*self._silva_artifacts[3:])  # peak/current/bt
        self.play(FadeOut(cleanup), run_time=0.4)

        axes = self._chart_axes
        jones_pts = [axes.c2p(_date_to_year(d), r) for d, r in JONES_TRAJ]
        jones_curve = VMobject(color=JONES_COLOR, stroke_width=3.5)\
            .set_points_smoothly(jones_pts)
        jones_dots = VGroup(*[Dot(p, color=JONES_COLOR, radius=0.06)
                               for p in jones_pts])
        jones_label = Text("Jon Jones",
                           font="Helvetica", color=JONES_COLOR).scale(0.42)
        jones_label.next_to(jones_pts[-1], UR, buff=0.15)

        gsp_pts = [axes.c2p(_date_to_year(d), r) for d, r in GSP_TRAJ]
        gsp_curve = VMobject(color=GSP_COLOR, stroke_width=3.5)\
            .set_points_smoothly(gsp_pts)
        gsp_dots = VGroup(*[Dot(p, color=GSP_COLOR, radius=0.06)
                             for p in gsp_pts])
        gsp_label = Text("Georges St-Pierre",
                         font="Helvetica", color=GSP_COLOR).scale(0.42)
        gsp_label.next_to(gsp_pts[-1], UR, buff=0.15)

        self.play(Create(jones_curve), FadeIn(jones_dots),
                  FadeIn(jones_label), run_time=1.6)
        self.play(Create(gsp_curve), FadeIn(gsp_dots),
                  FadeIn(gsp_label), run_time=1.6)
        self.wait(1.6)

        self._beat5 = VGroup(
            self._chart_title, axes,
            self._chart_xticks, self._chart_yticks,
            self._silva_artifacts[0], self._silva_artifacts[1],
            self._silva_artifacts[2],
            jones_curve, jones_dots, jones_label,
            gsp_curve, gsp_dots, gsp_label,
        )
        self.play(FadeOut(self._beat5), run_time=0.6)

    # ----------------------------------------------------------------- beat 6
    def beat_peak_leaderboard(self):
        title = Text("Top 10 by peak rating",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.4)

        rows = VGroup()
        highlight_idx = None
        for i, (name, rating) in enumerate(PEAK_TOP10, start=1):
            color = SILVA_COLOR if name == "Anderson Silva" else FG
            if name == "Anderson Silva":
                highlight_idx = i - 1
            rank = Text(f"{i:>2}", font="Menlo", color=MUTED).scale(0.42)
            nm = Text(name, font="Helvetica", color=color).scale(0.5)
            val = Text(f"{rating}", font="Menlo", color=color).scale(0.5)
            row = VGroup(rank, nm, val).arrange(RIGHT, buff=0.4)
            rows.add(row)
        rows.arrange(DOWN, buff=0.20, aligned_edge=LEFT)
        rows.next_to(title, DOWN, buff=0.5)

        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows],
                              lag_ratio=0.10), run_time=2.0)
        self.wait(0.8)

        if highlight_idx is not None:
            silva_row = rows[highlight_idx]
            box = SurroundingRectangle(silva_row, color=SILVA_COLOR,
                                       buff=0.08, stroke_width=2)
            annot = Text("static BT had him at rank 105.",
                         font="Helvetica", color=LOSS_COLOR).scale(0.45)
            annot.next_to(box, RIGHT, buff=0.5)
            self.play(Create(box), FadeIn(annot), run_time=0.7)
            self.wait(1.6)

        wrap = Text(
            "Forward in time. Peak and current become two different numbers.",
            font="Helvetica", color=MUTED,
        ).scale(0.45)
        wrap.to_edge(DOWN, buff=0.85)

        tease = Text(
            "But every win still counts the same — KO or split decision. Next.",
            font="Helvetica", color=ACCENT,
        ).scale(0.45)
        tease.to_edge(DOWN, buff=0.4)

        self.play(FadeIn(wrap), run_time=0.6)
        self.wait(0.8)
        self.play(FadeIn(tease), run_time=0.6)
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)
