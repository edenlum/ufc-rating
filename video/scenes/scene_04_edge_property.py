"""
Scene 4: The property — edge weights match a function of ratings.

We left scene 3 with: ratings should satisfy a property across the whole graph.
This scene answers what that property is.

Flow:
  1. Recall "what property?".
  2. An edge in the graph has an observed weight = the win rate between the
     two fighters (Cain Velasquez 2–1 Junior Dos Santos → w = 2/3).
  3. Property: w(a, b) ≈ f(r_a, r_b).
  4. Derive f from three constraints:
       (i)   only the difference Δ = r_a − r_b matters
       (ii)  f(0) = 1/2
       (iii) f → 1 as Δ → +∞, f → 0 as Δ → −∞ (and monotone)
  5. The sigmoid σ(Δ) = e^Δ / (e^Δ + 1) satisfies all three.
  6. Callback to scene 1: same shape, now from first principles.

Render:
    manim -ql video/scenes/scene_04_edge_property.py EdgeProperty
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

CAIN_COLOR = "#58a6ff"
JDS_COLOR  = "#a371f7"


def make_node(letter, color, position, radius=0.42):
    circle = Circle(radius=radius, color=color, stroke_width=3,
                    fill_color=color, fill_opacity=0.2)
    circle.move_to(position)
    label = Text(letter, font="Helvetica", weight=BOLD,
                 color=color).scale(0.65)
    label.move_to(circle.get_center())
    return VGroup(circle, label)


def directed_edge(src_node, dst_node, color=MUTED, stroke_width=3, buff=0.05):
    src_c = src_node[0].get_center()
    dst_c = dst_node[0].get_center()
    src_r = src_node[0].width / 2
    dst_r = dst_node[0].width / 2
    direction = dst_c - src_c
    L = np.linalg.norm(direction)
    unit = direction / L
    start = src_c + unit * (src_r + buff)
    end   = dst_c - unit * (dst_r + buff)
    return Arrow(start, end, color=color, stroke_width=stroke_width,
                 buff=0, max_tip_length_to_length_ratio=0.12)


def sigmoid_nat(x):
    """Natural-log sigmoid: e^x / (e^x + 1) = 1 / (1 + e^-x)."""
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    e = np.exp(x)
    return e / (1.0 + e)


class EdgeProperty(Scene):
    def construct(self):
        self.camera.background_color = BG

        self.beat_recall()
        self.beat_edge_weight()
        self.beat_state_property()
        self.beat_derive_constraints()
        self.beat_sigmoid_reveal()
        self.beat_callback_and_tease()

    # ----------------------------------------------------------------- beat 1
    def beat_recall(self):
        q = Text("What property?", font="Helvetica", weight=BOLD,
                 color=FG).scale(1.1)
        self.play(Write(q), run_time=0.9)
        self.wait(0.6)

        hint = Text("Look at the edges.",
                    font="Helvetica", color=MUTED).scale(0.55)
        hint.next_to(q, DOWN, buff=0.5)
        self.play(FadeIn(hint, shift=UP * 0.15), run_time=0.6)
        self.wait(1.0)

        self.play(FadeOut(q), FadeOut(hint), run_time=0.5)

    # ----------------------------------------------------------------- beat 2
    def beat_edge_weight(self):
        """Real edge: Cain Velasquez 2–1 Junior Dos Santos. Show how
        the edge weight w(a,b) = wins / total fights."""
        header = Text("An edge has a weight: the observed win rate.",
                      font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        header.to_edge(UP, buff=0.6)
        self.play(FadeIn(header), run_time=0.5)

        # Two nodes: Cain (left) and JDS (right)
        cain_pos = LEFT * 3.5 + UP * 0.3
        jds_pos  = RIGHT * 3.5 + UP * 0.3
        cain = make_node("Cain", CAIN_COLOR, cain_pos)
        jds  = make_node("JDS",  JDS_COLOR,  jds_pos)
        self.play(GrowFromCenter(cain), GrowFromCenter(jds), run_time=0.7)

        # Three fight markers on the edge — UFC 131, 155, 166
        # We'll show three small arrows stacked vertically, one per bout,
        # then collapse into a single weighted edge.
        bouts = [
            ("UFC 131", JDS_COLOR, "JDS won (KO)",  +1),  # JDS won
            ("UFC 155", CAIN_COLOR, "Cain won (UD)", -1),  # Cain won
            ("UFC 166", CAIN_COLOR, "Cain won (TKO)", -1),  # Cain won
        ]
        # +1 means arrow points right (Cain → JDS represents Cain LOSS, but
        # let's draw arrow as winner→loser). We'll color the arrow by winner.
        bout_rows = VGroup()
        for i, (event, winner_color, label, _) in enumerate(bouts):
            # Arrow from winner side to loser side
            if winner_color == CAIN_COLOR:
                src, dst = cain, jds
            else:
                src, dst = jds, cain
            arr = directed_edge(src, dst, color=winner_color, stroke_width=2)
            event_lbl = Text(event, font="Menlo", color=MUTED).scale(0.32)
            outcome_lbl = Text(label, font="Menlo",
                               color=winner_color).scale(0.32)
            row = VGroup(arr, event_lbl, outcome_lbl)
            bout_rows.add((arr, event_lbl, outcome_lbl))

        # Place each bout arrow as a stack of three between Cain and JDS
        offsets = [DOWN * 0.6, ORIGIN, UP * 0.6]
        # We'll redraw arrows with shifted endpoints to avoid overlap
        bout_arrows = VGroup()
        bout_event_labels = VGroup()
        bout_outcome_labels = VGroup()
        for (event, winner_color, outcome_label, _), off in zip(bouts, offsets):
            if winner_color == CAIN_COLOR:
                start_pt = cain.get_right() + RIGHT * 0.05 + off
                end_pt   = jds.get_left() + LEFT * 0.05 + off
            else:
                start_pt = jds.get_left() + LEFT * 0.05 + off
                end_pt   = cain.get_right() + RIGHT * 0.05 + off
            a = Arrow(start_pt, end_pt, color=winner_color, stroke_width=2.5,
                      buff=0, max_tip_length_to_length_ratio=0.07)
            ev = Text(event, font="Menlo", color=MUTED).scale(0.3)
            ev.next_to(a, LEFT if winner_color == JDS_COLOR else RIGHT,
                       buff=0.3)
            # Position event labels ABOVE the arrow, near its midpoint
            ev_above = Text(event, font="Menlo", color=MUTED).scale(0.3)
            ev_above.next_to(a.get_center(), UP, buff=0.08)
            ol = Text(outcome_label, font="Menlo",
                      color=winner_color).scale(0.3)
            ol.next_to(a.get_center(), DOWN, buff=0.08)
            bout_arrows.add(a)
            bout_event_labels.add(ev_above)
            bout_outcome_labels.add(ol)

        self.play(
            LaggedStart(*[GrowArrow(a) for a in bout_arrows], lag_ratio=0.3),
            LaggedStart(*[FadeIn(t) for t in bout_event_labels],
                        lag_ratio=0.3),
            LaggedStart(*[FadeIn(t) for t in bout_outcome_labels],
                        lag_ratio=0.3),
            run_time=2.0,
        )
        self.wait(0.8)

        # Collapse to a single edge with weight 2/3
        single_edge = directed_edge(cain, jds, color=CAIN_COLOR,
                                    stroke_width=4)
        weight_label = MathTex(
            r"w(\text{Cain}, \text{JDS}) = \frac{2}{3} \approx 0.67",
            color=ACCENT,
        ).scale(0.7)
        weight_label.next_to(single_edge.get_center(), DOWN, buff=0.4)

        self.play(
            FadeOut(bout_arrows),
            FadeOut(bout_event_labels),
            FadeOut(bout_outcome_labels),
            GrowArrow(single_edge),
            run_time=0.9,
        )
        self.play(Write(weight_label), run_time=1.2)
        self.wait(1.2)

        # Footnote: this is one edge. The same idea applies to every edge.
        footnote = Text(
            "Every edge in the graph has a weight like this — the win rate "
            "between those two fighters.",
            font="Helvetica", color=MUTED,
        ).scale(0.42)
        footnote.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(footnote), run_time=0.6)
        self.wait(1.5)

        self._edge_group = VGroup(
            header, cain, jds, single_edge, weight_label, footnote,
        )
        # Save the nodes/edge for the next beat
        self.cain_node = cain
        self.jds_node = jds
        self.single_edge = single_edge
        self.weight_label = weight_label
        self.beat2_header = header
        self.beat2_footnote = footnote

    # ----------------------------------------------------------------- beat 3
    def beat_state_property(self):
        new_header = Text("The ratings should predict that weight.",
                          font="Helvetica", weight=BOLD,
                          color=FG).scale(0.6)
        new_header.to_edge(UP, buff=0.6)
        self.play(Transform(self.beat2_header, new_header), run_time=0.5)
        self.play(FadeOut(self.beat2_footnote), run_time=0.3)

        # Tag each node with a rating label
        r_cain = MathTex(r"r_{\text{Cain}}", color=CAIN_COLOR).scale(0.6)
        r_cain.next_to(self.cain_node, UP, buff=0.2)
        r_jds  = MathTex(r"r_{\text{JDS}}",  color=JDS_COLOR).scale(0.6)
        r_jds.next_to(self.jds_node,  UP, buff=0.2)

        self.play(FadeIn(r_cain, shift=DOWN * 0.1),
                  FadeIn(r_jds,  shift=DOWN * 0.1), run_time=0.6)

        # The property
        prop = MathTex(
            r"w(a, b) \;\approx\; f(r_a, r_b)",
            color=FG,
        ).scale(0.95)
        prop.move_to(DOWN * 1.6)

        # Connect: replace the numeric weight with a binding to f
        binding = MathTex(
            r"\frac{2}{3} \;\approx\; "
            r"f(r_{\text{Cain}}, r_{\text{JDS}})",
            color=ACCENT,
        ).scale(0.6)
        binding.move_to(self.weight_label)

        self.play(Write(prop), run_time=1.0)
        self.wait(0.6)
        self.play(Transform(self.weight_label, binding), run_time=0.8)
        self.wait(1.4)

        question = Text("What is f?",
                        font="Helvetica", weight=BOLD,
                        color=ACCENT).scale(0.85)
        question.to_edge(DOWN, buff=0.5)
        self.play(Write(question), run_time=0.8)
        self.wait(1.4)

        self._property_group = VGroup(
            r_cain, r_jds, prop, question,
        )
        # Keep edge_group + property_group around to fade in next beat
        self._beat3_state = VGroup(
            self.beat2_header,
            self.cain_node, self.jds_node,
            self.single_edge, self.weight_label,
            r_cain, r_jds, prop, question,
        )

    # ----------------------------------------------------------------- beat 4
    def beat_derive_constraints(self):
        """Derive f from three constraints, each shown as its own card."""
        self.play(FadeOut(self._beat3_state), run_time=0.6)

        title = Text("Three things f has to do.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.5)

        # ---------- Constraint (i): only the difference matters ----------
        con1_header = Text("(i)  Only the difference matters.",
                           font="Helvetica", weight=BOLD,
                           color=ACCENT).scale(0.55)
        con1_header.next_to(title, DOWN, buff=0.5)

        # Two scenarios: ratings (1000, 900) vs (1200, 1100). Same Δ = 100.
        # Show that f should give the same answer.
        scenario_y = -0.3

        def make_scenario(r_a, r_b, x_center, dot_a_color=CAIN_COLOR,
                          dot_b_color=JDS_COLOR):
            line = NumberLine(
                x_range=[800, 1300, 100],
                length=4.0, color=MUTED,
                include_numbers=False, include_tip=False,
            )
            line.move_to([x_center, scenario_y, 0])
            # tick labels
            for v in (800, 1000, 1200):
                t = Text(str(v), font="Menlo", color=MUTED).scale(0.28)
                t.next_to(line.n2p(v), DOWN, buff=0.15)
                line.add(t)
            d_a = Dot(line.n2p(r_a), color=dot_a_color, radius=0.085)
            d_b = Dot(line.n2p(r_b), color=dot_b_color, radius=0.085)
            return VGroup(line, d_a, d_b)

        scenario_left  = make_scenario(1000, 900, -3.5)
        scenario_right = make_scenario(1200, 1100, 3.5)

        delta_label_l = MathTex(r"\Delta = 100",
                                color=ACCENT).scale(0.55)
        delta_label_l.next_to(scenario_left, UP, buff=0.4)
        delta_label_r = MathTex(r"\Delta = 100",
                                color=ACCENT).scale(0.55)
        delta_label_r.next_to(scenario_right, UP, buff=0.4)

        equals_sign = MathTex(
            r"f \;\stackrel{!}{=}\; f", color=FG,
        ).scale(0.7)
        equals_sign.move_to(ORIGIN + DOWN * 0.3)

        self.play(Write(con1_header), run_time=0.5)
        self.play(FadeIn(scenario_left), FadeIn(scenario_right),
                  FadeIn(delta_label_l), FadeIn(delta_label_r),
                  run_time=0.9)
        self.play(FadeIn(equals_sign), run_time=0.5)

        conclusion_1 = MathTex(
            r"\Rightarrow\; f(r_a, r_b) = f(\Delta), "
            r"\quad \Delta = r_a - r_b",
            color=FG,
        ).scale(0.65)
        conclusion_1.to_edge(DOWN, buff=0.8)
        self.play(Write(conclusion_1), run_time=1.0)
        self.wait(1.2)

        constraint_1_group = VGroup(
            con1_header, scenario_left, scenario_right,
            delta_label_l, delta_label_r, equals_sign, conclusion_1,
        )
        self.play(FadeOut(constraint_1_group), run_time=0.5)

        # ---------- Constraint (ii): f(0) = 1/2 -------------------------
        con2_header = Text("(ii)  Equal strength → coin flip.",
                           font="Helvetica", weight=BOLD,
                           color=ACCENT).scale(0.55)
        con2_header.next_to(title, DOWN, buff=0.5)

        eq2 = MathTex(r"f(0) \;=\; \tfrac{1}{2}",
                      color=FG).scale(1.1)
        eq2.move_to(ORIGIN)

        self.play(Write(con2_header), run_time=0.5)
        self.play(Write(eq2), run_time=0.9)
        self.wait(1.4)

        constraint_2_group = VGroup(con2_header, eq2)
        self.play(FadeOut(constraint_2_group), run_time=0.5)

        # ---------- Constraint (iii): limits ----------------------------
        con3_header = Text("(iii)  The stronger you are, the more you win.",
                           font="Helvetica", weight=BOLD,
                           color=ACCENT).scale(0.55)
        con3_header.next_to(title, DOWN, buff=0.5)

        eq3a = MathTex(r"f(\Delta) \;\to\; 1", color=WIN_COLOR).scale(0.85)
        sub3a = MathTex(r"\text{as } \Delta \to +\infty",
                        color=MUTED).scale(0.55)
        col_a = VGroup(eq3a, sub3a).arrange(DOWN, buff=0.2)

        eq3b = MathTex(r"f(\Delta) \;\to\; 0", color=LOSS_COLOR).scale(0.85)
        sub3b = MathTex(r"\text{as } \Delta \to -\infty",
                        color=MUTED).scale(0.55)
        col_b = VGroup(eq3b, sub3b).arrange(DOWN, buff=0.2)

        cols = VGroup(col_a, col_b).arrange(RIGHT, buff=2.0)
        cols.move_to(ORIGIN)

        and_monotone = Text("(and monotone increasing in between)",
                            font="Helvetica", color=MUTED).scale(0.45)
        and_monotone.next_to(cols, DOWN, buff=0.7)

        self.play(Write(con3_header), run_time=0.5)
        self.play(FadeIn(col_a, shift=UP * 0.15), run_time=0.7)
        self.play(FadeIn(col_b, shift=UP * 0.15), run_time=0.7)
        self.play(FadeIn(and_monotone), run_time=0.5)
        self.wait(1.6)

        constraint_3_group = VGroup(con3_header, cols, and_monotone)
        self.play(FadeOut(constraint_3_group), FadeOut(title), run_time=0.5)

    # ----------------------------------------------------------------- beat 5
    def beat_sigmoid_reveal(self):
        """Reveal the sigmoid as the function satisfying all three."""
        title = Text("One function checks every box.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        title.to_edge(UP, buff=0.6)
        self.play(FadeIn(title), run_time=0.5)

        formula = MathTex(
            r"f(\Delta) \;=\; \frac{e^{\Delta}}{e^{\Delta} + 1}",
            color=ACCENT,
        ).scale(1.1)
        formula.move_to(UP * 1.4)
        self.play(Write(formula), run_time=1.4)

        # Plot the curve and verify each constraint visually
        axes = Axes(
            x_range=[-5, 5, 1],
            y_range=[0, 1, 0.25],
            x_length=8.0,
            y_length=2.6,
            axis_config={"color": MUTED, "stroke_width": 2,
                         "include_ticks": True, "tick_size": 0.05},
            tips=False,
        )
        axes.shift(DOWN * 1.2)
        x_label = MathTex(r"\Delta", color=MUTED).scale(0.55)
        x_label.next_to(axes.x_axis.get_right(), DOWN, buff=0.2)
        y_label = MathTex(r"f(\Delta)", color=MUTED).scale(0.55)
        y_label.next_to(axes.y_axis.get_top(), LEFT, buff=0.2)

        curve = axes.plot(sigmoid_nat, color=ACCENT, stroke_width=3)

        self.play(Create(axes), FadeIn(x_label), FadeIn(y_label),
                  run_time=0.8)
        self.play(Create(curve), run_time=1.2)

        # Verify constraint (ii): f(0) = 1/2
        zero_dot = Dot(axes.c2p(0, 0.5), color=WIN_COLOR, radius=0.09)
        zero_h = DashedLine(axes.c2p(0, 0.5), axes.c2p(-5, 0.5),
                            color=WIN_COLOR, stroke_width=2,
                            dash_length=0.08)
        zero_v = DashedLine(axes.c2p(0, 0.5), axes.c2p(0, 0),
                            color=WIN_COLOR, stroke_width=2,
                            dash_length=0.08)
        zero_lbl = MathTex(r"f(0)=\tfrac{1}{2}",
                           color=WIN_COLOR).scale(0.5)
        zero_lbl.next_to(zero_dot, UR, buff=0.1)
        self.play(FadeIn(zero_dot), Create(zero_h), Create(zero_v),
                  FadeIn(zero_lbl), run_time=0.8)
        self.wait(0.8)

        # Verify constraint (iii): limits at ±∞ (point near edges)
        right_dot = Dot(axes.c2p(4.5, sigmoid_nat(4.5)),
                        color=ACCENT, radius=0.07)
        right_lbl = MathTex(r"\to 1", color=ACCENT).scale(0.5)
        right_lbl.next_to(right_dot, UP, buff=0.1)

        left_dot = Dot(axes.c2p(-4.5, sigmoid_nat(-4.5)),
                       color=ACCENT, radius=0.07)
        left_lbl = MathTex(r"\to 0", color=ACCENT).scale(0.5)
        left_lbl.next_to(left_dot, DOWN, buff=0.1)

        self.play(FadeIn(right_dot), FadeIn(right_lbl),
                  FadeIn(left_dot), FadeIn(left_lbl), run_time=0.7)
        self.wait(1.2)

        self._sigmoid_group = VGroup(
            title, formula, axes, x_label, y_label, curve,
            zero_dot, zero_h, zero_v, zero_lbl,
            right_dot, right_lbl, left_dot, left_lbl,
        )

    # ----------------------------------------------------------------- beat 6
    def beat_callback_and_tease(self):
        # Replace title with callback
        new_title = Text("We've seen this curve before.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        new_title.to_edge(UP, buff=0.6)
        # Find the original title in the group and transform it
        # (it's the first element)
        orig_title = self._sigmoid_group[0]
        self.play(Transform(orig_title, new_title), run_time=0.6)

        callback = Text(
            "It's exactly Elo's expected-score curve from scene 1 — "
            "the same shape, just on a different scale.",
            font="Helvetica", color=MUTED,
        ).scale(0.45)
        callback.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(callback), run_time=0.7)
        self.wait(1.6)

        # Tease the next scene
        self.play(FadeOut(self._sigmoid_group), FadeOut(callback),
                  run_time=0.7)

        line_1 = Text("We have the property:",
                      font="Helvetica", color=MUTED).scale(0.6)
        line_2 = MathTex(
            r"w(a, b) \;\approx\; \sigma(r_a - r_b) "
            r"\;\;\text{on every edge}",
            color=ACCENT,
        ).scale(0.85)
        line_3 = Text("Now we just have to find the ratings.",
                      font="Helvetica", weight=BOLD, color=FG).scale(0.65)

        block = VGroup(line_1, line_2, line_3).arrange(DOWN, buff=0.55)
        block.move_to(ORIGIN)

        self.play(FadeIn(line_1), run_time=0.5)
        self.play(Write(line_2), run_time=1.2)
        self.play(Write(line_3), run_time=0.9)
        self.wait(2.0)
        self.play(FadeOut(block), run_time=0.6)
