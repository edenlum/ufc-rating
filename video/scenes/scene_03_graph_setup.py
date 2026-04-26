"""
Scene 3: The graph setup.

Three fighters become three nodes. Fights become directed edges (winner → loser).
We zoom out to a denser graph to suggest the UFC-scale scope, then pose the
question: what property should the ratings satisfy on this graph?

Render:
    manim -ql video/scenes/scene_03_graph_setup.py GraphSetup
"""

from manim import *
import numpy as np


BG          = "#0d1117"
FG          = "#e6edf3"
MUTED       = "#8b949e"
ACCENT      = "#f0b429"
WIN_COLOR   = "#3fb950"
LOSS_COLOR  = "#f85149"
EDGE_COLOR  = "#8b949e"

A_COLOR = "#58a6ff"
B_COLOR = "#a371f7"
C_COLOR = "#f0b429"


def make_node(letter, color, position, radius=0.45):
    """A filled circle with a letter inside — a 'fighter node'."""
    circle = Circle(radius=radius, color=color, stroke_width=3,
                    fill_color=color, fill_opacity=0.2)
    circle.move_to(position)
    label = Text(letter, font="Helvetica", weight=BOLD,
                 color=color).scale(0.7)
    label.move_to(circle.get_center())
    return VGroup(circle, label)


def directed_edge(src_node, dst_node, color=EDGE_COLOR, stroke_width=3,
                  buff=0.05):
    """A straight arrow from src node's boundary to dst node's boundary."""
    src_c = src_node[0].get_center()
    dst_c = dst_node[0].get_center()
    src_r = src_node[0].width / 2
    dst_r = dst_node[0].width / 2
    direction = dst_c - src_c
    length = np.linalg.norm(direction)
    if length < 1e-6:
        return Arrow(src_c, dst_c, color=color)
    unit = direction / length
    start = src_c + unit * (src_r + buff)
    end   = dst_c - unit * (dst_r + buff)
    return Arrow(start, end, color=color, stroke_width=stroke_width,
                 buff=0, max_tip_length_to_length_ratio=0.15)


class GraphSetup(Scene):
    def construct(self):
        self.camera.background_color = BG

        self.beat_abc_nodes()
        self.beat_edges()
        self.beat_chain_readout()
        self.beat_zoom_out()
        self.beat_reframe()

    # ----------------------------------------------------------------- beat 1
    def beat_abc_nodes(self):
        title = Text("Let's redraw the problem.",
                     font="Helvetica", weight=BOLD, color=FG).scale(0.65)
        title.to_edge(UP, buff=0.6)

        self.play(Write(title), run_time=0.8)
        self.wait(0.3)

        # Three nodes in a triangle pattern
        pos_a = LEFT * 3.0 + UP * 0.3
        pos_b = ORIGIN + UP * 0.3
        pos_c = RIGHT * 3.0 + UP * 0.3

        node_a = make_node("A", A_COLOR, pos_a)
        node_b = make_node("B", B_COLOR, pos_b)
        node_c = make_node("C", C_COLOR, pos_c)

        caption = Text("Each fighter is a node.",
                       font="Helvetica", color=MUTED).scale(0.5)
        caption.to_edge(DOWN, buff=1.4)

        self.play(
            LaggedStart(
                GrowFromCenter(node_a),
                GrowFromCenter(node_b),
                GrowFromCenter(node_c),
                lag_ratio=0.2,
            ),
            run_time=1.2,
        )
        self.play(FadeIn(caption), run_time=0.5)
        self.wait(1.0)

        self.node_a, self.node_b, self.node_c = node_a, node_b, node_c
        self._title = title
        self._caption_1 = caption

    # ----------------------------------------------------------------- beat 2
    def beat_edges(self):
        new_title = Text("Each fight is an arrow: winner → loser.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        new_title.to_edge(UP, buff=0.6)
        self.play(Transform(self._title, new_title), run_time=0.5)
        self.play(FadeOut(self._caption_1), run_time=0.3)

        # Fight 1: A → B
        edge_ab = directed_edge(self.node_a, self.node_b, color=ACCENT)
        edge_ab_label = Text("F1", font="Menlo", color=ACCENT).scale(0.35)
        edge_ab_label.next_to(edge_ab.get_center(), UP, buff=0.15)

        # Fight 2: B → C
        edge_bc = directed_edge(self.node_b, self.node_c, color=ACCENT)
        edge_bc_label = Text("F2", font="Menlo", color=ACCENT).scale(0.35)
        edge_bc_label.next_to(edge_bc.get_center(), UP, buff=0.15)

        self.play(GrowArrow(edge_ab), FadeIn(edge_ab_label), run_time=0.7)
        self.play(GrowArrow(edge_bc), FadeIn(edge_bc_label), run_time=0.7)
        self.wait(0.6)

        self.edge_ab, self.edge_bc = edge_ab, edge_bc
        self.edge_ab_label, self.edge_bc_label = edge_ab_label, edge_bc_label

    # ----------------------------------------------------------------- beat 3
    def beat_chain_readout(self):
        caption = Text(
            "A beat B.  B beat C.  A chain of evidence — all of it lives on "
            "the graph.",
            font="Helvetica", color=MUTED,
        ).scale(0.48)
        caption.to_edge(DOWN, buff=1.1)

        # Highlight the chain by pulsing the edges briefly
        self.play(FadeIn(caption), run_time=0.5)
        self.play(
            self.edge_ab.animate.set_color(WIN_COLOR).set_stroke(width=5),
            self.edge_bc.animate.set_color(WIN_COLOR).set_stroke(width=5),
            self.edge_ab_label.animate.set_color(WIN_COLOR),
            self.edge_bc_label.animate.set_color(WIN_COLOR),
            run_time=0.7,
        )
        self.wait(0.6)
        self.play(
            self.edge_ab.animate.set_color(ACCENT).set_stroke(width=3),
            self.edge_bc.animate.set_color(ACCENT).set_stroke(width=3),
            self.edge_ab_label.animate.set_color(ACCENT),
            self.edge_bc_label.animate.set_color(ACCENT),
            run_time=0.5,
        )
        self.wait(0.5)

        self._chain_caption = caption

    # ----------------------------------------------------------------- beat 4
    def beat_zoom_out(self):
        """Morph the ABC graph into a denser mock UFC-scale graph."""
        new_title = Text("Now do it for every UFC fight.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        new_title.to_edge(UP, buff=0.6)
        self.play(Transform(self._title, new_title), run_time=0.5)
        self.play(FadeOut(self._chain_caption), run_time=0.3)

        # Pull the existing ABC set to the upper-left corner as a "zoom out"
        abc_group = VGroup(
            self.node_a, self.node_b, self.node_c,
            self.edge_ab, self.edge_bc,
            self.edge_ab_label, self.edge_bc_label,
        )
        self.play(
            abc_group.animate.scale(0.38).to_corner(UL, buff=0.6),
            run_time=0.9,
        )
        self.play(
            FadeOut(self.edge_ab_label), FadeOut(self.edge_bc_label),
            run_time=0.3,
        )

        # Generate a mock dense graph on the rest of the screen.
        # Leave the top-left corner free for the zoomed-out ABC and the
        # bottom strip free for the subcaption.
        rng = np.random.default_rng(7)
        n_extra = 40
        x_range = (0.2, 5.8)
        y_range = (-2.0, 1.8)
        positions = []
        tries = 0
        while len(positions) < n_extra and tries < 10_000:
            x = rng.uniform(*x_range)
            y = rng.uniform(*y_range)
            # Minimum separation
            if all((x - xx) ** 2 + (y - yy) ** 2 > 0.55 ** 2
                   for xx, yy in positions):
                positions.append((x, y))
            tries += 1

        # Build nodes (small circles, mostly muted with a few highlighted)
        extra_nodes = VGroup()
        for x, y in positions:
            c = rng.choice([A_COLOR, B_COLOR, C_COLOR, MUTED, MUTED, MUTED, MUTED])
            circ = Circle(radius=0.17, color=c, stroke_width=2,
                          fill_color=c, fill_opacity=0.25)
            circ.move_to([x, y, 0])
            extra_nodes.add(circ)

        self.play(
            LaggedStart(*[GrowFromCenter(n) for n in extra_nodes],
                        lag_ratio=0.02),
            run_time=1.5,
        )

        # Random edges — connect each node to k nearest others with some arrows
        edges_vis = VGroup()
        pts = np.array([n.get_center()[:2] for n in extra_nodes])
        k = 2
        for i, p in enumerate(pts):
            d = np.linalg.norm(pts - p, axis=1)
            order = np.argsort(d)
            for j in order[1:k + 1]:
                if rng.random() < 0.85:
                    s = extra_nodes[i].get_center()
                    e = extra_nodes[j].get_center()
                    direction = e - s
                    L = np.linalg.norm(direction)
                    unit = direction / L
                    s2 = s + unit * 0.18
                    e2 = e - unit * 0.18
                    arr = Arrow(
                        s2, e2, buff=0, color=EDGE_COLOR,
                        stroke_width=1.2,
                        max_tip_length_to_length_ratio=0.07,
                    )
                    edges_vis.add(arr)

        self.play(
            LaggedStart(*[GrowArrow(e) for e in edges_vis], lag_ratio=0.005),
            run_time=2.2,
        )
        self.wait(0.8)

        subcap = Text("Thousands of fighters. Tens of thousands of fights.",
                      font="Helvetica", color=MUTED).scale(0.48)
        subcap.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(subcap), run_time=0.6)
        self.wait(1.6)

        self._big_graph = VGroup(extra_nodes, edges_vis, abc_group)
        self._subcap = subcap

    # ----------------------------------------------------------------- beat 5
    def beat_reframe(self):
        self.play(FadeOut(self._big_graph), FadeOut(self._subcap),
                  FadeOut(self._title), run_time=0.7)

        line_1 = Text(
            "We don't have to assign ratings one fight at a time.",
            font="Helvetica", color=MUTED,
        ).scale(0.55)
        line_2 = Text(
            "We can pick ratings that satisfy a property",
            font="Helvetica", weight=BOLD, color=FG,
        ).scale(0.7)
        line_3 = Text(
            "across the whole graph.",
            font="Helvetica", weight=BOLD, color=ACCENT,
        ).scale(0.7)

        block = VGroup(line_1, line_2, line_3).arrange(DOWN, buff=0.45)

        self.play(FadeIn(line_1, shift=UP * 0.15), run_time=0.8)
        self.wait(0.3)
        self.play(Write(line_2), run_time=1.0)
        self.play(Write(line_3), run_time=0.8)
        self.wait(1.6)

        question = Text("What property?",
                        font="Helvetica", weight=BOLD, color=FG).scale(1.1)
        self.play(
            block.animate.scale(0.8).to_edge(UP, buff=1.0),
            run_time=0.7,
        )
        self.play(Write(question), run_time=0.9)
        self.wait(1.8)

        self.play(FadeOut(block), FadeOut(question), run_time=0.6)
