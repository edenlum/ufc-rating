"""
Scene 2: Information waste.

Three fighters A, B, C.
- A beats B  → A, B update.
- B beats C  → B, C update. *A stays frozen* even though the result is
  informative about A.

Standard Elo is a single forward pass — later evidence never flows back to
earlier fighters. We end by setting up the graph framing for scene 3.

Render:
    manim -ql video/scenes/scene_02_information_waste.py InformationWaste
"""

from manim import *


# Palette — same as scene 1
BG          = "#0d1117"
FG          = "#e6edf3"
MUTED       = "#8b949e"
ACCENT      = "#f0b429"
WIN_COLOR   = "#3fb950"
LOSS_COLOR  = "#f85149"
BAR_BASE    = "#30363d"
BAR_ACTIVE  = "#58a6ff"

# Distinct colors per fighter for this scene
A_COLOR = "#58a6ff"   # blue
B_COLOR = "#a371f7"   # purple
C_COLOR = "#f0b429"   # gold


class FighterCard(VGroup):
    """A rounded card with a letter avatar and a rating bar + number.

    Used as the visual unit that morphs later into a graph node.
    """

    CARD_W = 2.3
    CARD_H = 2.1
    BAR_W  = 1.8
    BAR_H  = 0.22

    def __init__(self, letter, color, rating=1000, max_rating=1400):
        super().__init__()
        self.letter = letter
        self.color_main = color
        self.max_rating = max_rating
        self._rating = rating

        card = RoundedRectangle(
            width=self.CARD_W, height=self.CARD_H, corner_radius=0.12,
            stroke_color=color, stroke_width=2,
            fill_color=BG, fill_opacity=1,
        )

        avatar = Circle(radius=0.42, color=color,
                        stroke_width=2, fill_color=color, fill_opacity=0.18)
        initial = Text(letter, font="Helvetica", weight=BOLD,
                       color=color).scale(0.75)
        initial.move_to(avatar.get_center())
        avatar_group = VGroup(avatar, initial)
        avatar_group.move_to(card.get_top() + DOWN * 0.55)

        bar_track = Rectangle(
            width=self.BAR_W, height=self.BAR_H,
            stroke_color=MUTED, stroke_width=1,
            fill_color=BAR_BASE, fill_opacity=1,
        )
        bar_fill = self._make_fill(rating, color)
        bar = VGroup(bar_track, bar_fill)
        bar.move_to(card.get_center() + DOWN * 0.3)

        elo_text = Text(f"{rating:.0f}", font="Menlo", color=FG).scale(0.4)
        elo_text.next_to(bar, DOWN, buff=0.18)

        self.card = card
        self.avatar_group = avatar_group
        self.bar_track = bar_track
        self.bar_fill = bar_fill
        self.elo_text = elo_text
        self.add(card, avatar_group, bar, elo_text)
        # Keep bar's sub-mobject order so we can swap fills later
        self.bar = bar

    def _make_fill(self, rating, color):
        frac = max(0.0, min(1.0, rating / self.max_rating))
        w = max(0.01, self.BAR_W * frac)
        fill = Rectangle(width=w, height=self.BAR_H, stroke_width=0,
                         fill_color=color, fill_opacity=1)
        fill.align_to(self.bar_track if hasattr(self, "bar_track")
                      else Rectangle(width=self.BAR_W, height=self.BAR_H),
                      LEFT)
        return fill

    def update_rating(self, scene, new_rating, direction=+1, run_time=0.8):
        """Animate the bar to the new rating. direction controls color."""
        color = WIN_COLOR if direction > 0 else LOSS_COLOR
        new_fill = Rectangle(
            width=max(0.01, self.BAR_W * min(1.0, new_rating / self.max_rating)),
            height=self.BAR_H, stroke_width=0,
            fill_color=color, fill_opacity=1,
        )
        new_fill.align_to(self.bar_track, LEFT)
        new_fill.move_to(
            self.bar_track.get_left()
            + RIGHT * new_fill.width / 2
        )

        new_text = Text(f"{new_rating:.0f}", font="Menlo",
                        color=color).scale(0.4)
        new_text.move_to(self.elo_text)

        scene.play(
            Transform(self.bar_fill, new_fill),
            Transform(self.elo_text, new_text),
            run_time=run_time,
        )
        self._rating = new_rating


class InformationWaste(Scene):
    def construct(self):
        self.camera.background_color = BG

        self.beat_setup()
        self.beat_fight_1()
        self.beat_fight_2_and_freeze()
        self.beat_insight()
        self.beat_contradiction()
        self.beat_generalize()
        self.beat_handoff()

    # ----------------------------------------------------------------- beat 1
    def beat_setup(self):
        title = Text("What about this: A beats B, then B beats C.",
                     font="Helvetica", color=FG).scale(0.6)
        title.to_edge(UP, buff=0.6)
        sub = Text("What does Elo actually do with that?",
                   font="Helvetica", color=MUTED).scale(0.5)
        sub.next_to(title, DOWN, buff=0.25)

        self.play(Write(title), run_time=0.9)
        self.play(FadeIn(sub, shift=UP * 0.15), run_time=0.5)
        self.wait(0.8)

        # Build three fighter cards. C starts higher so the later contradiction
        # (C > A in rating, even though A beat B and B beat C) is visible.
        self.card_a = FighterCard("A", A_COLOR, rating=1000)
        self.card_b = FighterCard("B", B_COLOR, rating=1000)
        self.card_c = FighterCard("C", C_COLOR, rating=1100)
        cards = VGroup(self.card_a, self.card_b, self.card_c)
        cards.arrange(RIGHT, buff=1.0)
        cards.move_to(UP * 0.1)

        self.play(
            LaggedStart(
                FadeIn(self.card_a, shift=UP * 0.2),
                FadeIn(self.card_b, shift=UP * 0.2),
                FadeIn(self.card_c, shift=UP * 0.2),
                lag_ratio=0.2,
            ),
            run_time=1.2,
        )

        # Timeline at the bottom
        self.timeline = Line(LEFT * 5, RIGHT * 5, color=MUTED, stroke_width=2)
        self.timeline.to_edge(DOWN, buff=1.0)
        tl_label = Text("time", font="Helvetica",
                        color=MUTED).scale(0.4)
        tl_label.next_to(self.timeline.get_right(), RIGHT, buff=0.2)
        self.play(Create(self.timeline), FadeIn(tl_label), run_time=0.6)

        self._tl_label = tl_label
        self._title_group = VGroup(title, sub)

    # ----------------------------------------------------------------- beat 2
    def beat_fight_1(self):
        # New title for this beat
        new_title = Text("Fight 1:  A beats B.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        new_title.to_edge(UP, buff=0.6)
        self.play(Transform(self._title_group, VGroup(new_title)), run_time=0.5)

        # Arc between A and B showing the fight
        arc = CurvedArrow(
            self.card_a.get_bottom() + UP * 0.1,
            self.card_b.get_bottom() + UP * 0.1,
            angle=-PI / 3, color=ACCENT, stroke_width=3,
        )
        vs_label = Text("vs", font="Helvetica", weight=BOLD,
                        color=ACCENT).scale(0.5)
        vs_label.move_to(
            (self.card_a.get_bottom() + self.card_b.get_bottom()) / 2
            + DOWN * 0.15
        )
        self.play(Create(arc), FadeIn(vs_label), run_time=0.6)

        # Elo update: K=40, both 1000, A wins → ±20
        self.card_a.update_rating(self, 1020, direction=+1)
        self.card_b.update_rating(self, 980, direction=-1)

        # Pin event on timeline
        pin = self._make_pin("F1", self.timeline.get_center() + LEFT * 2,
                             color=A_COLOR)
        self.play(FadeIn(pin, shift=UP * 0.1), run_time=0.4)
        self.wait(0.4)

        self.play(FadeOut(arc), FadeOut(vs_label), run_time=0.3)
        self._f1_pin = pin

    # ----------------------------------------------------------------- beat 3
    def beat_fight_2_and_freeze(self):
        new_title = Text("Fight 2:  B beats C.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        new_title.to_edge(UP, buff=0.6)
        self.play(Transform(self._title_group, VGroup(new_title)), run_time=0.5)

        arc = CurvedArrow(
            self.card_b.get_bottom() + UP * 0.1,
            self.card_c.get_bottom() + UP * 0.1,
            angle=-PI / 3, color=ACCENT, stroke_width=3,
        )
        vs_label = Text("vs", font="Helvetica", weight=BOLD,
                        color=ACCENT).scale(0.5)
        vs_label.move_to(
            (self.card_b.get_bottom() + self.card_c.get_bottom()) / 2
            + DOWN * 0.15
        )
        self.play(Create(arc), FadeIn(vs_label), run_time=0.6)

        # B was at 980, C at 1100. Expected B wins = 1/(1+10^((1100-980)/400))
        # ≈ 0.334 → B is the underdog, and wins → big swing of ≈ 26.6
        # New ratings: B = 1007, C = 1073
        self.card_b.update_rating(self, 1007, direction=+1)
        self.card_c.update_rating(self, 1073, direction=-1)

        pin = self._make_pin("F2", self.timeline.get_center() + RIGHT * 0.5,
                             color=B_COLOR)
        self.play(FadeIn(pin, shift=UP * 0.1), run_time=0.4)

        self.play(FadeOut(arc), FadeOut(vs_label), run_time=0.3)
        self.wait(0.3)

        # ---- THE MONEY SHOT ----
        # Dim A's card except its bar, which we freeze and draw an outline around
        freeze_box = SurroundingRectangle(
            self.card_a.bar, color=LOSS_COLOR, buff=0.08,
            stroke_width=3,
        )
        # Position label to the LEFT of the bar to avoid overlapping the avatar above
        freeze_label = Text("still 1020",
                            font="Menlo", color=LOSS_COLOR).scale(0.4)
        freeze_label.next_to(self.card_a, LEFT, buff=0.3)

        # Also show a "?" beside A's avatar
        qmark = Text("?", font="Helvetica", weight=BOLD,
                     color=LOSS_COLOR).scale(1.2)
        qmark.next_to(self.card_a, UP, buff=0.15)

        self.play(
            Create(freeze_box),
            FadeIn(freeze_label, shift=UP * 0.15),
            FadeIn(qmark, scale=0.7),
            run_time=0.9,
        )
        self.wait(1.4)

        self._freeze_group = VGroup(freeze_box, freeze_label, qmark)

    # ----------------------------------------------------------------- beat 4
    def beat_insight(self):
        # Replace top title
        new_title = Text("But we just learned something about A.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.58)
        new_title.to_edge(UP, buff=0.6)
        self.play(Transform(self._title_group, VGroup(new_title)), run_time=0.5)

        # Dashed arrow from C (the fighter that just lost) back to A,
        # representing "this information should flow backward"
        # Route it below the cards so it doesn't collide
        start = self.card_c.get_bottom() + DOWN * 0.1
        mid   = (self.card_c.get_center() + self.card_a.get_center()) / 2 + DOWN * 1.6
        end   = self.card_a.get_bottom() + DOWN * 0.1

        path = VMobject(color=LOSS_COLOR, stroke_width=3).set_points_smoothly(
            [start, mid, end]
        )
        arrow_head = Arrow(mid, end, buff=0, color=LOSS_COLOR,
                           max_tip_length_to_length_ratio=0.08,
                           stroke_width=3)
        # Use a dashed version of the curve
        dashed_path = DashedVMobject(path, num_dashes=26, equal_lengths=False)

        caption = Text(
            "A already beat B. B just beat C. So A should look stronger "
            "against C too — but Elo never propagates it.",
            font="Helvetica", color=MUTED,
        ).scale(0.45)
        # Sit just below the timeline so it doesn't cross the dashed arrow
        caption.next_to(self.timeline, DOWN, buff=0.3)

        self.play(Create(dashed_path), run_time=0.9)
        self.play(GrowArrow(arrow_head), run_time=0.3)
        self.play(FadeIn(caption), run_time=0.6)
        self.wait(2.0)

        self._flow_group = VGroup(dashed_path, arrow_head, caption)

    # ----------------------------------------------------------------- beat 4.5
    def beat_contradiction(self):
        """The money quote: Elo's final ordering contradicts the fight results."""
        # Clear the dashed-flow illustration and freeze markers so the cards
        # stand on their own again.
        self.play(
            FadeOut(self._flow_group),
            FadeOut(self._freeze_group),
            run_time=0.5,
        )

        new_title = Text("Look at Elo's verdict.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.6)
        new_title.to_edge(UP, buff=0.6)
        self.play(Transform(self._title_group, VGroup(new_title)), run_time=0.5)

        # Three rating read-outs stacked (descending), below the cards
        line_c = MathTex(r"C = 1073", color=C_COLOR).scale(0.75)
        line_a = MathTex(r"A = 1020", color=A_COLOR).scale(0.75)
        line_b = MathTex(r"B = 1007", color=B_COLOR).scale(0.75)
        ranking = VGroup(line_c, line_a, line_b).arrange(DOWN, buff=0.25,
                                                         aligned_edge=LEFT)
        ranking.next_to(self.timeline, UP, buff=0.4).shift(LEFT * 2.3)

        # A written-out version of the fights on the right
        fights_text = VGroup(
            MathTex(r"A \;\longrightarrow\; B", color=FG).scale(0.6),
            MathTex(r"B \;\longrightarrow\; C", color=FG).scale(0.6),
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        fights_text.next_to(ranking, RIGHT, buff=1.8)

        fights_label = Text("fights:", font="Helvetica",
                            color=MUTED).scale(0.42)
        fights_label.next_to(fights_text, UP, buff=0.15, aligned_edge=LEFT)

        rank_label = Text("Elo ordering:", font="Helvetica",
                          color=MUTED).scale(0.42)
        rank_label.next_to(ranking, UP, buff=0.15, aligned_edge=LEFT)

        self.play(FadeIn(rank_label), FadeIn(fights_label), run_time=0.5)
        self.play(
            LaggedStart(
                FadeIn(line_c, shift=UP * 0.15),
                FadeIn(line_a, shift=UP * 0.15),
                FadeIn(line_b, shift=UP * 0.15),
                lag_ratio=0.3,
            ),
            LaggedStart(*[FadeIn(t, shift=UP * 0.15) for t in fights_text],
                        lag_ratio=0.3),
            run_time=1.2,
        )
        self.wait(1.0)

        # Punch line
        punch = Text(
            "A beat B. B beat C. And Elo ranks C above A.",
            font="Helvetica", weight=BOLD, color=LOSS_COLOR,
        ).scale(0.52)
        punch.to_edge(DOWN, buff=0.5)
        self.play(Write(punch), run_time=1.2)
        self.wait(2.0)

        self._contradiction_group = VGroup(
            ranking, fights_text, rank_label, fights_label, punch,
        )

    # ----------------------------------------------------------------- beat 5
    def beat_generalize(self):
        # Clear everything on stage so the bullets stand alone
        self.play(
            FadeOut(self._contradiction_group),
            FadeOut(self.card_a), FadeOut(self.card_b), FadeOut(self.card_c),
            FadeOut(self.timeline), FadeOut(self._tl_label),
            FadeOut(self._f1_pin),
            run_time=0.6,
        )

        new_title = Text("Elo is a single forward pass.",
                         font="Helvetica", weight=BOLD, color=FG).scale(0.7)
        new_title.to_edge(UP, buff=0.8)
        self.play(Transform(self._title_group, VGroup(new_title)), run_time=0.5)

        bullet_1 = Text("Each fight updates only the two participants.",
                        font="Helvetica", color=FG).scale(0.55)
        bullet_2 = Text("Later evidence never flows back.",
                        font="Helvetica", color=FG).scale(0.55)
        bullet_3 = Text("We leave almost all pairwise information on the table.",
                        font="Helvetica", color=MUTED).scale(0.5)
        bullets = VGroup(bullet_1, bullet_2, bullet_3).arrange(
            DOWN, buff=0.55, aligned_edge=LEFT,
        )
        bullets.move_to(ORIGIN).shift(DOWN * 0.2)

        self.play(FadeIn(bullet_1, shift=UP * 0.15), run_time=0.6)
        self.play(FadeIn(bullet_2, shift=UP * 0.15), run_time=0.6)
        self.play(FadeIn(bullet_3, shift=UP * 0.15), run_time=0.6)
        self.wait(1.8)

        self._bullets = bullets

    # ----------------------------------------------------------------- beat 6
    def beat_handoff(self):
        self.play(
            FadeOut(self._bullets),
            FadeOut(self._title_group),
            run_time=0.6,
        )

        line_1 = Text("We can't look at one fight at a time.",
                      font="Helvetica", color=MUTED).scale(0.6)
        line_2 = Text("We have to look at all of them at once.",
                      font="Helvetica", weight=BOLD, color=FG).scale(0.75)
        block = VGroup(line_1, line_2).arrange(DOWN, buff=0.5)

        self.play(Write(line_1), run_time=0.9)
        self.wait(0.3)
        self.play(Write(line_2), run_time=1.0)
        self.wait(1.8)
        self.play(FadeOut(block), run_time=0.6)

    # --------------------------------------------------------- helpers
    def _make_pin(self, label, position, color=ACCENT):
        """A small tick + label above the timeline."""
        tick = Line(position + DOWN * 0.1, position + UP * 0.1,
                    color=color, stroke_width=3)
        lbl  = Text(label, font="Menlo", color=color).scale(0.35)
        lbl.next_to(tick, UP, buff=0.12)
        return VGroup(tick, lbl)
