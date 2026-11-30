"""Minimal pygame top-down renderer (human window or rgb_array frames)."""
from __future__ import annotations

import os

import numpy as np

from .sim import B_X, B_Y, R_ID, R_TH, R_X, R_Y


class FieldRenderer:
    def __init__(self, field: dict, human: bool = False, fps: int = 50, px_per_m: float = 90.0):
        if not human:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        self.pg = pygame
        self.f = field
        self.human, self.fps = human, fps
        self.s = px_per_m
        self.margin = field["boundary_width"] + 0.1
        self.W = int((field["length"] + 2 * self.margin) * px_per_m)
        self.H = int((field["width"] + 2 * self.margin) * px_per_m)
        pygame.init()
        if human:
            self.screen = pygame.display.set_mode((self.W, self.H))
            pygame.display.set_caption("SSL MARL - ER-Force simulator")
            self.clock = pygame.time.Clock()
        else:
            self.screen = pygame.Surface((self.W, self.H))
        self.font = pygame.font.SysFont("monospace", 16)

    def px(self, x, y):
        return (int(self.W / 2 + x * self.s), int(self.H / 2 - y * self.s))

    def draw(self, blue, yellow, ball, overlay=None):
        pg, f, s = self.pg, self.f, self.s
        if self.human:
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    self.close()
                    return None
        scr = self.screen
        scr.fill((20, 110, 40))
        hl, hw = f["length"] / 2, f["width"] / 2
        white = (235, 235, 235)
        lw = 2
        pg.draw.rect(scr, white, (*self.px(-hl, hw), int(2 * hl * s), int(2 * hw * s)), lw)
        pg.draw.line(scr, white, self.px(0, hw), self.px(0, -hw), lw)
        pg.draw.circle(scr, white, self.px(0, 0), int(f["center_circle_radius"] * s), lw)
        dw, dd = f["defense_width"] / 2, f["defense_depth"]
        for side in (-1, 1):
            x0 = side * hl
            x1 = side * (hl - dd)
            pg.draw.lines(scr, white, False, [self.px(x0, dw), self.px(x1, dw), self.px(x1, -dw), self.px(x0, -dw)], lw)
            gx = side * (hl + f["goal_depth"])
            gw = f["goal_width"] / 2
            pg.draw.lines(scr, (30, 30, 30), False, [self.px(x0, gw), self.px(gx, gw), self.px(gx, -gw), self.px(x0, -gw)], 4)
        rr = f["robot_radius"]
        for arr, color in ((blue, (40, 90, 230)), (yellow, (230, 210, 40))):
            for r in arr:
                c = self.px(r[R_X], r[R_Y])
                pg.draw.circle(scr, color, c, int(rr * s))
                tip = self.px(r[R_X] + rr * np.cos(r[R_TH]), r[R_Y] + rr * np.sin(r[R_TH]))
                pg.draw.line(scr, (10, 10, 10), c, tip, 3)
                scr.blit(self.font.render(str(int(r[R_ID])), True, (0, 0, 0)), (c[0] - 4, c[1] - 8))
        pg.draw.circle(scr, (255, 120, 0), self.px(ball[B_X], ball[B_Y]), max(3, int(f["ball_radius"] * s * 1.5)))
        if overlay and overlay.get("text"):
            scr.blit(self.font.render(overlay["text"], True, white), (8, 6))
        if self.human:
            pg.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(pg.surfarray.array3d(scr), (1, 0, 2)).copy()

    def close(self):
        if self.human:
            self.pg.display.quit()
