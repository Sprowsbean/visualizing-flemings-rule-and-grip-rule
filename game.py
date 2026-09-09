"""
Step 5 & 6: Core Pygame game loop + state machine.

This module contains ONLY Pygame logic (ducks, buttons, scoring, state
transitions, rendering). It knows nothing about webcams or MediaPipe --
main.py is responsible for turning camera frames into a cursor position
and click events, then feeding them into this module through its public
API (update_raw_cursor, confirm_calibration_point, handle_click, update,
draw). This separation means the game can be reasoned about and tested
independently of hand tracking.

State machine: MENU -> CALIBRATING -> PLAYING <-> PAUSED -> GAME_OVER -> MENU
"""

import random
from enum import Enum, auto

import pygame

WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720
ROUND_SECONDS = 60
DUCK_RADIUS = 35
DUCK_SPAWN_INTERVAL = 1.2

BACKGROUND_COLOR = (135, 206, 235)  # sky blue
DUCK_BODY_COLOR = (255, 200, 40)
DUCK_BEAK_COLOR = (255, 120, 0)
BUTTON_COLOR = (60, 60, 60)
BUTTON_HOVER_COLOR = (90, 90, 90)
TEXT_COLOR = (255, 255, 255)
CROSSHAIR_COLOR = (255, 0, 0)

CALIBRATION_CORNERS = ["top-left", "top-right", "bottom-left", "bottom-right"]


class GameState(Enum):
    MENU = auto()
    CALIBRATING = auto()
    PLAYING = auto()
    PAUSED = auto()
    GAME_OVER = auto()


class Duck:
    """A single duck: spawns at one screen edge and flies to the other."""

    def __init__(self, screen_width, screen_height):
        self.radius = DUCK_RADIUS
        from_left = random.choice([True, False])
        self.direction = 1 if from_left else -1
        self.x = -self.radius if from_left else screen_width + self.radius
        self.y = random.randint(self.radius + 40, screen_height - self.radius - 40)
        self.speed = random.uniform(120, 220)  # pixels/sec

    def update(self, dt):
        self.x += self.speed * self.direction * dt

    def is_offscreen(self, screen_width):
        return self.x < -self.radius * 2 or self.x > screen_width + self.radius * 2

    def contains_point(self, x, y):
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= self.radius ** 2

    def draw(self, surface):
        cx, cy = int(self.x), int(self.y)
        pygame.draw.ellipse(
            surface, DUCK_BODY_COLOR,
            (cx - self.radius, cy - self.radius * 0.7, self.radius * 2, self.radius * 1.4),
        )
        beak_x = cx + (self.radius if self.direction > 0 else -self.radius)
        pygame.draw.polygon(
            surface, DUCK_BEAK_COLOR,
            [(cx + self.direction * self.radius * 0.6, cy),
             (beak_x + self.direction * 12, cy - 6),
             (beak_x + self.direction * 12, cy + 6)],
        )
        pygame.draw.circle(surface, (0, 0, 0), (cx + self.direction * 8, cy - 12), 3)


class Button:
    """A clickable rectangle with a text label."""

    def __init__(self, rect, label, font):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.font = font

    def contains_point(self, x, y):
        return self.rect.collidepoint(x, y)

    def draw(self, surface, highlighted=False):
        color = BUTTON_HOVER_COLOR if highlighted else BUTTON_COLOR
        pygame.draw.rect(surface, color, self.rect, border_radius=8)
        text_surf = self.font.render(self.label, True, TEXT_COLOR)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)


class Game:
    def __init__(self):
        pygame.font.init()
        self.font = pygame.font.SysFont(None, 32)
        self.big_font = pygame.font.SysFont(None, 64)

        self.state = GameState.MENU
        self.score = 0
        self.time_remaining = ROUND_SECONDS
        self.ducks = []
        self._spawn_timer = 0.0
        self.quit_requested = False

        # Cursor: raw normalized (0-1) fingertip position, and the pixel
        # position it maps to on screen. cursor_visible is False whenever
        # no hand is currently detected (main.py tells us via clear_cursor).
        self.raw_cursor = (0.5, 0.5)
        self.cursor_pixel = (WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
        self.cursor_visible = False

        # Calibration state. Until calibrated, raw normalized coords map
        # directly to the screen so the Start button is clickable before
        # any calibration has happened.
        self.calibrated = False
        self._calibration_points = []
        self._calib_bounds = None  # (min_x, max_x, min_y, max_y) in normalized coords

        self.hamburger_rect = pygame.Rect(WINDOW_WIDTH - 55, 15, 40, 40)

        self._build_buttons()

    def _build_buttons(self):
        cx = WINDOW_WIDTH // 2
        self.start_button = Button((cx - 100, 300, 200, 60), "Start", self.font)
        self.resume_button = Button((cx - 100, 260, 200, 50), "Resume", self.font)
        self.restart_button = Button((cx - 100, 330, 200, 50), "Restart", self.font)
        self.pause_quit_button = Button((cx - 100, 400, 200, 50), "Quit", self.font)
        self.play_again_button = Button((cx - 100, 330, 200, 50), "Play Again", self.font)
        self.game_over_quit_button = Button((cx - 100, 400, 200, 50), "Quit", self.font)

    # ---- Input from main.py -------------------------------------------------

    def update_raw_cursor(self, nx, ny):
        """Called every frame a hand is detected, with landmark 8's
        normalized (0-1) position. Independent of gesture classification --
        the crosshair should track the fingertip regardless of which
        gesture is currently recognized."""
        self.raw_cursor = (nx, ny)
        self.cursor_visible = True
        self.cursor_pixel = self._map_to_screen(nx, ny)

    def clear_cursor(self):
        """Called when no hand is detected this frame; hide the crosshair
        rather than leaving it stuck at a stale position."""
        self.cursor_visible = False

    def _map_to_screen(self, nx, ny):
        if self.calibrated:
            min_x, max_x, min_y, max_y = self._calib_bounds
            span_x = max(max_x - min_x, 1e-6)
            span_y = max(max_y - min_y, 1e-6)
            sx = (nx - min_x) / span_x
            sy = (ny - min_y) / span_y
        else:
            sx, sy = nx, ny
        sx = min(max(sx, 0.0), 1.0)
        sy = min(max(sy, 0.0), 1.0)
        return sx * WINDOW_WIDTH, sy * WINDOW_HEIGHT

    def confirm_calibration_point(self):
        """Called when the user presses SPACE during CALIBRATING to lock
        in the current raw fingertip position as one of the 4 corners."""
        if self.state != GameState.CALIBRATING:
            return
        self._calibration_points.append(self.raw_cursor)
        if len(self._calibration_points) >= len(CALIBRATION_CORNERS):
            xs = [p[0] for p in self._calibration_points]
            ys = [p[1] for p in self._calibration_points]
            self._calib_bounds = (min(xs), max(xs), min(ys), max(ys))
            self.calibrated = True
            self._start_round()

    def handle_click(self):
        """Called once per debounced thumb_down edge (or a mouse click, if
        ever wired up that way). Dispatches based on current state."""
        x, y = self.cursor_pixel
        if self.state == GameState.MENU:
            if self.start_button.contains_point(x, y):
                self.state = GameState.CALIBRATING
                self._calibration_points = []
        elif self.state == GameState.PLAYING:
            if self.hamburger_rect.collidepoint(x, y):
                self.state = GameState.PAUSED
                return
            for duck in self.ducks:
                if duck.contains_point(x, y):
                    self.ducks.remove(duck)
                    self.score += 1
                    break
        elif self.state == GameState.PAUSED:
            if self.resume_button.contains_point(x, y):
                self.state = GameState.PLAYING
            elif self.restart_button.contains_point(x, y):
                self._start_round()
            elif self.pause_quit_button.contains_point(x, y):
                self.quit_requested = True
        elif self.state == GameState.GAME_OVER:
            if self.play_again_button.contains_point(x, y):
                self._start_round()
            elif self.game_over_quit_button.contains_point(x, y):
                self.quit_requested = True

    def _start_round(self):
        self.score = 0
        self.time_remaining = ROUND_SECONDS
        self.ducks = []
        self._spawn_timer = 0.0
        self.state = GameState.PLAYING

    # ---- Per-frame update/draw ----------------------------------------------

    def update(self, dt):
        if self.state != GameState.PLAYING:
            return

        self.time_remaining -= dt
        if self.time_remaining <= 0:
            self.state = GameState.GAME_OVER
            return

        self._spawn_timer += dt
        if self._spawn_timer >= DUCK_SPAWN_INTERVAL:
            self._spawn_timer = 0.0
            self.ducks.append(Duck(WINDOW_WIDTH, WINDOW_HEIGHT))

        for duck in self.ducks:
            duck.update(dt)
        self.ducks = [d for d in self.ducks if not d.is_offscreen(WINDOW_WIDTH)]

    def draw(self, surface):
        surface.fill(BACKGROUND_COLOR)

        if self.state == GameState.MENU:
            self._draw_title(surface, "Duck Shooting Game")
            self.start_button.draw(surface)
        elif self.state == GameState.CALIBRATING:
            self._draw_calibration(surface)
        elif self.state == GameState.PLAYING:
            for duck in self.ducks:
                duck.draw(surface)
            self._draw_hud(surface)
            self._draw_hamburger(surface)
        elif self.state == GameState.PAUSED:
            for duck in self.ducks:
                duck.draw(surface)
            self._draw_hud(surface)
            overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 150))
            surface.blit(overlay, (0, 0))
            self._draw_title(surface, "Paused")
            self.resume_button.draw(surface)
            self.restart_button.draw(surface)
            self.pause_quit_button.draw(surface)
        elif self.state == GameState.GAME_OVER:
            self._draw_title(surface, f"Game Over - Score: {self.score}")
            self.play_again_button.draw(surface)
            self.game_over_quit_button.draw(surface)

        if self.cursor_visible and self.state != GameState.CALIBRATING:
            x, y = self.cursor_pixel
            pygame.draw.circle(surface, CROSSHAIR_COLOR, (int(x), int(y)), 12, 2)
            pygame.draw.line(surface, CROSSHAIR_COLOR, (x - 16, y), (x + 16, y), 2)
            pygame.draw.line(surface, CROSSHAIR_COLOR, (x, y - 16), (x, y + 16), 2)

    def _draw_title(self, surface, text):
        text_surf = self.big_font.render(text, True, (20, 20, 20))
        rect = text_surf.get_rect(center=(WINDOW_WIDTH // 2, 180))
        surface.blit(text_surf, rect)

    def _draw_hud(self, surface):
        score_surf = self.font.render(f"Score: {self.score}", True, (20, 20, 20))
        surface.blit(score_surf, (15, 15))
        time_surf = self.font.render(f"Time: {int(self.time_remaining)}", True, (20, 20, 20))
        surface.blit(time_surf, (15, 45))

    def _draw_hamburger(self, surface):
        pygame.draw.rect(surface, BUTTON_COLOR, self.hamburger_rect, border_radius=6)
        x, y, w, h = self.hamburger_rect
        for i in range(3):
            line_y = y + 8 + i * 12
            pygame.draw.line(surface, TEXT_COLOR, (x + 6, line_y), (x + w - 6, line_y), 3)

    def _draw_calibration(self, surface):
        step = len(self._calibration_points)
        if step < len(CALIBRATION_CORNERS):
            corner_name = CALIBRATION_CORNERS[step]
            instruction = f"Point at the {corner_name.upper()} of your comfortable reach, then press SPACE"
        else:
            instruction = "Calibration complete"
        text_surf = self.font.render(instruction, True, (20, 20, 20))
        rect = text_surf.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 - 40))
        surface.blit(text_surf, rect)

        progress_surf = self.font.render(f"{step}/{len(CALIBRATION_CORNERS)} points", True, (20, 20, 20))
        progress_rect = progress_surf.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2))
        surface.blit(progress_surf, progress_rect)

        # Show the raw (uncalibrated) fingertip position directly mapped to
        # the full window, so the user can see where their hand currently is.
        if self.cursor_visible:
            nx, ny = self.raw_cursor
            x, y = nx * WINDOW_WIDTH, ny * WINDOW_HEIGHT
            pygame.draw.circle(surface, CROSSHAIR_COLOR, (int(x), int(y)), 12, 2)
