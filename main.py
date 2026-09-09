"""
Entry point: wires webcam capture + MediaPipe hand tracking + the trained
gesture classifier into the Pygame game loop.

Responsibilities kept here (not in game.py):
  - Reading camera frames and running MediaPipe Hands
  - Turning landmark 8 (index fingertip) into a cursor position
  - Turning the gesture classifier's output into a debounced "click" event
    (thumb_down fires a click only on the transition into that pose, so
    holding the pose doesn't fire dozens of clicks per second)
  - The ESC / window-close fallback, checked every single frame regardless
    of game state, independent of whether gesture detection is working
"""

import sys
import warnings

import cv2
import mediapipe as mp
import pygame

from game import Game, GameState, WINDOW_WIDTH, WINDOW_HEIGHT
from gesture_classifier import predict_gesture

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

INDEX_FINGERTIP = 8
TARGET_FPS = 30


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Check camera connection/permissions.")

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Duck Shooting Game")
    clock = pygame.time.Clock()

    game = Game()

    # Tracks the last non-ambiguous gesture label seen, so a click event
    # fires only on the rising edge into "thumb_down".
    previous_gesture_label = None

    mp_hands = mp.solutions.hands
    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:
        running = True
        while running:
            # ESC / window close: checked first, every frame, regardless of
            # game state or whether the camera/gesture pipeline is working.
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE and game.state == GameState.CALIBRATING:
                        game.confirm_calibration_point()
            if not running:
                break

            success, frame = cap.read()
            if not success:
                # Camera hiccup: skip this frame's gesture/cursor update
                # rather than crashing; ESC above still works regardless.
                clock.tick(TARGET_FPS)
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            click_event = False
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                tip = hand_landmarks.landmark[INDEX_FINGERTIP]
                game.update_raw_cursor(tip.x, tip.y)

                label, _confidence = predict_gesture(hand_landmarks)
                if label == "thumb_down" and previous_gesture_label != "thumb_down":
                    click_event = True
                if label is not None:
                    previous_gesture_label = label
                # else: low-confidence/ambiguous reading -- keep the last
                # known label so a brief flicker doesn't create a spurious
                # extra click edge.
            else:
                # No hand detected: hide the crosshair and reset the click
                # edge tracker so a thumb_down right after the hand
                # reappears is treated as a fresh, deliberate click.
                game.clear_cursor()
                previous_gesture_label = None

            dt = clock.tick(TARGET_FPS) / 1000.0
            game.update(dt)
            if click_event:
                game.handle_click()
            if game.quit_requested:
                running = False

            game.draw(screen)
            pygame.display.flip()

    cap.release()
    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
