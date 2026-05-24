#!/usr/bin/env python3
"""
straight_line_test.py — Drive in a straight line at fixed throttle.
Press Ctrl+C to stop (releases gamepad).

Usage:
    python control/straight_line_test.py
    python control/straight_line_test.py --throttle 0.6
"""

import argparse
import time
import vgamepad as vg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--throttle", type=float, default=0.5)
    args = parser.parse_args()

    gamepad = vg.VX360Gamepad()
    gamepad.reset()
    gamepad.update()
    print(f"Gamepad connected. Applying throttle={args.throttle:.2f}, steer=0. Ctrl+C to stop.")

    try:
        while True:
            gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
            gamepad.right_trigger_float(value_float=args.throttle)
            gamepad.left_trigger_float(value_float=0.0)
            gamepad.update()
            time.sleep(0.05)  # 20 Hz
    except KeyboardInterrupt:
        pass
    finally:
        gamepad.reset()
        gamepad.update()
        print("Gamepad released.")

if __name__ == "__main__":
    main()
