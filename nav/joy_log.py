"""Discover a gamepad's button and axis numbers: press each button and move each stick / trigger;
    every button press and every axis leaving its rest position is printed once.
    Use it to fill a teleop config.

    ros2 run joy game_controller_node     # in another terminal
    python3 joy_log.py                    # 120 s
"""

import argparse
import time

import rclpy
from sensor_msgs.msg import Joy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default="joy")
    parser.add_argument("--seconds", type=float, default=120.0)
    args = parser.parse_args()

    rclpy.init()
    node = rclpy.create_node("joy_log")
    start = time.time()
    state = {"rest_axes": None, "buttons": None, "moved": set()}

    def log(text: str):
        print(f"[{time.time() - start:5.1f}] {text}", flush=True)

    def on_joy(msg: Joy):
        if state["rest_axes"] is None:  # first message: the rest position
            state["rest_axes"], state["buttons"] = list(msg.axes), list(msg.buttons)
            log(f"ready: {len(msg.buttons)} buttons, {len(msg.axes)} axes, rest axes {[round(a, 2) for a in msg.axes]}")
            return

        for i, (pressed, was_pressed) in enumerate(zip(msg.buttons, state["buttons"])):
            if pressed and not was_pressed:
                log(f"button {i}")
        state["buttons"] = list(msg.buttons)

        for i, (value, rest) in enumerate(zip(msg.axes, state["rest_axes"])):
            if abs(value - rest) > 0.6 and i not in state["moved"]:
                state["moved"].add(i)
                log(f"axis {i} -> {value:+.2f} (rest {rest:+.2f})")
            elif abs(value - rest) < 0.2:
                state["moved"].discard(i)

    node.create_subscription(Joy, args.topic, on_joy, 50)
    while time.time() - start < args.seconds:
        rclpy.spin_once(node, timeout_sec=0.1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
