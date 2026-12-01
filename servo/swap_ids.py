"""Swap two servo IDs on one bus through a temporary ID
    (fixes two servos assembled in each other's places)

Bus must hold exactly the expected IDs (default 1-6) before anything is changed, each step is verified.
    python3 swap_ids.py /dev/ttyACM3 4 6              # swap IDs 4 and 6 on that port
    python3 swap_ids.py /dev/ttyACM1 4 6 --ids 1-10   # a follower bus with 10 servos
"""

import argparse

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("port")
    parser.add_argument("id_a", type=int)
    parser.add_argument("id_b", type=int)
    parser.add_argument("--ids", default="1-6", help="IDs expected on bus, as first-last (default 1-6)")
    parser.add_argument("--temp-id", type=int, default=20, help="unused ID for swap (default 20)")
    args = parser.parse_args()
    first, last = (int(x) for x in args.ids.split("-"))
    expected = set(range(first, last + 1))

    bus = FeetechMotorsBus(port=args.port, motors={"m1": Motor(first, "sts3215", MotorNormMode.DEGREES)})
    bus.connect(handshake=False)
    # LeRobot 0.7 keeps low-level scan / change_id behind private helpers
    model = bus._definition("m1")

    def ids_on_bus() -> set[int]:
        return set(bus._scan(model))

    before = ids_on_bus()
    print("before:", sorted(before))
    if before != expected:
        raise SystemExit(f"expected IDs {sorted(expected)}, found {sorted(before)}: nothing changed")
    for old, new in ((args.id_b, args.temp_id), (args.id_a, args.id_b), (args.temp_id, args.id_a)):
        bus._connected_bus.change_id(model, old, new)
        now = ids_on_bus()
        if new not in now or old in now:
            raise SystemExit(f"ID {old} -> {new} failed: bus now has {sorted(now)}")
        print(f"ID {old} -> {new}: {sorted(now)}")
    bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
