"""List servo IDs that answer on each bus (followers and leaders). Read-only.

python3 scan_ids.py                  # follower buses (IDs 1-10) and leader buses (IDs 1-6)
python3 scan_ids.py /dev/ttyACM0     # one port, IDs 1-10
"""

import argparse

from _ports import FOLLOWER_PORTS, LEADER_PORTS
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


def scan(port: str, max_id: int) -> dict[int, int]:
    """Ping IDs 1..max_id on one port; return {id: model number} for those that answer."""
    motors = {f"m{i}": Motor(i, "sts3215", MotorNormMode.DEGREES) for i in range(1, max_id + 1)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    bus.connect(handshake=False)
    found = {}
    for i in range(1, max_id + 1):
        try:
            model = bus.ping(f"m{i}", num_retry=2)
        except Exception:
            continue
        if model:
            found[i] = model
    bus.disconnect(disable_torque=False)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ports", nargs="*", help="ports to scan (default: all follower and leader ports)")
    parser.add_argument("--max-id", type=int, default=None, help="highest ID to ping (default 10 followers, 6 leaders)")
    args = parser.parse_args()

    if args.ports:
        targets = [(port, args.max_id or 10) for port in args.ports]
    else:
        targets = [(port, args.max_id or 10) for port in FOLLOWER_PORTS.values()]
        targets += [(port, args.max_id or 6) for port in LEADER_PORTS.values()]
    for port, max_id in targets:
        try:
            found = scan(port, max_id)
        except Exception as e:
            print(f"{port}: cannot open ({e})")
            continue
        print(f"{port}: IDs answering (id: model) {found or 'none'}")


if __name__ == "__main__":
    main()
