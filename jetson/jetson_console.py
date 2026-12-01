"""Log a Jetson's serial debug console from another computer,
    for boot and flash problems that leave screen blank

Connect Jetson's debug micro-USB port to this computer.
Its NVIDIA USB device (vendor 0955) exposes several serial ports, interface 01 is console on the AGX Orin dev kit.
The logger waits for the port to appear, survives the Jetson rebooting, and only reads (passive).
Needs pyserial and udevadm.

    python3 jetson_console.py                    # console only, 30 min -> jetson_console.log
    python3 jetson_console.py --all --minutes 3  # every Jetson port at once -> jetson_port<iface>.log
"""

import argparse
import glob
import subprocess
import threading
import time

import serial

NVIDIA_VENDOR = "0955"
BAUD = 115200


def jetson_ports() -> dict[str, str]:
    """{USB interface number: /dev/ttyACM*} for Jetson's serial ports"""
    ports = {}
    for device in sorted(glob.glob("/dev/ttyACM*")):
        properties = subprocess.run(
            ["udevadm", "info", "--query=property", "--name", device], capture_output=True, text=True
        ).stdout.splitlines()
        values = dict(line.split("=", 1) for line in properties if "=" in line)
        if values.get("ID_VENDOR_ID") == NVIDIA_VENDOR:
            ports[values.get("ID_USB_INTERFACE_NUM", "?")] = device
    return ports


def log_port(interface: str, path: str, end: float):
    """Append everything from one interface's port to `path` until `end`, reconnecting whenever port drops"""
    with open(path, "ab", buffering=0) as log:
        while time.time() < end:
            device = jetson_ports().get(interface)
            if device is None:
                time.sleep(0.5)
                continue
            log.write(f"\n[logger: reading {device} at {time.strftime('%H:%M:%S')}]\n".encode())
            try:
                with serial.Serial(device, BAUD, timeout=1) as port:
                    while time.time() < end:
                        data = port.read(4096)
                        if data:
                            log.write(data)
            except Exception as e:
                log.write(f"\n[logger: {e}; retrying]\n".encode())
                time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="log every Jetson serial port, not only console")
    parser.add_argument("--interface", default="01", help="console USB interface number (default 01)")
    parser.add_argument("--minutes", type=float, default=30.0)
    args = parser.parse_args()
    end = time.time() + args.minutes * 60

    if not args.all:
        print(f"logging interface {args.interface} to jetson_console.log for {args.minutes:.0f} min", flush=True)
        log_port(args.interface, "jetson_console.log", end)
        return
    ports = jetson_ports()
    if not ports:
        raise SystemExit("no Jetson serial ports found (is debug USB cable connected?)")
    print("logging", ports, flush=True)
    threads = [threading.Thread(target=log_port, args=(i, f"jetson_port{i}.log", end)) for i in ports]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("done", flush=True)


if __name__ == "__main__":
    main()
