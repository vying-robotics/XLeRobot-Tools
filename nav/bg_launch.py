"""Run a command with Ctrl+C (SIGINT) working again

Shells start background jobs with SIGINT ignored, and ros2 launch inherits that:
    a launch started in background (e.g. over ssh with `&` or nohup)
    then ignores `kill -INT` and can only be stopped harder.

This restores the default handler and replaces itself with the command,
    so `kill -INT <pid>` shuts the launch down cleanly.

    nohup python3 bg_launch.py ros2 launch my_pkg robot.launch.py > robot.log 2>&1 &
"""

import os
import signal
import sys

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])
