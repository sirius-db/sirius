"""Private portable group identity anchor; no adoption, guardian or lease."""

import os
import select
import signal
import struct
import subprocess
import sys


LAUNCH_FAILED = b"L"
CHILD_STATUS = struct.Struct("!Ii")


def run():
    control, status = int(sys.argv[1]), int(sys.argv[2])
    # This helper is the session/group leader. The C++ command stays in that
    # group, but cannot inherit either private channel.
    try:
        child = subprocess.Popen(sys.argv[3:], close_fds=True)
    except OSError as error:
        print(f"Cannot launch C++ test binary: {error}", file=sys.stderr, flush=True)
        outcome = LAUNCH_FAILED
    else:
        while child.poll() is None:
            if select.select([control], [], [], 0.02)[0]:
                if not os.read(control, 1):
                    return
                # Single reaper: an unreaped direct child still reserves its PID.
                child.kill()
                break
        outcome = CHILD_STATUS.pack(child.pid, child.wait())
    try:
        if os.write(status, outcome) != len(outcome):
            raise RuntimeError("Incomplete child status write")
    finally:
        os.close(status)
    # Parent must signal this group before reaping this anchor. Never translate
    # the anchor's eventual SIGKILL into a C++ result.
    while os.read(control, 1):
        pass


def main():
    # Only the private session leader can safely tear down its own group.
    if os.getsid(0) != os.getpid() or os.getpgrp() != os.getpid():
        raise RuntimeError("Expected a dedicated session")
    try:
        run()
    except BrokenPipeError:
        pass
    finally:
        # EOF, lost result pipe or a fatal helper error. The parent normally
        # kills the group itself while this anchor is still waiting.
        os.killpg(0, signal.SIGKILL)


if __name__ == "__main__":
    main()
