import os
import signal
import sys
import termios

# This fixture is selected only by the FreeBSD PTY harness.
if not sys.platform.startswith("freebsd"):
    raise SystemExit("FreeBSD PTY fixture only")

pid = os.fork()
if pid == 0:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.execvp(sys.argv[1], sys.argv[1:])
for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, signal.SIG_IGN)
_, status = os.waitpid(pid, 0)
termios.tcdrain(1)
os._exit(os.waitstatus_to_exitcode(status))
