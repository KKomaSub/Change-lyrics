"""Persistent local inference worker. JSON lines on a dedicated stdout FD."""
import json
import os
import sys
import time
import traceback

def serve():
    # Keep native library/progress stdout out of the protocol as well.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from experimental_bridge import main
    for line in sys.stdin:
        started = time.monotonic()
        try:
            request = json.loads(line)
            main(request["argv"])
            reply = {"ok": True}
        except Exception:
            reply = {"ok": False, "error": traceback.format_exc()}
        reply["seconds"] = time.monotonic() - started
        protocol.write(json.dumps(reply) + "\n")
        protocol.flush()

if __name__ == "__main__":
    serve()
