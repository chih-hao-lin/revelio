"""Public link for the local demo: a Cloudflare quick tunnel (``cloudflared tunnel --url``). No account is needed and
nothing is opened inbound: cloudflared connects out to Cloudflare, which serves a random https://*.trycloudflare.com
address until the process stops. The address changes on every start."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading

INSTALL = ("cloudflared not found. Install it from "
           "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/ "
           "(a single binary), put it on the PATH or set CLOUDFLARED=/path/to/cloudflared")


def find_cloudflared() -> str:
    path = os.environ.get("CLOUDFLARED") or shutil.which("cloudflared")
    if not path or not os.access(path, os.X_OK):
        raise SystemExit(INSTALL)
    return path


class Tunnel:
    def __init__(self, local_url: str):
        self.proc = subprocess.Popen([find_cloudflared(), "tunnel", "--no-autoupdate", "--url", local_url],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.url = None
        self.ready = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stderr:          # cloudflared logs the address to stderr
            m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", line)
            if m and self.url is None:
                self.url = m.group(0)
                self.ready.set()
        self.ready.set()

    def wait_url(self, timeout: float = 60.0) -> str:
        self.ready.wait(timeout)
        return self.url or "(no address from cloudflared; is the network reachable?)"

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
