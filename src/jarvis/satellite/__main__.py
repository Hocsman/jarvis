"""Print the address to write into a device: ``python -m jarvis.satellite``."""

from __future__ import annotations

from ..config import load_settings
from ..utils.console import force_utf8_console
from .server import config_url, key_path, local_address, read_or_create_key


def main() -> None:
    force_utf8_console()
    cfg = load_settings()
    key = read_or_create_key(key_path(cfg))
    host = local_address()
    print("📡 Address to write into the device (ota_url):")
    print(f"  {config_url(host or '<this computer>', cfg.satellite_config_port, key)}")
    if host is None:
        print("  ⚠️ No local network address found: replace <this computer> with it.")
    print("  🔒 It holds the key to talk to her: keep it to yourself.")
    if not cfg.satellite_enabled:
        print("  ⚠️ Satellites are off: set satellite_enabled to true, then restart her.")


if __name__ == "__main__":
    main()
