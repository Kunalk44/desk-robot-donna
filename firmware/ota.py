"""Put the built firmware on the robot over WiFi: python3 ota.py <robot's address>   (build first: pio run)

Uses OTA_PASS from include/secrets.h. The firmware already on the robot must have been built with it too.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = HERE / ".pio/build/xiao_esp32s3/firmware.bin"

if len(sys.argv) != 2:
    sys.exit(__doc__)
found = re.search(r'^\s*#define\s+OTA_PASS\s+"([^"]+)"', (HERE / "include/secrets.h").read_text(), re.M)
if not found:
    sys.exit("no OTA_PASS in include/secrets.h")
if not BIN.exists():
    sys.exit("no firmware built yet: pio run")
tools = sorted(Path.home().glob(".platformio/packages/framework-arduinoespressif32*/tools/espota.py"))
if not tools:
    sys.exit("espota.py not found: build once with PlatformIO first")
sys.path.insert(0, str(tools[-1].parent))
import espota  # noqa: E402  (run in this process, so the password never shows in the list of running programs)

sys.exit(espota.main(["-i", sys.argv[1], "-p", "3232", "-a", found.group(1), "-f", str(BIN), "-r"]))
