from __future__ import annotations

import os

# Unit tests drive SimEngine explicitly; keep the realtime background tick loop
# (which uses live LLM providers and wall-clock time) out of deterministic tests.
os.environ.setdefault("MOHALLA_SIM_LOOP", "0")
