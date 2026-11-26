"""Download the public ARC-AGI-3 environment files once, with the API key, so that every game is
then played OFFLINE with no key in the solver process. Usage: fetch_games.py <out_dir>"""
import json
import os
import sys

import arc_agi

out = sys.argv[1]
key = os.environ.get("ARC_API_KEY")
if not key:
    sys.exit("no ARC key in environment")
arc = arc_agi.Arcade(arc_api_key=key, operation_mode=arc_agi.OperationMode.NORMAL, environments_dir=out)
envs = arc.get_environments()
print(len(envs), "environments advertised")
got = []
for e in envs:
    env = arc.make(e.game_id)
    got.append({"game_id": e.game_id, "ok": env is not None, "title": getattr(e, "title", None)})
    print(e.game_id, "ok" if env is not None else "FAILED", flush=True)
json.dump(got, open(os.path.join(out, "fetched.json"), "w"), indent=1)
