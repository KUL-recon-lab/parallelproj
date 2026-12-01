"""(Re)generate the RDP majorizer tables shipped with parallelproj.

Writes ``src/parallelproj/_rdp_tables.json`` for
``parallelproj._rdp_lut.SHIPPED_GAMMAS``.  Run it after changing the solver,
the grid or the margin rule of ``parallelproj/_rdp_lut.py`` (and bump
``_TABLE_VERSION`` there, so that outdated shipped tables are not used):

    pixi run python scripts/build_rdp_tables.py
"""

import time

from parallelproj import _rdp_lut

if __name__ == "__main__":
    t0 = time.time()
    path = _rdp_lut.write_shipped_tables()
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KiB) in {time.time() - t0:.0f} s")
