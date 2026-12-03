"""SUMO network construction and binary discovery for the visualization.

Builds (once, via netconvert) and loads the four-arm cross network described
in the package docstring.  The generated ``cross.net.xml`` is committed under
``visualization/sumo_assets/`` so downstream use only needs ``sumolib`` (pure
Python); a ``sumo`` binary is required only to *run* the TraCI replay.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

import sumolib

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sumo_assets")
NET_PATH = os.path.join(ASSETS_DIR, "cross.net.xml")

ARM_LEN = 60.0        # junction -> hub
FEEDER_LEN = 90.0     # feeder -> zone junction (the queue lives here)
ZONE_POS = {          # zone junction coordinates; agent i = index
    0: (0.0, ARM_LEN), 1: (ARM_LEN, 0.0), 2: (0.0, -ARM_LEN), 3: (-ARM_LEN, 0.0),
}
FEEDER_POS = {
    0: (0.0, ARM_LEN + FEEDER_LEN), 1: (ARM_LEN + FEEDER_LEN, 0.0),
    2: (0.0, -ARM_LEN - FEEDER_LEN), 3: (-ARM_LEN - FEEDER_LEN, 0.0),
}
STOP_POS = 80.0       # demand stop position on the feeder (queue tail start)
MARKER_POS = 38.0     # agent-marker stop position on cout_i (near the zone)


def find_sumo_binary(name: str = "sumo") -> str:
    """Locate a SUMO binary: PATH, SUMO_HOME, then the eclipse-sumo wheel."""
    exe = shutil.which(name)
    if exe:
        return exe
    home = os.environ.get("SUMO_HOME")
    if home:
        cand = os.path.join(home, "bin", name + (".exe" if os.name == "nt" else ""))
        if os.path.exists(cand):
            return cand
    try:  # eclipse-sumo pip wheel: binaries live inside the package dir
        import importlib.util
        spec = importlib.util.find_spec("sumo")
        if spec and spec.origin:
            pkg = os.path.dirname(spec.origin)
            cand = os.path.join(pkg, "bin", name + (".exe" if os.name == "nt" else ""))
            if os.path.exists(cand):
                return cand
    except (ImportError, ValueError):
        pass
    raise FileNotFoundError(
        f"SUMO binary '{name}' not found. Install SUMO (sumo.dlr.de) or run "
        "`pip install eclipse-sumo`, or set SUMO_HOME.")


def build_network(force: bool = False) -> str:
    """Generate ``cross.net.xml`` with netconvert (idempotent)."""
    if os.path.exists(NET_PATH) and not force:
        return NET_PATH
    binary = find_sumo_binary("netconvert")
    os.makedirs(ASSETS_DIR, exist_ok=True)
    nodes, edges = [], []
    nodes.append('    <node id="C" x="0" y="0" type="priority"/>')
    for i in range(4):
        zx, zy = ZONE_POS[i]
        fx, fy = FEEDER_POS[i]
        nodes.append(f'    <node id="J{i}" x="{zx:g}" y="{zy:g}" type="priority"/>')
        nodes.append(f'    <node id="F{i}" x="{fx:g}" y="{fy:g}" type="dead_end"/>')
        edges.append(f'    <edge id="in_{i}" from="F{i}" to="J{i}" numLanes="1" '
                     f'speed="10"/>')
        edges.append(f'    <edge id="cin_{i}" from="J{i}" to="C" numLanes="1" '
                     f'speed="15"/>')
        edges.append(f'    <edge id="cout_{i}" from="C" to="J{i}" numLanes="1" '
                     f'speed="15"/>')
    with tempfile.TemporaryDirectory() as td:
        nod = os.path.join(td, "nodes.nod.xml")
        edg = os.path.join(td, "edges.edg.xml")
        with open(nod, "w") as f:
            f.write('<nodes>\n' + "\n".join(nodes) + '\n</nodes>\n')
        with open(edg, "w") as f:
            f.write('<edges>\n' + "\n".join(edges) + '\n</edges>\n')
        subprocess.run([binary, "--node-files", nod, "--edge-files", edg,
                        "--output-file", NET_PATH, "--no-turnarounds", "true",
                        "--junctions.corner-detail", "0"],
                       check=True, capture_output=True)
    return NET_PATH


def load_net():
    """Load the cross network geometry via sumolib (no binary needed)."""
    return sumolib.net.readNet(NET_PATH)


if __name__ == "__main__":
    path = build_network(force="--force" in sys.argv)
    net = load_net()
    print(f"network: {path}")
    print(f"edges: {len(net.getEdges())}  nodes: {len(net.getNodes())}")
