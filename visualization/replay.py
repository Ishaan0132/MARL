"""TraCI replay of a greedy evaluation episode on the SUMO cross network.

``record_episode`` runs the agent once (greedy) and snapshots the environment
every step; ``replay_in_sumo`` then drives those snapshots through SUMO:

* demand vehicles queue on each arm's feeder edge — the queue length is the
  agent's backlog (int(round));
* SERVE removes cars from the front of the queue (service drains it);
* EXPLOIT sends a red dump relay through the hub to a victim arm;
* ASSIST sends a blue relief relay to the most-burdened arm;
* CONTRIBUTE sends a yellow relay into the central public-good pool;
* a marker vehicle parked at every zone junction is recoloured each step to
  the agent's current action.

Positions of every vehicle are recorded per step, together with the fairness
metrics, so :mod:`visualization.render` can draw an animation.  When no SUMO
binary is available, ``replay_offline`` produces the same record by computing
positions along the network geometry with pure-python ``sumolib``.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections import deque
from typing import Dict, List, Optional

import numpy as np

from environments.mixed_motive_env import (ACTION_ASSIST, ACTION_CONTRIBUTE,
                                           ACTION_EXPLOIT, ACTION_IDLE,
                                           ACTION_SERVE)
from src.fairness_metrics import fairness_snapshot
from visualization.sumo_network import (MARKER_POS, STOP_POS, load_net)

ACTION_COLORS = {
    ACTION_IDLE: ("#9e9e9e", (158, 158, 158)),
    ACTION_SERVE: ("#2e7d32", (46, 125, 50)),
    ACTION_EXPLOIT: ("#c62828", (198, 40, 40)),
    ACTION_CONTRIBUTE: ("#f9a825", (249, 168, 37)),
    ACTION_ASSIST: ("#1565c0", (21, 101, 192)),
}
DEMAND_COLOR = ("#606060", (96, 96, 96))
RELAY_COLORS = {"dump": (198, 40, 40), "assist": (21, 101, 192),
                "contribute": (249, 168, 37)}

QUEUE_GAP = 8.0     # meters between queued demand vehicles
RELAY_SPEED = 40.0  # m/s so a relay crosses two edges in ~4 sim-steps


# --------------------------------------------------------------------- #
# 1) greedy rollout + env snapshots                                      #
# --------------------------------------------------------------------- #
def record_episode(env, agent) -> Dict:
    """Run one greedy episode and snapshot the environment every step."""
    snapshots = []
    obs, state = env.reset()
    T = env.cfg.episode_length
    for t in range(T):
        actions, _, _ = agent.act(obs, state, greedy=True)
        obs, state, rewards, done, info = env.step(actions)
        snap = fairness_snapshot(env.episode_returns, epsilon=0.12,
                                 metric="gini")
        snapshots.append({
            "t": t,
            "backlog": env.backlog.copy(),
            "returns": env.episode_returns.copy(),
            "actions": np.asarray(actions, dtype=int),
            "arrivals": info["arrivals"].copy(),
            "public_good": float(info["public_good"]),
            "rewards": np.asarray(rewards, dtype=np.float64),
            "social_welfare": snap["social_welfare"],
            "gini": snap["gini"],
            "jain": snap["jain"],
            "min_reward": snap["min_reward"],
            "lambda": float(getattr(agent, "lam", 0.0)),
        })
    return {"snapshots": snapshots, "episode_length": T,
            "n_agents": env.n_agents,
            "final_returns": env.episode_returns.copy()}


# --------------------------------------------------------------------- #
# 2) SUMO choreography (shared by live-TraCI and offline modes)          #
# --------------------------------------------------------------------- #
def _plan_queues(snapshots) -> List[Dict]:
    """Per step, per zone: the desired demand-vehicle count and FIFO meta."""
    plan = []
    for snap in snapshots:
        counts = [int(round(b)) for b in snap["backlog"]]
        plan.append({"t": snap["t"], "counts": counts})
    return plan


def _event_relays(snapshots, n_agents) -> List[Dict]:
    """List of relay events: (step, kind, from_zone, to_zone_or_None)."""
    events = []
    for snap in snapshots:
        t, actions = snap["t"], snap["actions"]
        for i in range(n_agents):
            a = int(actions[i])
            if a == ACTION_EXPLOIT:
                # the env dumps on a random peer; visualise the relay heading
                # to the currently most-burdened peer if unknown -> any peer
                victim = (i + 1) % n_agents
                events.append({"t": t, "kind": "dump", "src": i, "dst": victim})
            elif a == ACTION_ASSIST:
                bl = snap["backlog"].copy()
                bl[i] = -np.inf
                dst = int(np.argmax(bl))
                events.append({"t": t, "kind": "assist", "src": i, "dst": dst})
            elif a == ACTION_CONTRIBUTE:
                events.append({"t": t, "kind": "contribute", "src": i,
                               "dst": None})
    return events


def replay_offline(record: Dict) -> Dict:
    """Compute vehicle positions without a SUMO binary (pure sumolib).

    Queued demand sits along the feeder at STOP_POS - k*QUEUE_GAP; relays
    travel their route polyline in ``RELAY_STEPS`` sim-steps; markers park at
    MARKER_POS on cout_i.  Also writes the sumo-gui scenario files.
    """
    net = load_net()
    n = record["n_agents"]

    def edge_shape(edge_id):
        e = net.getEdge(edge_id)
        return list(e.getShape())

    def shape_at(edge_ids, offset):
        for eid in edge_ids:
            shp = edge_shape(eid)
            seg = np.array(shp)
            d = np.cumsum(np.r_[0, np.linalg.norm(np.diff(seg, axis=0), axis=1)])
            if offset <= d[-1] + 1e-6:
                k = int(np.searchsorted(d, offset) - 1)
                k = max(0, min(k, len(seg) - 2))
                f = (offset - d[k]) / max(d[k + 1] - d[k], 1e-6)
                p = seg[k] + f * (seg[k + 1] - seg[k])
                return float(p[0]), float(p[1])
            offset -= d[-1]
        x, y = edge_shape(edge_ids[-1])[-1]
        return float(x), float(y)

    frames = []
    queues: List[deque] = [deque() for _ in range(n)]
    live_relays: List[Dict] = []          # dicts with route, start, veh meta
    RELAY_STEPS = {"contribute": 4, "dump": 6, "assist": 6}

    for snap, pq in zip(record["snapshots"], _plan_queues(record["snapshots"])):
        t = snap["t"]
        # queue sync (FIFO: serve/drop removes from the front)
        for i in range(n):
            q = queues[i]
            while len(q) > pq["counts"][i]:
                q.popleft()
            while len(q) < pq["counts"][i]:
                q.append({"ins": t, "kind": "demand", "zone": i})
        vehicles = []
        # demand queues
        for i in range(n):
            for k, veh in enumerate(queues[i]):
                off = max(STOP_POS - QUEUE_GAP * k, 0.0)
                x, y = shape_at([f"in_{i}"], off)
                vehicles.append({"kind": "demand", "color": DEMAND_COLOR[0],
                                 "x": x, "y": y})
        # relays in transit
        for r in list(live_relays):
            steps = RELAY_STEPS[r["kind"]]
            f = min((t - r["t0"]) / steps, 1.0)
            route = (["in_%d" % r["src"], "cin_%d" % r["src"]]
                     + ([] if r["dst"] is None else ["cout_%d" % r["dst"]]))
            x, y = shape_at(route, f * (90.0 + 60.0 + (60.0 if r["dst"] is not None else 0.0)))
            vehicles.append({"kind": r["kind"],
                             "color": _hex(RELAY_COLORS[r["kind"]]),
                             "x": x, "y": y})
            if f >= 1.0:
                live_relays.remove(r)
        # new relays from this step's actions
        for ev in _event_relays([snap], n):
            live_relays.append({"t0": ev["t"], **ev})
        # agent markers
        for i in range(n):
            x, y = shape_at([f"cout_{i}"], MARKER_POS)
            vehicles.append({"kind": "marker", "zone": i,
                             "action": int(snap["actions"][i]),
                             "color": ACTION_COLORS[int(snap["actions"][i])][0],
                             "x": x, "y": y})
        frames.append({"t": t, "vehicles": vehicles,
                       "state": _panel_state(snap)})
    record["frames"] = frames
    record["mode"] = "offline"
    return record


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _panel_state(snap) -> Dict:
    return {k: snap[k] for k in ("t", "backlog", "returns", "actions",
                                 "public_good", "social_welfare", "gini",
                                 "jain", "min_reward", "lambda")}


# --------------------------------------------------------------------- #
# 3) live TraCI replay                                                   #
# --------------------------------------------------------------------- #
def replay_in_sumo(record: Dict, work_dir: str, gui: bool = False,
                   extra_args: Optional[List[str]] = None) -> Dict:
    """Run the recorded choreography through a live SUMO simulation."""
    import traci  # optional dependency: only the live TraCI path needs it
    from visualization.sumo_network import find_sumo_binary

    os.makedirs(work_dir, exist_ok=True)
    cfg = os.path.join(work_dir, "scene.sumocfg")
    with open(cfg, "w") as f:
        f.write(f"<configuration>\n  <net-file value=\"{os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         'sumo_assets', 'cross.net.xml'))}\"/>\n"
            "  <time><step-length value=\"1\"/></time>\n"
            "  <processing><no-step-log value=\"true\"/></processing>\n"
            "</configuration>\n")
    binary = find_sumo_binary("sumo-gui" if gui else "sumo")
    cmd = [binary, "-c", cfg, "--step-length", "1", "--no-step-log", "true"]
    if extra_args:
        cmd += extra_args
    traci.start(cmd, label="viz")
    conn = traci.getConnection("viz")

    n = record["n_agents"]
    for i in range(n):
        conn.route.add(f"q_{i}", [f"in_{i}"])
        conn.route.add(f"pool_{i}", [f"in_{i}", f"cin_{i}"])
        for j in range(n):
            conn.route.add(f"relay_{i}_{j}", [f"in_{i}", f"cin_{i}", f"cout_{j}"])
        conn.route.add(f"mark_{i}", [f"cout_{i}"])

    vtype_defs = [
        ("demand", 6.0, 2.0, 10.0, DEMAND_COLOR[1]),
        ("relay_dump", 8.0, 2.0, RELAY_SPEED, RELAY_COLORS["dump"]),
        ("relay_assist", 8.0, 2.0, RELAY_SPEED, RELAY_COLORS["assist"]),
        ("relay_contribute", 8.0, 2.0, RELAY_SPEED, RELAY_COLORS["contribute"]),
        ("agent", 12.0, 1.0, 0.5, (30, 30, 30)),
    ]
    for name, ln, gap, spd, col in vtype_defs:
        conn.vehicletype.copy("DEFAULT_VEHTYPE", name)
        conn.vehicletype.setLength(name, ln)
        conn.vehicletype.setMinGap(name, gap)
        conn.vehicletype.setMaxSpeed(name, spd)
        conn.vehicletype.setColor(name, col)

    # agent markers parked at their zones for the whole episode
    for i in range(n):
        conn.vehicle.add(f"agent_{i}", f"mark_{i}", typeID="agent",
                         depart="now", departPos=str(MARKER_POS),
                         departSpeed="0")
        conn.vehicle.setStop(f"agent_{i}", f"cout_{i}", pos=MARKER_POS,
                             duration=2**31 - 1)

    frames = []
    queues: List[deque] = [deque() for _ in range(n)]
    demand_counter = [0] * n
    relay_counter = [0]

    def add_demand(i, t):
        vid = f"d{i}_{demand_counter[i]}_{t}"
        demand_counter[i] += 1
        conn.vehicle.add(vid, f"q_{i}", typeID="demand", depart="now",
                         departPos="base", departSpeed="max")
        conn.vehicle.setStop(vid, f"in_{i}", pos=STOP_POS, duration=2**31 - 1)
        return vid

    def add_relay(kind, src, dst, t):
        vid = f"{kind[0]}{relay_counter[0]}_{t}"
        relay_counter[0] += 1
        route = (f"pool_{src}" if dst is None else f"relay_{src}_{dst}")
        vtype = {"dump": "relay_dump", "assist": "relay_assist",
                 "contribute": "relay_contribute"}[kind]
        conn.vehicle.add(vid, route, typeID=vtype, depart="now",
                         departPos="base", departSpeed="max")
        return vid

    events_by_step: Dict[int, List[Dict]] = {}
    for ev in _event_relays(record["snapshots"], n):
        events_by_step.setdefault(ev["t"], []).append(ev)

    for snap, pq in zip(record["snapshots"], _plan_queues(record["snapshots"])):
        t = snap["t"]
        for i in range(n):                       # queue FIFO sync
            q = queues[i]
            while len(q) > pq["counts"][i]:
                conn.vehicle.remove(q.popleft())
            while len(q) < pq["counts"][i]:
                q.append(add_demand(i, t))
        for ev in events_by_step.get(t, []):     # relays
            add_relay(ev["kind"], ev["src"], ev["dst"], t)
        for i in range(n):                       # marker recolour
            conn.vehicle.setColor(f"agent_{i}",
                                  ACTION_COLORS[int(snap["actions"][i])][1])
        conn.simulationStep()
        vehicles = []
        for vid in conn.vehicle.getIDList():
            if vid.startswith("agent_"):
                zone = int(vid.split("_")[1])
                act = int(snap["actions"][zone])
                vehicles.append({"kind": "marker", "zone": zone,
                                 "action": act,
                                 "color": ACTION_COLORS[act][0],
                                 **_xy(conn.vehicle.getPosition(vid))})
            elif vid.startswith("d"):
                vehicles.append({"kind": "demand", "color": DEMAND_COLOR[0],
                                 **_xy(conn.vehicle.getPosition(vid))})
            else:
                kind = {"x": "dump", "a": "assist", "c": "contribute"}[vid[0]]
                vehicles.append({"kind": kind,
                                 "color": _hex(RELAY_COLORS[kind]),
                                 **_xy(conn.vehicle.getPosition(vid))})
        frames.append({"t": t, "vehicles": vehicles,
                       "state": _panel_state(snap)})

    traci.switch("viz")
    traci.close()
    record["frames"] = frames
    record["mode"] = "traci"
    return record


def _xy(pos) -> Dict:
    return {"x": float(pos[0]), "y": float(pos[1])}


# --------------------------------------------------------------------- #
# 4) static scenario export for interactive sumo-gui viewing             #
# --------------------------------------------------------------------- #
def export_sumo_scenario(record: Dict, out_dir: str, label: str = "episode") -> str:
    """Write a .sumocfg + route file replaying the recorded episode in
    sumo-gui (demand cars stop on feeders until served, then drive through
    the hub; relays depart at their event step; markers carry the dominant
    action colour)."""
    n = record["n_agents"]
    net_path = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sumo_assets", "cross.net.xml"))
    scenes = os.path.join(out_dir, "sumo_scenario", label)
    os.makedirs(scenes, exist_ok=True)

    # per-zone: which step each queued demand car left the queue
    vtypes = ['    <vType id="demand" length="6" minGap="2" accel="2" decel="4"/>',
              '    <vType id="relay_dump" length="8" minGap="2" accel="6" '
              'decel="6" maxSpeed="%g" color="%s"/>' % (RELAY_SPEED, _hex(RELAY_COLORS["dump"])),
              '    <vType id="relay_assist" length="8" minGap="2" accel="6" '
              'decel="6" maxSpeed="%g" color="%s"/>' % (RELAY_SPEED, _hex(RELAY_COLORS["assist"])),
              '    <vType id="relay_contribute" length="8" minGap="2" accel="6" '
              'decel="6" maxSpeed="%g" color="%s"/>' % (RELAY_SPEED, _hex(RELAY_COLORS["contribute"]))]

    vehs = []
    # rebuild queue choreography from the planned counts (arrival/served steps)
    queues: List[deque] = [deque() for _ in range(n)]
    demand_rows = []            # [vid, zone, ins_step, leave_step]
    for pq in _plan_queues(record["snapshots"]):
        t = pq["t"]
        for i in range(n):
            q = queues[i]
            while len(q) > pq["counts"][i]:
                vid = q.popleft()
                for row in demand_rows:
                    if row[0] == vid:
                        row[3] = t
            while len(q) < pq["counts"][i]:
                vid = f"d{i}_{len(demand_rows)}_{t}"
                q.append(vid)
                demand_rows.append([vid, i, t, None])
    for vid, zone, ins, leave in demand_rows:
        until = leave if leave is not None else 2**31 - 1
        vehs.append(
            f'    <vehicle id="{vid}" type="demand" depart="{ins}" '
            f'color="{DEMAND_COLOR[0]}">\n'
            f'      <route edges="in_{zone} cin_{zone}"/>\n'
            f'      <stop lane="in_{zone}_0" startPos="{STOP_POS:g}" until="{until}"/>\n'
            f'    </vehicle>')
    for ev in _event_relays(record["snapshots"], n):
        route = (f"in_{ev['src']} cin_{ev['src']}" if ev["dst"] is None
                 else f"in_{ev['src']} cin_{ev['src']} cout_{ev['dst']}")
        vehs.append(f'    <vehicle id="r{ev["kind"][0]}_{ev["t"]}_{ev["src"]}" '
                    f'type="relay_{ev["kind"]}" depart="{ev["t"]}">\n'
                    f'      <route edges="{route}"/>\n    </vehicle>')
    # markers with dominant-action colour
    actions = np.stack([s["actions"] for s in record["snapshots"]])
    for i in range(n):
        dominant = int(np.bincount(actions[:, i], minlength=5).argmax())
        col = ACTION_COLORS[dominant][0]
        vehs.append(
            f'    <vehicle id="agent_{i}" type="demand" depart="0" color="{col}">\n'
            f'      <route edges="cout_{i}"/>\n'
            f'      <stop lane="cout_{i}_0" startPos="{MARKER_POS:g}" until="2147483647"/>\n'
            f'    </vehicle>')

    # sumo requires route-file entries sorted by departure time
    def _depart(block: str) -> float:
        import re
        m = re.search(r'depart="([0-9.]+)"', block)
        return float(m.group(1)) if m else 0.0
    vehs.sort(key=_depart)

    routes_path = os.path.join(scenes, "routes.rou.xml")
    with open(routes_path, "w") as f:
        f.write('<routes>\n' + "\n".join(vtypes) + "\n" + "\n".join(vehs)
                + "\n</routes>\n")
    cfg_path = os.path.join(scenes, "scene.sumocfg")
    with open(cfg_path, "w") as f:
        f.write('<configuration>\n'
                f'  <net-file value="{net_path}"/>\n'
                f'  <route-files value="{os.path.abspath(routes_path)}"/>\n'
                '  <time><begin value="0"/><end value="%d"/></time>\n'
                '  <processing><no-step-log value="true"/></processing>\n'
                '</configuration>\n' % (record["episode_length"] + 2))
    return cfg_path


def load_record(path: str) -> Dict:
    """Load a saved replay record (npz) back into a dict."""
    data = np.load(path, allow_pickle=True)
    return {k: data[k].item() if data[k].shape == () else data[k]
            for k in data.files}
