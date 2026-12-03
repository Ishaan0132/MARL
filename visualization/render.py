"""Render recorded SUMO replays as an animated GIF and a keyframe strip.

Each frame: left = the SUMO cross network with live traffic (demand queues =
backlogs, relays = assist/exploit/contribute events, zone markers coloured by
the agent's current action); right = live fairness panel (per-agent backlog
bars with the health threshold, per-agent returns, public-good stock, and
step / SW / Gini / min-return / lambda readouts).
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from visualization.sumo_network import ARM_LEN, FEEDER_LEN, load_net
from visualization.replay import ACTION_COLORS

ACTION_NAMES = ("IDLE", "SERVE", "EXPLOIT", "CONTRIBUTE", "ASSIST")
HEALTH_FRAC = 0.75
QUEUE_CAP = 8.0

_EDGE_STYLE = {
    "in": dict(color="#37474f", lw=6.5, zorder=1),
    "cin": dict(color="#b0bec5", lw=2.2, zorder=1),
    "cout": dict(color="#cfd8dc", lw=2.2, zorder=1, ls=(0, (4, 3))),
}


def _draw_map(ax, net) -> None:
    for edge in net.getEdges():
        eid = edge.getID()
        kind = eid.split("_")[0]
        xs, ys = zip(*edge.getShape())
        style = dict(_EDGE_STYLE.get(kind, dict(color="#cccccc", lw=1)))
        ax.plot(xs, ys, solid_capstyle="round", **style)
    # zone pads + labels
    zone_pos = {0: (0, ARM_LEN), 1: (ARM_LEN, 0), 2: (0, -ARM_LEN), 3: (-ARM_LEN, 0)}
    for i, (x, y) in zone_pos.items():
        tag = "Agent %d  (hotspot)" % i if i == 0 else "Agent %d" % i
        ax.add_patch(plt.Rectangle((x - 11, y - 11), 22, 22, facecolor="#eceff1",
                                   edgecolor="#90a4ae", lw=1.2, zorder=2))
        ax.text(x, y + 16, tag, ha="center", va="bottom", fontsize=8.5,
                color="#263238", zorder=6)
    ax.add_patch(plt.Circle((0, 0), 9, facecolor="#fff8e1", edgecolor="#f9a825",
                            lw=1.5, zorder=2))
    ax.text(0, -13, "public-good\npool", ha="center", va="top", fontsize=8,
            color="#8d6e00", zorder=6)
    for i, (dx, dy) in {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}.items():
        ax.annotate("", xy=(dx * (ARM_LEN + FEEDER_LEN), dy * (ARM_LEN + FEEDER_LEN)),
                    xytext=(dx * ARM_LEN, dy * ARM_LEN),
                    arrowprops=dict(arrowstyle="-|>", color="#78909c", lw=1.4),
                    zorder=1)
    lim = ARM_LEN + FEEDER_LEN + 22
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal"); ax.axis("off")


def _draw_panels(axes, state, n_agents, t_total) -> None:
    ax_b, ax_r, ax_p, ax_t = axes
    backlog = state["backlog"]
    colors = [ACTION_COLORS[int(a)][0] for a in state["actions"]]

    ax_b.clear()
    ax_b.bar(range(n_agents), backlog, color=["#455a64"] * n_agents, width=0.62)
    ax_b.axhline(HEALTH_FRAC * QUEUE_CAP, color="#e53935", lw=1.2, ls="--")
    ax_b.text(n_agents - 0.45, HEALTH_FRAC * QUEUE_CAP, " healthy",
              color="#e53935", fontsize=7, va="bottom", ha="right")
    ax_b.set_ylim(0, QUEUE_CAP); ax_b.set_ylabel("backlog", fontsize=8)
    ax_b.tick_params(labelsize=7)
    ax_b.set_title("queue length = SUMO demand", fontsize=8.5, loc="left")

    ax_r.clear()
    ret = np.asarray(state["returns"])
    ax_r.bar(range(n_agents), ret, color=colors, width=0.62)
    ax_r.set_ylim(min(-1, ret.min() - 1), max(ret.max() + 1, 1))
    ax_r.set_ylabel("return", fontsize=8); ax_r.tick_params(labelsize=7)
    ax_r.set_title("per-agent returns (bar = last action colour)",
                   fontsize=8.5, loc="left")

    ax_p.clear()
    ax_p.barh([0], [state["public_good"]], color="#f9a825", height=0.55)
    ax_p.set_xlim(0, 8); ax_p.set_ylim(-0.6, 0.6)
    ax_p.set_yticks([]); ax_p.tick_params(labelsize=7)
    ax_p.set_xlabel("public-good stock (yellow relays feed it)", fontsize=8)

    ax_t.clear(); ax_t.axis("off")
    lam = state.get("lambda", 0.0)
    ax_t.text(0.0, 0.92, f"step {state['t'] + 1}/{t_total}", fontsize=11,
              fontweight="bold", va="top")
    lines = [
        f"social welfare  W = {state['social_welfare']:8.2f}",
        f"fairness  Gini G = {state['gini']:8.3f}",
        f"worst-off return = {state['min_reward']:8.2f}",
        f"dual multiplier  λ = {lam:8.3f}",
    ]
    for k, ln in enumerate(lines):
        ax_t.text(0.0, 0.70 - 0.13 * k, ln, fontsize=9.5, family="monospace",
                  va="top")
    handles = [plt.Line2D([], [], marker="o", ls="", color=ACTION_COLORS[a][0],
                          label=ACTION_NAMES[a]) for a in range(5)]
    handles += [plt.Line2D([], [], marker="o", ls="", color="#606060",
                           label="demand (= backlog)")]
    ax_t.legend(handles=handles, loc="upper left", fontsize=6.5, frameon=False,
                ncol=2, bbox_to_anchor=(0.02, 0.30))


def render_frames(record: Dict, out_gif: str, out_strip: str,
                  skip: int = 2, fps_ms: int = 120, dpi: int = 90) -> Dict:
    """Draw every ``skip``-th recorded frame; save GIF + keyframe strip."""
    net = load_net()
    frames = record["frames"]
    n = record["n_agents"]
    t_total = len(frames)
    sel = frames[::skip]

    fig = plt.figure(figsize=(11.5, 6.2), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.12)
    ax_map = fig.add_subplot(gs[0, 0])
    sub = gs[0, 1].subgridspec(4, 1, height_ratios=[1.5, 1.5, 0.6, 1.7], hspace=0.55)
    axes = [fig.add_subplot(sub[i]) for i in range(4)]

    pil_frames: List[Image.Image] = []
    for f in sel:
        ax_map.clear(); ax_map.axis("off")
        _draw_map(ax_map, net)
        veh = f["vehicles"]
        for kind, marker, size in [("demand", "o", 26), ("dump", "D", 42),
                                   ("assist", "D", 42), ("contribute", "D", 42)]:
            pts = [v for v in veh if v["kind"] == kind]
            if pts:
                ax_map.scatter([p["x"] for p in pts], [p["y"] for p in pts],
                               c=[p["color"] for p in pts], s=size,
                               marker=marker, zorder=4,
                               edgecolors="white", linewidths=0.4)
        for v in veh:
            if v["kind"] == "marker":
                ax_map.scatter([v["x"]], [v["y"]], c=[v["color"]], s=210,
                               marker="s", zorder=5, edgecolors="k",
                               linewidths=0.8)
                ax_map.text(v["x"], v["y"], str(v["zone"]), ha="center",
                            va="center", fontsize=6.5, color="white",
                            fontweight="bold", zorder=6)
        _draw_panels(axes, f["state"], n, t_total)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(buf[:, :, :4].copy(), "RGBA")
                         .convert("P", palette=Image.ADAPTIVE, colors=128))
    plt.close(fig)

    os.makedirs(os.path.dirname(os.path.abspath(out_gif)), exist_ok=True)
    pil_frames[0].save(out_gif, save_all=True, append_images=pil_frames[1:],
                       duration=fps_ms, loop=0, optimize=True)

    # keyframe strip: 6 evenly spaced frames, 2 rows x 3 cols
    strip_src = pil_frames[::max(1, len(pil_frames) // 6)][:6]
    w, h = strip_src[0].size
    strip = Image.new("RGB", (w * 3, h * ((len(strip_src) + 2) // 3)), "white")
    for k, im in enumerate(strip_src):
        strip.paste(im.convert("RGB"), ((k % 3) * w, (k // 3) * h))
    strip.save(out_strip)
    return {"gif_frames": len(pil_frames), "gif_bytes": os.path.getsize(out_gif),
            "strip_bytes": os.path.getsize(out_strip)}
