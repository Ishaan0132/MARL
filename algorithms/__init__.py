"""MARL algorithm prototypes (report Section 5).

Registry mapping algorithm names to agent classes:
    ippo         IndependentPPOAgent   (decentralised, individual rewards)
    mappo        MAPPOAgent            (utilitarian CTDE MAPPO)
    qmix         QMIXAgent             (monotonic value decomposition)
    fair_mappo   FairMAPPOAgent        (Lagrangian fairness-constrained MAPPO)
"""

from algorithms.base import BaseMARLAgent
from algorithms.fair_mappo import FairMAPPOAgent
from algorithms.ippo import IndependentPPOAgent
from algorithms.mappo import MAPPOAgent
from algorithms.qmix import QMIXAgent

ALGORITHMS = {
    "ippo": IndependentPPOAgent,
    "mappo": MAPPOAgent,
    "qmix": QMIXAgent,
    "fair_mappo": FairMAPPOAgent,
}

__all__ = ["BaseMARLAgent", "IndependentPPOAgent", "MAPPOAgent", "QMIXAgent",
           "FairMAPPOAgent", "ALGORITHMS"]
