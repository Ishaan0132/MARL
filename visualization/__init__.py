"""SUMO visualization package: replay MixedMotiveResourceEnv episodes on a
real SUMO street network (report Section 1.2 reference repository, now used
for visualization).

Layout: a four-arm cross.  Agent i occupies one arm (agent 0 = north = the
arrival hotspot).  Demand vehicles queue on the arm's feeder edge (the
backlog), relays drive through the central hub (public-good pool / assist /
exploit-dump routes), and each zone carries an agent marker vehicle coloured
by its current action.
"""

