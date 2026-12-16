import json
from pathlib import Path

from wireless_ai.vehicular_link import VehicularLink


def first_three(candidates, k):

    return [
        c["vehicle"] for c in candidates[:k]
    ]


sim = VehicularLink(
    seed=42,
    arrival_prob=0.15,
    csi_delay=2,
    target_bler=0.1,
)

trace = []
transmissions = []

num_slots = 1000

for _ in range(num_slots):

    result = sim.step(first_three)

    trace.append(result)

    transmissions.extend(
        result["transmissions"]
    )

summary = sim.env.summary()

attempts = len(transmissions)

failures = sum(
    not tx["success"]
    for tx in transmissions
)

duration_s = (
    num_slots * sim.env.slot_ms / 1000
)

summary.update({
    "seed": 42,
    "arrival_prob": 0.15,
    "num_vehicles": sim.env.n,
    "num_slots": num_slots,
    "slot_ms": sim.env.slot_ms,
    "csi_delay_slots": 2,
    "ack_delay_slots": 1,
    "target_bler": 0.1,
    "mcs": sim.mcs,
    "phy_block_bytes": sim.block_bytes,
    "attempted_blocks": attempts,
    "failed_blocks": failures,
    "observed_bler":
        failures / max(attempts, 1),
    "deadline_delivery_ratio":
        summary["delivered"]
        / max(summary["generated"], 1),
    "timely_goodput_kbps":
        summary["delivered_bytes"]
        * 8 / duration_s / 1000,
    "final_olla_offsets_db": [
        link.offset_db for link in sim.feedback
    ],
})

assert attempts > 0

assert summary["generated"] == sum(
    summary[k] for k in [
        "delivered",
        "expired",
        "retry_dropped",
        "pending",
    ]
)

out = Path("results/step6b")
out.mkdir(parents=True, exist_ok=True)

(out / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

(out / "trace.json").write_text(
    json.dumps(trace, indent=2)
)

print(json.dumps(summary, indent=2))