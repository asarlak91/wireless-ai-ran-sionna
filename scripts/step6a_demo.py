import json
from pathlib import Path

from wireless_ai.vehicular_env import VehicularEnv


env = VehicularEnv(seed=42, arrival_prob=0.35)

trace = []

for t in range(100):

    env.generate_arrivals()

    selected = env.eligible()[:3]

    trace.append(env.step(
        selected,
        lambda v, g, p: v % 5 != 0 and (t + v) % 3 != 0
    ))

summary = env.summary()

# Verify packet conservation
assert summary["generated"] == sum(
    summary[k] for k in (
        "delivered",
        "expired",
        "retry_dropped",
        "pending"
    )
)

out = Path("results/step6a")
out.mkdir(parents=True, exist_ok=True)

(out / "trace.json").write_text(
    json.dumps(trace, indent=2)
)

(out / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))