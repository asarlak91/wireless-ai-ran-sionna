from wireless_ai.vehicular_env import VehicularEnv
from wireless_ai.vehicular_link import VehicularLink


def first_three(candidates, k):

    return [
        c["vehicle"] for c in candidates[:k]
    ]


def test_fragmentation():

    env = VehicularEnv()

    env.add_packet(0, 200, 20)

    env.step([0], lambda v, g, p: 78)

    assert env.delivered == 0
    assert env.queues[0][0].received_bytes == 78

    env.step([0], lambda v, g, p: 78)

    assert env.delivered == 0

    env.step([0], lambda v, g, p: 44)

    assert env.delivered == 1
    assert env.delivered_bytes == 200


def test_partial_expiration():

    env = VehicularEnv()

    env.add_packet(0, 200, 1)
    env.step([0], lambda v, g, p: 78)

    assert env.expired == 1
    assert env.delivered_bytes == 0


def test_block_retry_limit():

    env = VehicularEnv(max_attempts=3)

    env.add_packet(0, 200, 20)

    env.step([0], lambda v, g, p: 78)

    for _ in range(3):
        env.step([0], lambda v, g, p: 0)

    assert env.retry_dropped == 1
    assert env.delivered_bytes == 0


def test_causal_feedback():

    sim = VehicularLink(csi_delay=2)

    r0 = sim.step(first_three)
    r1 = sim.step(first_three)
    r2 = sim.step(first_three)

    assert len(r0["candidates"]) == 0
    assert len(r1["candidates"]) == 0

    for v in range(sim.env.n):

        assert (
            r2["observations"][v]["csi_db"]
            == r0["actual_sinr_db"][v]
        )

        assert (
            r2["observations"][v]["csi_age"]
            == 2
        )


def test_end_to_end():

    sim = VehicularLink(seed=42)

    attempts = 0

    for _ in range(200):

        result = sim.step(first_three)

        assert len(result["events"]) <= 3

        vehicles = [
            e["vehicle"]
            for e in result["events"]
        ]

        assert len(vehicles) == len(set(vehicles))

        attempts += len(vehicles)

    s = sim.env.summary()

    assert attempts > 0
    assert s["delivered"] > 0

    assert s["generated"] == sum(
        s[k] for k in [
            "delivered",
            "expired",
            "retry_dropped",
            "pending",
        ]
    )