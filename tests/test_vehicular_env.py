import pytest
from wireless_ai.vehicular_env import VehicularEnv


def ack(*args):
    return True


def nack(*args):
    return False


def test_delivery_and_mobility():
    env = VehicularEnv()

    p = env.add_packet(0, 100, 20)
    env.add_packet(0, 200, 50)

    trace = env.step([0], ack)

    assert trace["events"][0]["packet"] == p.id
    assert env.delivered_bytes == 100
    assert len(env.queues[0]) == 1
    assert env.positions[0] == pytest.approx(0.015)


def test_retries():
    env = VehicularEnv(max_attempts=3)
    env.add_packet(0, 100, 20)

    for attempt in (1, 2):
        env.step([0], nack)
        assert env.queues[0][0].attempts == attempt

    env.step([0], nack)

    assert env.retry_dropped == 1
    assert not env.queues[0]


def test_expiration_behind_head():
    env = VehicularEnv()

    env.add_packet(0, 100, 100)
    p = env.add_packet(0, 50, 20)

    for _ in range(20):
        trace = env.step([], ack)

    assert trace["expired"] == [p.id]
    assert env.expired == 1
    assert len(env.queues[0]) == 1


def test_deadline_boundary():
    env = VehicularEnv()
    env.add_packet(0, 100, 20)

    for _ in range(19):
        env.step([], ack)

    env.step([0], ack)

    assert env.delivered == 1
    assert env.expired == 0


def test_resource_constraints():
    env = VehicularEnv()

    for v in range(4):
        env.add_packet(v, 100, 20)

    for invalid in ([0, 0], [0, 1, 2, 3], [9], [10]):
        with pytest.raises(ValueError):
            env.step(invalid, ack)

    assert env.time_ms == 0

    trace = env.step([0, 1, 2], ack)

    assert [
        e["group"] for e in trace["events"]
    ] == [0, 1, 2]


def test_reproducibility_and_accounting():
    def run():
        env = VehicularEnv(seed=42)
        trace = []

        for t in range(100):
            env.generate_arrivals()

            trace.append(env.step(
                env.eligible()[:3],
                lambda v, g, p: (t + v) % 3 != 0
            ))

        s = env.summary()

        assert s["generated"] == sum(
            s[k] for k in (
                "delivered", "expired",
                "retry_dropped", "pending"
            )
        )

        return trace, s

    assert run() == run()