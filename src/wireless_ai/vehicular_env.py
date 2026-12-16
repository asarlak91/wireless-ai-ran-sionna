from dataclasses import dataclass
import random


@dataclass
class Packet:
    id: int
    size_bytes: int
    created_ms: int
    deadline_ms: int
    attempts: int = 0
    received_bytes: int = 0


class VehicularEnv:
    def __init__(self, n_vehicles=10, seed=42,
                 arrival_prob=0.15, max_attempts=3):

        self.n = n_vehicles
        self.n_groups = 3
        self.slot_ms = 1
        self.max_attempts = max_attempts
        self.arrival_prob = arrival_prob
        self.rng = random.Random(seed)

        self.time_ms = 0

        # Vehicle positions (meters) and speeds (m/s)
        self.positions = [20.0 * i for i in range(self.n)]
        self.speeds = [15.0 + i % 10 for i in range(self.n)]

        # One queue per vehicle
        self.queues = [[] for _ in range(self.n)]

        # Performance counters
        self.generated = self.delivered = 0
        self.expired = self.retry_dropped = 0
        self.delivered_bytes = 0
        self._last_arrival_ms = None

    def add_packet(self, vehicle, size_bytes, deadline_ms):

        if not 0 <= vehicle < self.n:
            raise ValueError("Invalid vehicle")

        if size_bytes <= 0 or deadline_ms <= 0:
            raise ValueError("Size and deadline must be positive")

        p = Packet(
            self.generated,
            size_bytes,
            self.time_ms,
            self.time_ms + deadline_ms
        )

        self.queues[vehicle].append(p)
        self.generated += 1

        return p

    def generate_arrivals(self):

        if self._last_arrival_ms == self.time_ms:
            raise RuntimeError(
                "Arrivals already generated for this slot"
            )

        self._last_arrival_ms = self.time_ms

        for v in range(self.n):

            if self.rng.random() < self.arrival_prob:

                self.add_packet(
                    v,
                    self.rng.choice([50, 100, 200]),
                    self.rng.choice([20, 50, 100])
                )

    def eligible(self):

        return [
            v for v, q in enumerate(self.queues) if q
        ]

    def step(self, selected, receive):

        selected = list(selected)

        # Check resource constraints
        if (len(selected) > self.n_groups
                or len(set(selected)) != len(selected)
                or not set(selected).issubset(self.eligible())):

            raise ValueError("Invalid resource allocation")

        events = []

        # Transmit the first packet in each selected queue
        for group, v in enumerate(selected):

            p = self.queues[v][0]
            p.attempts += 1

            # Receive a complete packet or a PHY block
            result = receive(v, group, p)

            attempt = p.attempts

            remaining = (
                p.size_bytes - p.received_bytes
            )

            # Maintain compatibility with Step 6A
            if isinstance(result, bool):
                received = remaining if result else 0
            else:
                received = result

            if not isinstance(received, int):
                raise ValueError(
                    "Received bytes must be an integer"
                )

            if not 0 <= received <= remaining:
                raise ValueError("Invalid received bytes")

            p.received_bytes += received

            # Entire packet successfully received
            if p.received_bytes == p.size_bytes:

                self.queues[v].pop(0)
                self.delivered += 1
                self.delivered_bytes += p.size_bytes

                outcome = "delivered"

            # Successful PHY block, but packet incomplete
            elif received > 0:

                p.attempts = 0

                outcome = "partial_delivery"

            # Failed block and retry limit reached
            elif p.attempts >= self.max_attempts:

                self.queues[v].pop(0)
                self.retry_dropped += 1

                outcome = "retry_drop"

            # Failed block, another attempt is permitted
            else:

                outcome = "retry_pending"

            events.append(dict(
                vehicle=v,
                group=group,
                packet=p.id,
                attempts=attempt,
                received_bytes=p.received_bytes,
                outcome=outcome
            ))

        # Advance simulation time and vehicle positions
        self.time_ms += self.slot_ms

        self.positions = [
            x + speed * self.slot_ms / 1000
            for x, speed in zip(
                self.positions, self.speeds
            )
        ]

        # Remove expired packets from all queues
        expired_ids = []

        for v, queue in enumerate(self.queues):

            expired_ids.extend(
                p.id for p in queue
                if p.deadline_ms <= self.time_ms
            )

            self.queues[v] = [
                p for p in queue
                if p.deadline_ms > self.time_ms
            ]

        self.expired += len(expired_ids)

        return dict(
            time_ms=self.time_ms,
            events=events,
            expired=expired_ids,
            queue_lengths=[
                len(q) for q in self.queues
            ]
        )

    def summary(self):

        pending = sum(map(len, self.queues))

        return dict(
            generated=self.generated,
            delivered=self.delivered,
            expired=self.expired,
            retry_dropped=self.retry_dropped,
            pending=pending,
            delivered_bytes=self.delivered_bytes
        )