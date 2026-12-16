from collections import deque


class LinkFeedback:

    def __init__(self, csi_delay=2, target_bler=0.1):

        self.csi_delay = csi_delay
        self.target_bler = target_bler

        self.csi_db = None
        self.csi_slot = None
        self.offset_db = 0.0

        self.pending_csi = deque()
        self.pending_ack = deque()

    def report_csi(self, slot, sinr_db):

        self.pending_csi.append(
            (slot + self.csi_delay, slot, sinr_db)
        )

    def report_ack(self, slot, success):

        self.pending_ack.append(
            (slot + 1, success)
        )

    def advance(self, slot):

        while (
            self.pending_csi
            and self.pending_csi[0][0] <= slot
        ):
            _, measured_slot, sinr_db = (
                self.pending_csi.popleft()
            )

            self.csi_db = sinr_db
            self.csi_slot = measured_slot

        while (
            self.pending_ack
            and self.pending_ack[0][0] <= slot
        ):
            _, success = self.pending_ack.popleft()

            if success:
                self.offset_db += self.target_bler
            else:
                self.offset_db -= (
                    1.0 - self.target_bler
                )

            self.offset_db = max(
                -5.0, min(5.0, self.offset_db)
            )

    def observe(self, slot):

        return {
            "csi_db": self.csi_db,
            "csi_age": (
                None if self.csi_slot is None
                else slot - self.csi_slot
            ),
            "olla_offset_db": self.offset_db,
        }


def select_mcs(
    observation,
    mcs_payload_bits,
    predict_bler,
    target_bler=0.1,
):

    if observation["csi_db"] is None:
        return None

    adjusted_sinr = (
        observation["csi_db"]
        + observation["olla_offset_db"]
    )

    feasible = []

    for mcs in mcs_payload_bits:

        bler = predict_bler(
            mcs, adjusted_sinr
        )

        if bler <= target_bler:
            feasible.append(mcs)

    if not feasible:
        return None

    return max(
        feasible,
        key=lambda mcs: mcs_payload_bits[mcs]
    )

def select_mcs(
    observation,
    mcs_payload_bits,
    predict_bler,
    target_bler=0.1,
):

    if observation["csi_db"] is None:
        return None

    adjusted_sinr = (
        observation["csi_db"]
        + observation["olla_offset_db"]
    )

    feasible = []

    for mcs in mcs_payload_bits:

        bler = predict_bler(
            mcs, adjusted_sinr
        )

        if bler <= target_bler:
            feasible.append(mcs)

    if not feasible:
        return None

    return max(
        feasible,
        key=lambda mcs: mcs_payload_bits[mcs]
    )