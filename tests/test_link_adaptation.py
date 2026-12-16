import pytest

from wireless_ai.link_adaptation import (
    LinkFeedback,
    select_mcs,
)


def test_delayed_csi():

    link = LinkFeedback(csi_delay=2)

    link.report_csi(0, 18.0)
    link.report_csi(1, 14.0)
    link.report_csi(2, 8.0)

    link.advance(1)
    assert link.observe(1)["csi_db"] is None

    link.advance(2)
    assert link.observe(2)["csi_db"] == 18.0
    assert link.observe(2)["csi_age"] == 2

    link.advance(3)
    assert link.observe(3)["csi_db"] == 14.0


def test_ack_feedback():

    link = LinkFeedback()

    link.report_ack(0, True)

    link.advance(0)
    assert link.offset_db == 0.0

    link.advance(1)
    assert link.offset_db == pytest.approx(0.1)

    link.advance(2)
    assert link.offset_db == pytest.approx(0.1)


def test_nack_feedback():

    link = LinkFeedback()

    link.report_ack(0, False)
    link.advance(1)

    assert link.offset_db == pytest.approx(-0.9)


def test_mcs_selection():

    observation = {
        "csi_db": 12.0,
        "olla_offset_db": 0.0,
    }

    payload_bits = {
        "QPSK": 1000,
        "16QAM": 2000,
        "64QAM": 3000,
    }

    def mock_bler(mcs, sinr_db):
        return {
            "QPSK": 0.01,
            "16QAM": 0.05,
            "64QAM": 0.30,
        }[mcs]

    selected = select_mcs(
        observation,
        payload_bits,
        mock_bler,
    )

    assert selected == "16QAM"

    observation["csi_db"] = None

    assert select_mcs(
        observation,
        payload_bits,
        mock_bler,
    ) is None