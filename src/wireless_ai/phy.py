"""Phyisical layer component for Wireless-AI-RAN"""

from dataclasses import dataclass

@dataclass
class PhyConfig:
	"""Configuration for the basic coded SISO link."""
	
	num_bits_per_symbol: int = 2
	code_rate: float = 0.5
	information_bits: int = 512
	batch_size: int = 128
	ebno_db: float = 5.0
	device: str = "cuda:0" 
