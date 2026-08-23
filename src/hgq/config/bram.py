from typing import Literal, TypedDict


BRAMPlacement = Literal['cost', 'threshold', 'all']


class BRAMConfig(TypedDict, total=False):
    """Configuration for BRAM-aware table-layer resource modelling.

    The surrogate keeps HGQ-LUT's original LUT estimate for tables that remain
    in soft logic and adds a BRAM-equivalent cost for tables selected for block
    RAM placement.
    """

    placement: BRAMPlacement
    block_bits: int
    read_ports: int
    lutram_bits_per_lut: int
    bram_lut_equivalent: float
    min_table_bits: float
    transition_bits: float
    transition_cost: float
    lut_weight: float
    bram_weight: float


DEFAULT_BRAM_CONFIG: BRAMConfig = {
    'placement': 'cost',
    'block_bits': 36 * 1024,
    'read_ports': 2,
    'lutram_bits_per_lut': 64,
    'min_table_bits': 4096.0,
    'transition_bits': 512.0,
    'transition_cost': 64.0,
    'lut_weight': 1.0,
    'bram_weight': 1.0,
}


def normalize_bram_config(config: BRAMConfig | dict | bool | None) -> BRAMConfig | None:
    if config is None or config is False:
        return None

    ret = DEFAULT_BRAM_CONFIG.copy()
    if config is not True:
        ret.update(config)  # type: ignore[arg-type]

    ret['placement'] = str(ret['placement']).lower()  # type: ignore[typeddict-item]
    if ret['placement'] not in ('cost', 'threshold', 'all'):
        raise ValueError(f"Invalid BRAM placement mode {ret['placement']!r}; expected 'cost', 'threshold', or 'all'.")
    if ret['block_bits'] <= 0:
        raise ValueError('BRAM block_bits must be positive.')
    if ret['read_ports'] <= 0:
        raise ValueError('BRAM read_ports must be positive.')
    if ret['lutram_bits_per_lut'] <= 0:
        raise ValueError('BRAM lutram_bits_per_lut must be positive.')
    if ret['transition_bits'] <= 0:
        raise ValueError('BRAM transition_bits must be positive.')
    if ret['transition_cost'] <= 0:
        raise ValueError('BRAM transition_cost must be positive.')

    ret['bram_lut_equivalent'] = float(ret.get('bram_lut_equivalent', ret['block_bits'] / ret['lutram_bits_per_lut']))
    return ret
