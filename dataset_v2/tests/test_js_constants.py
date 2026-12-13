"""webxr/hand_contract.js is generated from hand_contract.py; it must never drift from it."""
import re

from dataset_v2 import export_js_constants as ex
from dataset_v2 import hand_contract as hc


def test_generated_file_is_up_to_date():
    assert ex.OUT.read_text(encoding="utf-8") == ex.render(), "run: python -m dataset_v2.export_js_constants"


def test_reference_quats_roundtrip_exactly():
    text = ex.render()
    for side, rows in hc.REFERENCE_QUATS.items():
        block = text.split(f"  {side}: [", 1)[1].split("\n  ],", 1)[0]
        parsed = [tuple(float(v) for v in m.split(",")) for m in re.findall(r"\[([^\]]+)\]", block)]
        assert parsed == [tuple(float(v) for v in r) for r in rows]
        assert len(parsed) == hc.N_JOINTS


def test_scalars_present():
    text = ex.render()
    assert f"export const N_CHANNELS = {hc.N_CHANNELS};" in text
    assert f'export const HAND_V1 = "{hc.HAND_V1}";' in text
    assert f"export const HEADING_MIN_HORIZONTAL = {hc.HEADING_MIN_HORIZONTAL};" in text
