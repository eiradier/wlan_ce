import numpy as np
import pytest
from wlanbe import tone_plan, ltf_tones, EhtConfig


def test_ru242_20mhz():
    p = tone_plan(20)
    assert p["nfft"] == 256
    assert p["occupied"].size == 242 and p["data"].size == 234 and p["pilots"].size == 8
    assert not set(p["occupied"]) & {-1, 0, 1}
    assert p["occupied"].min() == -122 and p["occupied"].max() == 122
    # guardas: 6 inferiores (-128..-123) y 5 superiores (123..127)
    assert -128 + 6 == -122 and 127 - 5 == 122
    assert np.array_equal(p["pilots"], -p["pilots"][::-1])          # simetricos
    assert set(p["pilots"]) <= set(p["occupied"])


@pytest.mark.parametrize("t,n", [(4, 242), (2, 122), (1, 60)])
def test_ltf_tones(t, n):
    k = ltf_tones(20, t)
    assert k.size == n and np.all(k % (4 // t) == 0)


def test_other_bw_blocked():
    """40 y 160 MHz no forman parte del benchmark."""
    with pytest.raises(NotImplementedError):
        tone_plan(160)
    with pytest.raises(NotImplementedError):
        EhtConfig(bw_mhz=40)


def test_config_rules():
    with pytest.raises(ValueError):
        EhtConfig(ltf_type=2, ltf_gi_us=3.2)        # 2x + 3.2 us no existe en EHT
    with pytest.raises(ValueError):
        EhtConfig(ltf_type=1)                        # 1x solo HE
    EhtConfig(ltf_type=1, strict=False)
    with pytest.raises(ValueError):
        EhtConfig(gi_us=0.4)


def test_durations():
    c = EhtConfig(oversampling=1, gi_us=0.8)
    assert c.data_len == 256 + 16                    # 12.8 + 0.8 us a 20 MHz
    assert EhtConfig(oversampling=1, ltf_type=2, gi_us=1.6).ltf_len == 128 + 32   # 6.4 + 1.6 us
    assert EhtConfig(oversampling=1, ltf_type=4, gi_us=3.2).ltf_len == 256 + 64   # 12.8 + 3.2 us
    assert EhtConfig().fs_sim == 100e6 and EhtConfig().df == 78125.0
