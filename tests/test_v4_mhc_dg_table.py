"""CPU core tests: mega_mhc is chosen per calibrated row count, not by one bound.

Until 2026-11-23 the dispatch took mega_mhc only up to the largest size from which it won at
EVERY smaller size. On 4x B300 the 16-row cell won by 8 % (under the 10 % margin), so the route
was off at every size although it was 1.5-2.4x faster from 64 to 1,024 rows. These tests pin
the per-size choice (`_wins_by_size`, `dg_takes`) with that measured table.
"""
from tnd.kernels import v4_mhc_fused as M

D = 4096
# B300, tree 292a2b37, ms per post+pre step (tnd route, mega_mhc), GPU-bound timing
B300 = {16: (0.013, 0.012), 32: (0.014, 0.013), 64: (0.019, 0.013), 128: (0.029, 0.013),
        256: (0.036, 0.015), 512: (0.036, 0.018), 1024: (0.037, 0.025), 2048: (0.053, 0.051)}


def _install(out, margin=M.DG_MARGIN, again=None):
    M.clear_dg()
    wins = M._wins_by_size(dict(out), margin, again)
    M._DG_TABLE[D] = tuple(sorted(wins.items()))
    M._DG_UPTO[D] = max((b for b, w in wins.items() if w), default=0)
    return wins


def test_a_close_small_size_does_not_turn_the_route_off_everywhere():
    wins = _install(B300)
    assert wins == {16: False, 32: False, 64: True, 128: True, 256: True, 512: True,
                    1024: True, 2048: False}
    # the old rule: no size at all
    assert M._range_upto(dict(B300), M.DG_MARGIN) == 0
    assert M._DG_UPTO[D] == 1024
    M.clear_dg()


def test_a_batch_takes_the_choice_of_the_smallest_calibrated_size_at_or_above_it():
    _install(B300)
    assert [M.dg_takes(D, b) for b in (1, 16, 17, 32, 33, 64, 100, 128, 1024)] == \
        [False, False, False, False, True, True, True, True, True]
    # past 1,024 the 2,048 cell decides; past the table the largest cell's choice holds
    assert not M.dg_takes(D, 1025)
    assert not M.dg_takes(D, 1 << 20)
    M.clear_dg()


def test_without_a_table_the_single_bound_still_decides_and_a_loser_gets_a_second_look():
    M.clear_dg()
    M._DG_UPTO[D] = 128                       # set directly, as the GPU tests do
    assert M.dg_takes(D, 128) and not M.dg_takes(D, 129) and not M.dg_takes(D, 0)
    # one slow sample at 16 rows: measured again, the faster time is kept, and it now wins
    seen = []

    def again(b):
        seen.append(b)
        return (0.020, 0.010)     # each route keeps its faster time: (0.013, 0.010)
    wins = _install({16: (0.013, 0.0125), 128: (0.029, 0.013)}, again=again)
    assert seen == [16] and wins == {16: True, 128: True}
    M.clear_dg()
    assert not M.dg_takes(D, 64) and M._DG_UPTO == {} and M._DG_TABLE == {}
