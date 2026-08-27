import numpy as np

from train_ppo import episode_records


def test_gymnasium_13_vectorized_final_info():
    infos = {
        "final_info": {
            "episode": {
                "r": np.asarray([3.0, -2.0]),
                "l": np.asarray([1400, 1410]),
            },
            "_episode": np.asarray([True, False]),
        },
        "_final_info": np.asarray([True, False]),
    }
    assert episode_records(infos) == [(3.0, 1400)]


def test_legacy_final_info_list():
    infos = {
        "final_info": [
            {"episode": {"r": 1.0, "l": 10}},
            None,
        ],
        "_final_info": np.asarray([True, False]),
    }
    assert episode_records(infos) == [(1.0, 10)]
