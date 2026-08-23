import keras
import numpy as np
import pytest
from keras import ops

from hgq.config import LayerConfigScope, QuantizerConfigScope
from hgq.layers import QAdd, QConvT1D, QDenseT
from hgq.utils.sugar import FreeBRAMs


def _scalar(x) -> float:
    return float(ops.convert_to_numpy(x))


def test_qadd_builds_and_round_trips(tmp_path):
    with LayerConfigScope(beta0=0.0, enable_ebops=True):
        lhs = keras.layers.Input(shape=(4,))
        rhs = keras.layers.Input(shape=(4,))
        layer = QAdd()
        outputs = layer([lhs, rhs])
        model = keras.Model([lhs, rhs], outputs)

    x = ops.convert_to_tensor(np.ones((2, 4), dtype='float32'))
    result = model([x, x], training=False)

    assert tuple(result.shape) == (2, 4)
    assert layer.iq.built
    assert len(layer.iq) == 2

    checkpoint = tmp_path / 'qadd.keras'
    model.save(checkpoint)
    loaded = keras.models.load_model(checkpoint)
    loaded_result = loaded([x, x], training=False)

    assert tuple(loaded_result.shape) == (2, 4)


@pytest.mark.parametrize('placement', ['cost', 'threshold', 'all'])
def test_qdenset_bram_scope_updates_training_metrics(placement):
    bram_conf = {
        'placement': placement,
        'bram_weight': 1.0,
        'lut_weight': 1.0,
    }

    with (
        QuantizerConfigScope(place='table', homogeneous_axis=(0,), overflow_mode='SAT'),
        QuantizerConfigScope(place='datalane', default_q_type='kif', homogeneous_axis=(0,), overflow_mode='SAT'),
        LayerConfigScope(beta0=0.0, enable_ebops=True, bram_conf=bram_conf),
    ):
        inputs = keras.layers.Input(shape=(3,))
        layer = QDenseT(4)
        outputs = layer(inputs)
        model = keras.Model(inputs, outputs)

    x = ops.convert_to_tensor(np.ones((2, 3), dtype='float32'))
    _ = model(x, training=True)

    assert layer.enable_bram
    assert _scalar(layer.bram_blocks) > 0.0
    assert _scalar(layer.bram_bits) > 0.0
    assert _scalar(layer.bram_ebops) > 0.0
    if placement == 'all':
        assert _scalar(layer.lut_ebops) == 0.0
    else:
        assert _scalar(layer.lut_ebops) > 0.0
    assert layer.get_config()['bram_conf']['placement'] == placement


def test_free_brams_logs_model_totals():
    with (
        QuantizerConfigScope(place='table', homogeneous_axis=(0,), overflow_mode='SAT'),
        QuantizerConfigScope(place='datalane', default_q_type='kif', homogeneous_axis=(0,), overflow_mode='SAT'),
        LayerConfigScope(beta0=0.0, enable_ebops=True),
    ):
        inputs = keras.layers.Input(shape=(3,))
        outputs = QDenseT(4, bram_conf={'placement': 'all'})(inputs)
        model = keras.Model(inputs, outputs)

    x = ops.convert_to_tensor(np.ones((2, 3), dtype='float32'))
    _ = model(x, training=True)

    callback = FreeBRAMs()
    callback.set_model(model)
    logs = {}
    callback.on_epoch_end(0, logs)

    assert logs['bram_blocks'] > 0.0
    assert logs['bram_bits'] > 0.0
    assert logs['bram_ebops'] > 0.0
    assert logs['lut_ebops'] == 0.0


def test_qconvt_bram_config_round_trips(tmp_path):
    with (
        QuantizerConfigScope(place='table', homogeneous_axis=(0,), overflow_mode='SAT'),
        QuantizerConfigScope(place='datalane', default_q_type='kif', homogeneous_axis=(0,), overflow_mode='SAT'),
        LayerConfigScope(beta0=0.0, enable_ebops=True),
    ):
        inputs = keras.layers.Input(shape=(6, 2))
        layer = QConvT1D(4, 3, bram_conf={'placement': 'all'})
        outputs = layer(inputs)
        model = keras.Model(inputs, outputs)

    x = ops.convert_to_tensor(np.ones((2, 6, 2), dtype='float32'))
    expected = model(x, training=True)

    assert _scalar(layer.bram_blocks) > 0.0
    assert _scalar(layer.lut_ebops) == 0.0

    checkpoint = tmp_path / 'qconvt.keras'
    model.save(checkpoint)
    loaded = keras.models.load_model(checkpoint)
    actual = loaded(x, training=True)
    loaded_layer = next(item for item in loaded.layers if isinstance(item, QConvT1D))

    np.testing.assert_array_equal(ops.convert_to_numpy(expected), ops.convert_to_numpy(actual))
    assert loaded_layer.bram_conf['placement'] == 'all'
    assert _scalar(loaded_layer.bram_blocks) > 0.0
