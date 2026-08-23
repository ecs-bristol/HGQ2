from keras import Model, ops
from keras.callbacks import Callback

from ...layers import QLayerBase


class FreeEBOPs(Callback):
    def on_epoch_end(self, epoch, logs=None):
        assert logs is not None
        assert isinstance(self.model, Model)
        ebops = 0
        for layer in self.model._flatten_layers():
            if isinstance(layer, QLayerBase) and layer.enable_ebops:
                ebops += int(ops.convert_to_numpy(layer._ebops))  # type: ignore
        logs['ebops'] = ebops


class FreeBRAMs(Callback):
    def on_epoch_end(self, epoch, logs=None):
        assert logs is not None
        assert isinstance(self.model, Model)
        bram_blocks = 0.0
        bram_bits = 0.0
        bram_ebops = 0.0
        lut_ebops = 0.0
        for layer in self.model._flatten_layers():
            bram_blocks += float(ops.convert_to_numpy(getattr(layer, 'bram_blocks', 0.0)))
            bram_bits += float(ops.convert_to_numpy(getattr(layer, 'bram_bits', 0.0)))
            bram_ebops += float(ops.convert_to_numpy(getattr(layer, 'bram_ebops', 0.0)))
            lut_ebops += float(ops.convert_to_numpy(getattr(layer, 'lut_ebops', getattr(layer, 'ebops', 0.0))))

        logs['bram_blocks'] = bram_blocks
        logs['bram_bits'] = bram_bits
        logs['bram_ebops'] = bram_ebops
        logs['lut_ebops'] = lut_ebops
