from __future__ import annotations

import keras
from keras import ops


def _sparse_labels(y_true):
    return ops.cast(ops.reshape(y_true, (-1,)), 'int32')


def _probabilities(y_pred, from_logits: bool):
    if from_logits:
        return ops.softmax(y_pred, axis=-1)
    return y_pred


@keras.saving.register_keras_serializable(package='hgq')
class SparseCategoricalSoftECE(keras.losses.Loss):
    """Differentiable batch ECE surrogate for sparse categorical targets.

    The hard correctness and bin assignments are treated as stop-gradient
    signals. Gradients flow through the confidence term, pushing confidence
    toward observed batch accuracy in each confidence bin.
    """

    def __init__(
        self,
        n_bins: int = 15,
        from_logits: bool = True,
        name: str = 'sparse_categorical_soft_ece',
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        if n_bins <= 0:
            raise ValueError('n_bins must be positive.')
        self.n_bins = int(n_bins)
        self.from_logits = bool(from_logits)

    def call(self, y_true, y_pred):
        probs = _probabilities(y_pred, self.from_logits)
        labels = _sparse_labels(y_true)
        dtype = probs.dtype

        confidence = ops.max(probs, axis=-1)
        prediction = ops.cast(ops.argmax(probs, axis=-1), 'int32')
        correct = ops.cast(ops.equal(prediction, labels), dtype)
        correct = ops.stop_gradient(correct)

        bin_ids = ops.cast(confidence * self.n_bins, 'int32')
        bin_ids = ops.minimum(bin_ids, self.n_bins - 1)
        bin_ids = ops.maximum(bin_ids, 0)
        bin_ids = ops.stop_gradient(bin_ids)

        batch_size = ops.cast(ops.shape(confidence)[0], dtype)
        eps = ops.cast(keras.backend.epsilon(), dtype)
        ece = ops.cast(0.0, dtype)

        for bin_id in range(self.n_bins):
            mask = ops.cast(ops.equal(bin_ids, bin_id), dtype)
            count = ops.sum(mask)
            bin_weight = count / (batch_size + eps)
            bin_acc = ops.sum(correct * mask) / (count + eps)
            bin_conf = ops.sum(confidence * mask) / (count + eps)
            ece = ece + bin_weight * ops.abs(bin_acc - bin_conf)

        return ece

    def get_config(self):
        config = super().get_config()
        config.update({'n_bins': self.n_bins, 'from_logits': self.from_logits})
        return config


@keras.saving.register_keras_serializable(package='hgq')
class SparseCategoricalCrossentropyWithSoftECE(keras.losses.Loss):
    """Sparse categorical cross-entropy plus a soft-ECE calibration penalty."""

    def __init__(
        self,
        ece_weight: float,
        n_bins: int = 15,
        from_logits: bool = True,
        name: str = 'sparse_categorical_crossentropy_with_soft_ece',
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        if ece_weight < 0:
            raise ValueError('ece_weight must be non-negative.')
        self.ece_weight = float(ece_weight)
        self.n_bins = int(n_bins)
        self.from_logits = bool(from_logits)
        self.soft_ece = SparseCategoricalSoftECE(
            n_bins=self.n_bins,
            from_logits=self.from_logits,
        )

    def call(self, y_true, y_pred):
        ce = keras.losses.sparse_categorical_crossentropy(
            y_true,
            y_pred,
            from_logits=self.from_logits,
        )
        return ce + self.ece_weight * self.soft_ece(y_true, y_pred)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                'ece_weight': self.ece_weight,
                'n_bins': self.n_bins,
                'from_logits': self.from_logits,
            }
        )
        return config
