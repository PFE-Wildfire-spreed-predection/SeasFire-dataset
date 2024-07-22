import numpy as np
import tensorflow.keras.metrics as metrics
import sklearn.metrics as sk_metrics
import tensorflow as tf


class AUC(tf.keras.metrics.AUC):
    """Custom AUC metric that inherits from tf.keras.metrics.AUC.

    This class overrides the update_state, result, and reset_states methods
    to handle boolean y_true values and cast y_pred to float32.

    Args:
        name (str): Name of the metric.

    Attributes:
        name (str): Name of the metric.

    """

    def __init__(self, name="auc", **kwargs):
        super(AUC, self).__init__(name=name, **kwargs)

    def update_state(self, y_true, y_pred, sample_weight=None):
        """Accumulates the confusion matrix statistics.

        Args:
            y_true (tensor): Ground truth values.
            y_pred (tensor): Predicted values.
            sample_weight (tensor): Optional weighting of each example.

        Returns:
            None

        """
        y_true = tf.cast(y_true, tf.bool)
        y_pred = tf.cast(y_pred, tf.float32)
        return super(AUC, self).update_state(y_true, y_pred, sample_weight)

    def result(self):
        """Computes and returns the metric value.

        Returns:
            float: The computed metric value.

        """
        return super(AUC, self).result()

    def reset_states(self):
        """Resets the metric's state.

        Returns:
            None

        """
        return super(AUC, self).reset_states()


class Accuracy(tf.keras.metrics.Accuracy):
    """Custom accuracy metric that calculates the accuracy of binary classification predictions.

    This metric extends the `tf.keras.metrics.Accuracy` class and adds a threshold parameter
    to determine the classification threshold for the predictions.

    Args:
        threshold (float): The classification threshold. Default is 0.5.
        name (str): Optional name for the metric. Default is 'accuracy'.
        **kwargs: Additional keyword arguments to be passed to the parent class.

    Attributes:
        threshold (float): The classification threshold used for predictions.

    Methods:
        update_state(y_true, y_pred, sample_weight=None): Updates the state of the metric with new targets and predictions.
        result(): Computes and returns the metric value.
        reset_states(): Resets the metric state.

    """

    def __init__(self, threshold=0.5, name="accuracy", **kwargs):
        super(Accuracy, self).__init__(name=name, **kwargs)
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        """Updates the state of the metric with new targets and predictions.

        Args:
            y_true: The true target values.
            y_pred: The predicted target values.
            sample_weight: Optional sample weights.

        Returns:
            The updated state of the metric.

        """
        y_true = tf.cast(y_true, tf.bool)
        y_pred = tf.cast(y_pred > self.threshold, tf.bool)
        return super(Accuracy, self).update_state(y_true, y_pred, sample_weight)

    def result(self):
        """Computes and returns the metric value.

        Returns:
            The computed metric value.

        """
        return super(Accuracy, self).result()

    def reset_states(self):
        """Resets the metric state."""
        return super(Accuracy, self).reset_states()


class F1Score(tf.keras.metrics.Metric):
    """
    Custom metric to calculate the F1 score.

    Inherits from tf.keras.metrics.Metric class.

    Args:
        name (str): Name of the metric.

    Attributes:
        precision (tf.keras.metrics.Precision): Precision metric.
        recall (tf.keras.metrics.Recall): Recall metric.

    Methods:
        update_state(y_true, y_pred, sample_weight=None): Updates the state of the metric.
        reset_state(): Resets the state of the metric.
        result(): Computes and returns the F1 score.

    """

    def __init__(self, name="f1_score", **kwargs):
        super().__init__(name=name, **kwargs)
        self.precision = metrics.Precision()
        self.recall = metrics.Recall()

    def update_state(self, y_true, y_pred, sample_weight=None):
        """
        Updates the state of the metric.

        Args:
            y_true (tf.Tensor): True labels.
            y_pred (tf.Tensor): Predicted labels.
            sample_weight (tf.Tensor, optional): Optional weighting of individual samples.

        """
        y_true = tf.reshape(y_true, [-1])
        y_pred = tf.reshape(y_pred, [-1])
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)

    def reset_state(self):
        """
        Resets the state of the metric.

        """
        self.precision.reset_state()
        self.recall.reset_state()

    def result(self):
        """
        Computes and returns the F1 score.

        Returns:
            tf.Tensor: F1 score.

        """
        precision = self.precision.result()
        recall = self.recall.result()
        return 2 * (
            (precision * recall) / (precision + recall + tf.keras.backend.epsilon())
        )


class Precision(tf.keras.metrics.Precision):
    """Custom precision metric that calculates the precision of binary classification predictions.

    This metric extends the `tf.keras.metrics.Precision` class and adds a threshold parameter
    to determine the classification threshold for the predictions.

    Args:
        threshold (float): The classification threshold. Default is 0.5.
        name (str): Optional name for the metric. Default is 'precision'.
        **kwargs: Additional keyword arguments to be passed to the parent class.

    Attributes:
        threshold (float): The classification threshold used for predictions.

    Methods:
        update_state(y_true, y_pred, sample_weight=None): Updates the state of the metric with new targets and predictions.
        result(): Computes and returns the metric value.
        reset_states(): Resets the metric state.

    """

    def __init__(self, threshold=0.5, name="precision", **kwargs):
        super(Precision, self).__init__(name=name, **kwargs)
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        """Updates the state of the metric with new targets and predictions.

        Args:
            y_true: The true target values.
            y_pred: The predicted target values.
            sample_weight: Optional sample weights.

        Returns:
            The updated state of the metric.

        """
        y_true = tf.cast(y_true, tf.bool)
        y_pred = tf.cast(y_pred > self.threshold, tf.bool)
        return super(Precision, self).update_state(y_true, y_pred, sample_weight)

    def result(self):
        """Computes and returns the metric value.

        Returns:
            The computed metric value.

        """
        return super(Precision, self).result()

    def reset_states(self):
        """Resets the metric state."""
        return super(Precision, self).reset_states()


class Recall(tf.keras.metrics.Recall):
    """Custom recall metric that calculates the recall of binary classification predictions.

    This metric extends the `tf.keras.metrics.Recall` class and adds a threshold parameter
    to determine the classification threshold for the predictions.

    Args:
        threshold (float): The classification threshold. Default is 0.5.
        name (str): Optional name for the metric. Default is 'recall'.
        **kwargs: Additional keyword arguments to be passed to the parent class.

    Attributes:
        threshold (float): The classification threshold used for predictions.

    Methods:
        update_state(y_true, y_pred, sample_weight=None): Updates the state of the metric with new targets and predictions.
        result(): Computes and returns the metric value.
        reset_states(): Resets the metric state.

    """

    def __init__(self, threshold=0.5, name="recall", **kwargs):
        super(Recall, self).__init__(name=name, **kwargs)
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        """Updates the state of the metric with new targets and predictions.

        Args:
            y_true: The true target values.
            y_pred: The predicted target values.
            sample_weight: Optional sample weights.

        Returns:
            The updated state of the metric.

        """
        y_true = tf.cast(y_true, tf.bool)
        y_pred = tf.cast(y_pred > self.threshold, tf.bool)
        return super(Recall, self).update_state(y_true, y_pred, sample_weight)

    def result(self):
        """Computes and returns the metric value.

        Returns:
            The computed metric value.

        """
        return super(Recall, self).result()

    def reset_states(self):
        """Resets the metric state."""
        return super(Recall, self).reset_states()


class AUCROC(tf.keras.metrics.Metric):
    """
    Custom metric to calculate the AUC-ROC score.

    Inherits from tf.keras.metrics.Metric class.

    Args:
        name (str): Name of the metric.

    Attributes:
        auc (tf.keras.metrics.AUC): AUC metric.

    Methods:
        update_state(y_true, y_pred, sample_weight=None): Updates the state of the metric.
        reset_state(): Resets the state of the metric.
        result(): Computes and returns the AUC-ROC score.

    """

    def __init__(self, name="auc_roc", **kwargs):
        super().__init__(name=name, **kwargs)
        self.auc = AUC()

    def update_state(self, y_true, y_pred, sample_weight=None):
        """
        Updates the state of the metric.

        Args:
            y_true (tf.Tensor): True labels.
            y_pred (tf.Tensor): Predicted labels.
            sample_weight (tf.Tensor, optional): Optional weighting of individual samples.

        """
        self.auc.update_state(y_true, y_pred, sample_weight)

    def reset_state(self):
        """
        Resets the state of the metric.

        """
        self.auc.reset_state()

    def result(self):
        """
        Computes and returns the AUC-ROC score.

        Returns:
            tf.Tensor: AUC-ROC score.

        """
        return self.auc.result()


class MAE(tf.keras.metrics.MeanAbsoluteError):
    """Custom MAE metric that calculates the mean absolute error between the true and predicted values.

    This metric extends the `tf.keras.metrics.MeanAbsoluteError` class and adds a threshold parameter
    to determine the classification threshold for the predictions.

    Args:
        threshold (float): The classification threshold. Default is 0.5.
        name (str): Optional name for the metric. Default is 'mae'.
        **kwargs: Additional keyword arguments to be passed to the parent class.

    Attributes:
        threshold (float): The classification threshold used for predictions.

    Methods:
        update_state(y_true, y_pred, sample_weight=None): Updates the state of the metric with new targets and predictions.
        result(): Computes and returns the metric value.
        reset_states(): Resets the metric state.

    """

    def __init__(self, threshold=0.5, name="mae", **kwargs):
        super(MAE, self).__init__(name=name, **kwargs)
        self.threshold = threshold

    def update_state(self, y_true, y_pred, sample_weight=None):
        """Updates the state of the metric with new targets and predictions.

        Args:
            y_true: The true target values.
            y_pred: The predicted target values.
            sample_weight: Optional sample weights.

        Returns:
            The updated state of the metric.

        """
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        return super(MAE, self).update_state(y_true, y_pred, sample_weight)

    def result(self):
        """Computes and returns the metric value.

        Returns:
            The computed metric value.

        """
        return super(MAE, self).result()

    def reset_states(self):
        """Resets the metric state."""
        return super(MAE, self).reset_states()
    
    
def root_mean_squared_error(y_true, y_pred):
    return tf.sqrt(tf.reduce_mean(tf.square(y_pred - y_true)))

def r_squared(y_true, y_pred):
    residual = tf.reduce_sum(tf.square(y_true - y_pred))
    total = tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true)))
    r2 = 1 - residual / (total + tf.keras.backend.epsilon())
    return r2

# Custom "accuracy" for regression
def regression_accuracy(y_true, y_pred, threshold=0.1):
    correct_predictions = tf.reduce_sum(tf.cast(tf.abs(y_pred - y_true) < threshold, tf.float32))
    total_predictions = tf.cast(tf.size(y_true), tf.float32)
    accuracy = correct_predictions / total_predictions
    return accuracy

# Custom "precision" for regression
def regression_precision(y_true, y_pred):
    mean_pred = tf.reduce_mean(y_pred)
    precision = 1 - (tf.reduce_mean(tf.abs(y_pred - mean_pred)) / (tf.reduce_max(y_pred) - tf.reduce_min(y_pred) + tf.keras.backend.epsilon()))
    return precision
