from tensorflow.keras.models import Model
import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Dropout,
    UpSampling2D,
    Concatenate,
    BatchNormalization,
    Activation,
    Multiply,
    Add,
    Conv2DTranspose,
    concatenate
)

class UNet:
    
    """
    UNet class represents the U-Net model for image segmentation.

    Args:
        pretrained_weights (str): Path to the pretrained weights file (default: None).
        input_shape (tuple): Shape of the input images (default: (256, 256, 1)).
        num_classes (int): Number of output classes (default: 1).
        depth (int): Depth of the U-Net model (default: 4).
        init_filters (int): Number of initial filters (default: 64).
        kernel_size (int): Size of the convolutional kernel (default: 3).
        pool_size (int): Size of the max pooling kernel (default: 2).
        dropout (float): Dropout rate (default: 0.5).
        batchnorm (bool): Whether to use batch normalization (default: False).
        activation (str): Activation function to use (default: 'relu').
        padding (str): Padding mode for convolutions (default: 'same').
        kernel_initializer (str): Initializer for the convolutional kernel (default: 'he_normal').
        kernel_regularizer (str): Regularizer for the convolutional kernel (default: None).
        use_bias (bool): Whether to use bias in convolutions (default: True).
        final_activation (str): Activation function for the output layer (default: 'sigmoid').

    Attributes:
        pretrained_weights (str): Path to the pretrained weights file.
        input_shape (tuple): Shape of the input images.
        num_classes (int): Number of output classes.
        depth (int): Depth of the U-Net model.
        init_filters (int): Number of initial filters.
        kernel_size (int): Size of the convolutional kernel.
        pool_size (int): Size of the max pooling kernel.
        dropout (float): Dropout rate.
        batchnorm (bool): Whether to use batch normalization.
        activation (str): Activation function to use.
        padding (str): Padding mode for convolutions.
        kernel_initializer (str): Initializer for the convolutional kernel.
        kernel_regularizer (str): Regularizer for the convolutional kernel.
        use_bias (bool): Whether to use bias in convolutions.
        final_activation (str): Activation function for the output layer.
        model (tf.keras.Model): The U-Net model.

    Methods:
        build_model(): Builds the U-Net model.

    """

    def __init__(
        self,
        pretrained_weights=None,
        input_shape=(256, 256, 1),
        num_classes=1,
        depth=4,
        init_filters=64,
        kernel_size=3,
        pool_size=2,
        dropout=0.5,
        batchnorm=False,
        activation="relu",
        padding="same",
        kernel_initializer="he_normal",
        kernel_regularizer=None,
        use_bias=True,
        final_activation="sigmoid",
    ):
        self.pretrained_weights = pretrained_weights
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.depth = depth
        self.init_filters = init_filters
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.dropout = dropout
        self.batchnorm = batchnorm
        self.activation = activation
        self.padding = padding
        self.kernel_initializer = kernel_initializer
        self.kernel_regularizer = kernel_regularizer
        self.use_bias = use_bias
        self.final_activation = final_activation
        self.model = self.build_model()

    def build_model(self):
        """
        Builds the U-Net model based on the specified configuration.

        Returns:
            tf.keras.Model: The U-Net model.

        """
        input_shape = self.input_shape
        num_classes = self.num_classes
        depth = self.depth
        init_filters = self.init_filters
        kernel_size = self.kernel_size
        pool_size = self.pool_size
        dropout = self.dropout
        batchnorm = self.batchnorm
        activation = self.activation
        padding = self.padding
        kernel_initializer = self.kernel_initializer
        kernel_regularizer = self.kernel_regularizer
        use_bias = self.use_bias
        final_activation = self.final_activation
        pretrained_weights = self.pretrained_weights

        inputs = tf.keras.Input(input_shape)
        # inputs = Input(input_shape)
        conv_layers = []
        upconv_layers = []
        pool_layers = []
        dropout_layers = []

        # downsampling

        for i in range(depth):
            if i == 0:
                conv = Conv2D(
                    init_filters,
                    kernel_size,
                    activation=activation,
                    padding=padding,
                    kernel_initializer=kernel_initializer,
                    kernel_regularizer=kernel_regularizer,
                    use_bias=use_bias,
                )(inputs)
            else:
                conv = Conv2D(
                    init_filters * (2**i),
                    kernel_size,
                    activation=activation,
                    padding=padding,
                    kernel_initializer=kernel_initializer,
                    kernel_regularizer=kernel_regularizer,
                    use_bias=use_bias,
                )(pool_layers[-1])

            if batchnorm:
                conv = BatchNormalization()(conv)

            conv = Conv2D(
                init_filters * (2**i),
                kernel_size,
                activation=activation,
                padding=padding,
                kernel_initializer=kernel_initializer,
                kernel_regularizer=kernel_regularizer,
                use_bias=use_bias,
            )(conv)

            if batchnorm:
                conv = BatchNormalization()(conv)

            conv_layers.append(conv)

            if i < depth - 1:
                pool = MaxPooling2D(pool_size=pool_size)(conv)
                pool_layers.append(pool)

        # upsampling

        for i in range(depth - 2, -1, -1):
            if i == depth - 2:
                upconv = Conv2DTranspose(
                    init_filters * (2 ** (i + 1)),
                    kernel_size,
                    strides=pool_size,
                    activation=activation,
                    padding=padding,
                    kernel_initializer=kernel_initializer,
                    kernel_regularizer=kernel_regularizer,
                    use_bias=use_bias,
                )(conv_layers[-1])
            else:
                upconv = Conv2DTranspose(
                    init_filters * (2 ** (i + 1)),
                    kernel_size,
                    strides=pool_size,
                    activation=activation,
                    padding=padding,
                    kernel_initializer=kernel_initializer,
                    kernel_regularizer=kernel_regularizer,
                    use_bias=use_bias,
                )(dropout_layers[-1])

            if batchnorm:
                upconv = BatchNormalization()(upconv)

            upconv = concatenate([upconv, conv_layers[i]], axis=3)
            upconv = Conv2D(
                init_filters * (2**i),
                kernel_size,
                activation=activation,
                padding=padding,
                kernel_initializer=kernel_initializer,
                kernel_regularizer=kernel_regularizer,
                use_bias=use_bias,
            )(upconv)

            if batchnorm:
                upconv = BatchNormalization()(upconv)

            upconv = Conv2D(
                init_filters * (2**i),
                kernel_size,
                activation=activation,
                padding=padding,
                kernel_initializer=kernel_initializer,
                kernel_regularizer=kernel_regularizer,
                use_bias=use_bias,
            )(upconv)

            if batchnorm:
                upconv = BatchNormalization()(upconv)

            if i > 0:
                dropout_layer = Dropout(dropout)(upconv)
                dropout_layers.append(dropout_layer)

            upconv_layers.append(upconv)

        # output layer

        outputs = Conv2D(num_classes, 1, activation=final_activation)(upconv_layers[-1])

        model = Model(inputs=inputs, outputs=outputs)

        if pretrained_weights:
            model.load_weights(pretrained_weights)

        return model

    