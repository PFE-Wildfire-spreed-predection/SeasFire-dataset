import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import  Dense, Conv2D, MaxPooling2D, Flatten, Reshape, TimeDistributed, GRU
from tensorflow.keras.optimizers import Adam

class CNNLSTMModel:
    def __init__(self, input_shape, output_shape, 
                 num_lstm_layers=1, lstm_units=128, 
                 num_cnn_layers=3, cnn_filters=[32, 64, 128, 256, 512], 
                 cnn_kernel_size=3, pool_size=2, learning_rate=0.001):
        
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.num_lstm_layers = num_lstm_layers
        self.lstm_units = lstm_units
        self.num_cnn_layers = num_cnn_layers
        self.cnn_filters = cnn_filters
        self.cnn_kernel_size = cnn_kernel_size
        self.pool_size = pool_size
        self.learning_rate = learning_rate
        
        self.model = self.build_model()
    
    def build_model(self, hp=None):
        model = Sequential()
        
        # CNN layers for processing spatial features
        model.add(Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=self.input_shape))
        for i in range(self.num_cnn_layers - 1):
            model.add(Conv2D(self.cnn_filters[i], (self.cnn_kernel_size, self.cnn_kernel_size), 
                        activation='relu', padding='same'))
            model.add(MaxPooling2D((self.pool_size, self.pool_size), padding='same'))
        model.add(TimeDistributed(Flatten()))
        
        # LSTM layers for processing temporal features
        model.add(GRU(units=self.lstm_units, return_sequences=True))
        for _ in range(self.num_lstm_layers - 1):
            model.add(GRU(units=self.lstm_units, return_sequences=True))
        model.add(GRU(units=self.lstm_units))
        
        # Output layer
        model.add(Dense(self.output_shape[0] * self.output_shape[1], activation='relu'))
        model.add(Reshape(self.output_shape))
        
        # Compile the model
        model.compile(
            loss='binary_crossentropy', 
            optimizer=Adam(learning_rate=self.learning_rate), 
            metrics=['mse', 'accuracy', Precision(), Recall(), MeanIoU(num_classes=2)]
        )
        
        return model
    
    def compile_model(self, learning_rate=0.001):
        self.model.compile(
            loss='binary_crossentropy',
            optimizer=Adam(learning_rate=learning_rate),
            metrics=['mse', 'accuracy', Precision(), Recall(), MeanIoU(num_classes=2)]
        )
    
    def fit_model(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=16):
        self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size
        )

