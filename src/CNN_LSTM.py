import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, GlobalAveragePooling2D, Reshape, LSTM, Dense, BatchNormalization
from src.metrics import Accuracy, F1Score, Precision, Recall, MAE, Accuracy, AUC

class CNNLSTMModel:
    def __init__(self, hp):
        self.hp = hp
        self.model = self.build_model()

    def build_model(self):
        model = Sequential()
        
        # Convolutional layers with Batch Normalization
        model.add(Conv2D(self.hp.Int('conv_1_filters', min_value=32, max_value=128, step=32), 
                         (3, 3), activation='relu', input_shape=(128, 128, 19)))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))
        
        model.add(Conv2D(self.hp.Int('conv_2_filters', min_value=64, max_value=256, step=32), 
                         (3, 3), activation='relu'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))
        
        # Additional convolutional layers with Batch Normalization
        for i in range(self.hp.Int('num_conv_layers', min_value=1, max_value=3)):
            model.add(Conv2D(self.hp.Int(f'conv_{i+3}_filters', min_value=64, max_value=256, step=32), 
                             (3, 3), activation='relu'))
            model.add(BatchNormalization())
            model.add(MaxPooling2D((2, 2)))
        
        model.add(GlobalAveragePooling2D())
        model.add(Reshape((1, -1)))
        
        # LSTM layer
        model.add(LSTM(self.hp.Int('lstm_units_1', min_value=32, max_value=256, step=32), return_sequences=False))
        model.add(Dropout(self.hp.Float('lstm_dropout', min_value=0.2, max_value=0.5, step=0.1)))
        
        # Dense layers
        model.add(Dense(self.hp.Int('dense_units_1', min_value=32, max_value=256, step=32), activation='relu'))
        model.add(Dropout(self.hp.Float('dense_dropout', min_value=0.2, max_value=0.5, step=0.1)))
        
        model.add(Dense(128 * 128, activation='sigmoid'))
        model.add(Reshape((128, 128, 1)))
        
        # Compile the model
        model.compile(optimizer=tf.keras.optimizers.Adam(self.hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])),
                      loss='binary_crossentropy',
                      metrics=['accuracy','mae', Precision(), Recall(), F1Score()])

        return model

    def get_model(self):
        return self.model