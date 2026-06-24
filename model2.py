import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model


def build_model(n_features: int, l2_reg: float, dropout_1: float, dropout_2: float) -> Model:
    
    # Modello di MLP con le feature estratte
    
    feat_input = tf.keras.Input(shape=(n_features,), name='feature_input')

    h = layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     kernel_initializer='he_normal')(feat_input)
    h = layers.Dropout(dropout_1)(h)

    h = layers.Dense(32, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     kernel_initializer='he_normal')(h)
    h = layers.Dropout(dropout_2)(h)

    output = layers.Dense(1, activation='linear', name='correction_output')(h)

    model = Model(inputs=feat_input, outputs=output)
    model.summary()
    return model
