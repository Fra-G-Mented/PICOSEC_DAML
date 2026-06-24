import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model


def build_model(n_crop: int, l2_reg: float, dropout_1: float, dropout_2: float, gauss_noise: float, spatial_dropout: float) -> Model:
    
    # Architettura con CNN che usa waveform + ampiezza come input

    waveform_input = tf.keras.Input(shape=(n_crop, 1), name='waveform_input')

    #x = layers.GaussianNoise(stddev=gauss_noise)(waveform_input)
    x = waveform_input

    #Blocco CNN 1D
    x = layers.Conv1D(16, kernel_size=6, strides=1, padding='same',
                      use_bias=False, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.SpatialDropout1D(spatial_dropout)(x) 

    #Blocco CNN 1D
    x = layers.Conv1D(32, kernel_size=6, strides=1, padding='same',
                      use_bias=False, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.SpatialDropout1D(spatial_dropout)(x) 

    #Flatten per non perdere le infromazioni temporali
    feature_vector = layers.Flatten()(x) # shape(3200, )
    feature_vector = layers.Dropout(dropout_2)(feature_vector)

    # Uso l'ampiezza per dargli un aiuto a imparare il timewalk
    amp_input = tf.keras.Input(shape=(1,), name='amp_input')

    # metto insieme flatten e ampiezza
    merged = layers.Concatenate()([feature_vector, amp_input])  # shape (3201,)

    h = layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     kernel_initializer='he_normal')(merged)
    h = layers.Dropout(dropout_1)(h)

    output = layers.Dense(1, activation='linear', name='correction_output')(h)

    model = Model(inputs=[waveform_input, amp_input], outputs=output)
    model.summary()
    return model
