from tensorflow import keras
from tensorflow import math
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# Generate Standalone SNN Architecture
class SNN:
    def __init__(self, max_modes=10000, use_phase_shift=True, optimizer='adam', learning_rate=1e-4, verbose=2, time_scalling=1e6):
        # Error Handling
        if not isinstance(learning_rate, (float, int)) or learning_rate <= 0:
            raise ValueError('learning_rate must be a positive float.')
        supported_opt = {'sgd':keras.optimizers.SGD(learning_rate=learning_rate),
                         'rmsprop':keras.optimizers.RMSprop(learning_rate=learning_rate),
                         'adam':keras.optimizers.Adam(learning_rate=learning_rate),
                         'adamw':keras.optimizers.AdamW(learning_rate=learning_rate),
                         'adagrad':keras.optimizers.Adagrad(learning_rate=learning_rate),
                         'adadelta':keras.optimizers.Adadelta(learning_rate=learning_rate),
                         'adamax':keras.optimizers.Adamax(learning_rate=learning_rate),
                         'nadam':keras.optimizers.Nadam(learning_rate=learning_rate),
                         'ftrl':keras.optimizers.Ftrl(learning_rate=learning_rate)}
        
        if not isinstance(max_modes, int) or max_modes <= 0:
            raise ValueError('max_modes must be a positive integer.')
        if not isinstance(time_scalling, (float, int)) or time_scalling <= 0:
            raise ValueError('time_scalling must be a positive float or integer.')
        if not isinstance(use_phase_shift, bool):
            raise ValueError('use_phase_shift must be a boolean.')
        if not isinstance(optimizer, str):
            raise ValueError('optimizer must be a string.')
        if not isinstance(verbose, int) or verbose not in [0,1,2]:
            raise ValueError('verbose must be a positive integer with values 0, 1, or 2.')
        optimizer = optimizer.strip().lower()
        if optimizer not in supported_opt:
            raise ValueError(f'Unsupported optimizer. Supported optimizers are: {list(supported_opt.keys())}')
        
        # Building Model
        model = keras.Sequential([
            keras.layers.Dense(max_modes, activation=math.sin, input_shape=(1,), use_bias=use_phase_shift),
            keras.layers.Dense(1, use_bias=False)
        ])
        model.compile(
            optimizer=supported_opt[optimizer],
            loss='mse',
            metrics=['mae']
        )
        if verbose > 0:
            print('SNN model is built successfully.')
        if verbose == 1:
            model.summary()
        
        self.model = model
        self.max_modes = max_modes
        self.use_phase_shift = use_phase_shift
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.supported_opt = supported_opt
        self.is_trained = False
        self.time_scalling = time_scalling

    def fit_signal(self, t, y, epochs=256):
        # Error Handling
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError('Epochs must be a positive integer.')

        # Fit to signal
        t_ms = np.asarray(t, dtype=np.float32)*self.time_scalling # Signal time scalling
        y = np.asarray(y, dtype=np.float32)
        if len(t_ms) != len(y):
            raise ValueError(f'Array length of time and signal are not same. Got {len(t_ms)} and {len(y)}')
        if y.ndim > 2:
            raise ValueError(
                'y must be a 1D or 2D array.'
            )
        history = self.model.fit(t_ms.reshape(-1,1), y, epochs=epochs, verbose=self.verbose)
        self.is_trained = True
        return history

    def save_model(self, save_path=None):
        if not self.is_trained:
            raise ValueError('Model has not been trained yet. Call fit_signal() or load_SNN_model() first.')
        if save_path is None:
            path = 'SNNmodel.h5'
        else:
            if not isinstance(save_path, str):
                raise ValueError('save_path must be a string.')
            path = save_path
        self.model.save(path)
        if self.verbose > 0:
            print(f'Model is saved successfully to path: {path}')

    def return_spectrum(self, positive_freqs_only=True, abs_amplitudes=True, show_spectrum=False, save_spectrum=None):
        # Error Handling
        if not isinstance(positive_freqs_only, bool):
            raise ValueError('positive_freqs_only must be a boolean.')
        if not isinstance(abs_amplitudes, bool):
            raise ValueError('abs_amplitudes must be a boolean.')
        if not isinstance(show_spectrum, bool):
            raise ValueError('plot_spectrum must be a boolean.')
        if not self.is_trained:
            raise ValueError('Model has not been trained yet. Call fit_signal() or load_SNN_model() first.')
        
        # Extracting Spectrum
        if self.use_phase_shift:
            weights, biases = self.model.layers[0].get_weights()
            amplitudes = self.model.layers[1].get_weights()[0]
            weights_flat = ((weights[0])*self.time_scalling)/(2*np.pi) # Convert to Hz
            df_freq = pd.DataFrame({'Frequencies': weights_flat,'Phase shift': biases,'Amplitudes': amplitudes.flatten()})
            df_freq.index = [f'Frequency_{i}' for i in range(len(biases))]
        else:
            weights = self.model.layers[0].get_weights()[0]
            amplitudes = self.model.layers[1].get_weights()[0]

            weights_flat = ((weights.flatten())*self.time_scalling)/(2*np.pi) # convert to Hz

            df_freq = pd.DataFrame({
                'Frequencies': weights_flat,
                'Amplitudes': amplitudes.flatten()
            })

            df_freq.index = [
                f'Frequency_{i}'
                for i in range(len(weights_flat))
            ]
        
        if positive_freqs_only:
            if(self.verbose > 0):
                print('Keeping the positive frequencies...')
            df_freq = (df_freq[df_freq['Frequencies'] >= 0].reset_index(drop=True))  
        
        if abs_amplitudes:
            if(self.verbose > 0):
                print('Taking the absolute value of all amplitudes...')
            df_freq['Amplitudes'] = (df_freq['Amplitudes'].abs())

        # Plot spectrum if needed
        if show_spectrum or save_spectrum is not None:
            dominant = df_freq.loc[df_freq["Amplitudes"].idxmax()]
            dominant_freq = dominant["Frequencies"]
            plt.figure(figsize=(10, 5))
            plt.scatter(
                df_freq['Frequencies'].values,
                df_freq['Amplitudes'].values,
                s=3
            )
            plt.title(f'Frequency Spectrum Plot (Dominant Frequency: {dominant_freq:.2f} Hz)')
            plt.xlabel('Frequencies (Hz)')
            plt.ylabel('Amplitudes')
            plt.grid(True)
            plt.tight_layout()
            if save_spectrum is not None:
                if not isinstance(save_spectrum, str):
                    raise ValueError('save_spectrum must be a string.')
                plt.savefig(
                    save_spectrum,
                    dpi=300,
                    bbox_inches='tight'
                )
            if show_spectrum:
                plt.show()
            plt.close()

        df_freq = df_freq.sort_values(by='Frequencies')
        return df_freq
    
    def load_SNN_model(self, model_path):
        # Error Handling
        if not isinstance(model_path, str):
            raise ValueError('model_path must be a string.')
        try:
            if not os.path.isfile(model_path):
                raise ValueError("Model file not found.")
        except Exception as exc:
            raise ValueError(f'Error accessing model file: {exc}')
        
        # Load SNN Model
        self.model = keras.models.load_model(model_path, compile=False, custom_objects={'sin':math.sin})
        self.model.compile(optimizer=self.supported_opt[self.optimizer], loss='mse', metrics=['mae'])
        self.is_trained = True
    
    def reconstruct_signal(self, duration=5.0, sample_rate=44100):
        # Error Handling
        if not isinstance(duration, (float, int)) or duration <= 0:
            raise ValueError('duration must be a positive integer or positive float.')
        if not isinstance(sample_rate, (float, int)) or sample_rate <= 0:
            raise ValueError('sample_rate must be a positive integer or positive float.')
        if not self.is_trained:
            raise ValueError('Model has not been trained yet. Call fit_signal() or load_SNN_model() first.')
        
        # Reconstruct Signal
        t = np.linspace(0, duration, int((duration * sample_rate) + 1))
        t_ms = np.asarray(t, dtype=np.float32)*self.time_scalling # Signal time scalling
        y_pred = self.model.predict(t_ms.reshape(-1,1), verbose=self.verbose)
        df_signal = pd.DataFrame({'Time':t, 'Signal':y_pred.flatten()})
        return df_signal
    
    def signal_value(self, time=[[1.0]]):
        # Error Handling
        if not self.is_trained:
            raise ValueError('Model has not been trained yet. Call fit_signal() or load_SNN_model() first.')
        
        # Return Signal Value
        t_ms = np.asarray(time, dtype=np.float32)*self.time_scalling # Signal time scalling
        y_pred = self.model.predict(t_ms.reshape(-1,1), verbose=self.verbose)
        return y_pred

    
# Signal Preprocessing Before fit_signal() Method
def zeroing_baseline(y):
    y = np.asarray(y, dtype=np.float32)
    baseline = np.mean(y)
    y_prep = y - baseline
    return y_prep