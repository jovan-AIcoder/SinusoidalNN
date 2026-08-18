from tensorflow import keras
from tensorflow import math
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# Generate Standalone SNN Architecture
class SNN:
    def __init__(self, max_modes=10000, use_phase_shift=True, optimizer='adam', learning_rate=1e-4, verbose=2, time_scaling=1e6):
        """ Generate a SNN model.
        Args:
            max_modes (int): number of frequency modes.
            use_phase_shift (bool): if this is set to `False`, all phase shifts are set to zero.
            optimizer (str): the optimizer for SNN model when fitting.
            learning_rate (float or int): the learning rate of the model when fitting. 
            verbose (int): if the value is 0, the terminal is clean; if the value is 1, all informations will be printed on terminal; if the value is 2, the summarized information is printed on terminal.
            time_scaling (float or int): adjust the time scale of the signal for better training.
        """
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
        if not isinstance(time_scaling, (float, int)) or time_scaling <= 0:
            raise ValueError('time_scaling must be a positive float or integer.')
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
        self.time_scaling = time_scaling

    def fit_signal(self, t, y, epochs=256):
        """Train the SNN model on a signal.

        Args:
            t (array): the time array of the signal.
            y (array): the signal values.
            epochs (int): the total step of training.

        Returns:
            Training history (you can get the dataframe by using history.history)
        """
        # Error Handling
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError('Epochs must be a positive integer.')

        # Fit to signal
        t_ms = np.asarray(t, dtype=np.float32)*self.time_scaling # Signal time scaling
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
        """Save the SNN model.

        Args: 
            save_path (str or None): the saving path of the model. If this is filled with `None`, the model will be saved at your Python script location and will be saved as SNNmodel.h5
        """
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
        """Returns the SNN frequency spectrum.

        Args:
            positive_freqs_only (bool): if the value is `True`, all negative values of frequency will not be included.
            abs_amplitudes (bool): if the value is `True`, all negative values of amplitude will be positive-valued.
            show_spectrum (bool): if the value is `True`, the spectrum plot figure will be shown.
            save_spectrum (str or None): if the value is not `None` and is filled by a desired path, the spectrum will be saved at that path.
        
        Returns:
            A dataframe which contains frequency spectrum of a SNN model.
        """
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
            weights_flat = ((weights[0])*self.time_scaling)/(2*np.pi) # Convert to Hz
            df_freq = pd.DataFrame({'Frequencies': weights_flat,'Phase shift': biases,'Amplitudes': amplitudes.flatten()})
            df_freq.index = [f'Frequency_{i}' for i in range(len(biases))]
        else:
            weights = self.model.layers[0].get_weights()[0]
            amplitudes = self.model.layers[1].get_weights()[0]

            weights_flat = ((weights.flatten())*self.time_scaling)/(2*np.pi) # convert to Hz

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
        """Load a SNN model.

        Args:
            model_path (str): the model file path on your computer.
        """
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
    
    def reconstruct_signal(self, start_time=0.0, duration=5.0, sample_rate=44100):
        """Reconstruct a trained signal.

        Args: 
            start_time (float or int): the starting point of signal reconstruction.
            duration (float or int): the duration of signal reconstruction.
            sample_rate (float or int): the sampling rate of the signal.

        Returns:
            A dataframe which contains reconstructed signal. 
        """
        # Error Handling
        if not isinstance(duration, (float, int)) or duration <= 0:
            raise ValueError('duration must be a positive integer or positive float.')
        if not isinstance(sample_rate, (float, int)) or sample_rate <= 0:
            raise ValueError('sample_rate must be a positive integer or positive float.')
        if not self.is_trained:
            raise ValueError('Model has not been trained yet. Call fit_signal() or load_SNN_model() first.')
        if not isinstance(start_time, (float, int)):
            raise ValueError('start_time must be a float or integer.')
        
        # Reconstruct Signal
        t = np.linspace(start_time, start_time + duration, int((duration * sample_rate) + 1))
        t_ms = np.asarray(t, dtype=np.float32)*self.time_scaling # Signal time scaling
        y_pred = self.model.predict(t_ms.reshape(-1,1), verbose=self.verbose)
        df_signal = pd.DataFrame({'Time':t, 'Signal':y_pred.flatten()})
        return df_signal
    
    def signal_value(self, time=[[1.0]]):
        """Obtain signal values corresponding on given time array.
        Args:
            time (array): array which contains time values.
        
        Returns:
            A corresponding signal value array.
        """
        # Error Handling
        if not self.is_trained:
            raise ValueError('Model has not been trained yet. Call fit_signal() or load_SNN_model() first.')
        
        # Return Signal Value
        t_ms = np.asarray(time, dtype=np.float32)*self.time_scaling # Signal time scaling
        y_pred = self.model.predict(t_ms.reshape(-1,1), verbose=self.verbose)
        return y_pred

    
# Signal Preprocessing Before fit_signal() Method
def zeroing_baseline(y):
    """Remove the DC component of a signal (put this before training a SNN model if your signal has DC component).

    Args:
        y (array): the signal values.
    
    Returns:
        A signal value array with no DC component.
    """
    y = np.asarray(y, dtype=np.float32)
    baseline = np.mean(y)
    y_prep = y - baseline
    return y_prep