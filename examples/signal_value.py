from sinusoidalnn import SNN
from sinusoidalnn import zeroing_baseline
# ==========================================
# Load Model
# ==========================================

print("Loading SNN model...")

snn = SNN()
snn.load_SNN_model('examples/model_demo.h5')

# ==========================================
# Input Time and Predict Signal Value
# ==========================================
time = float(input('Input Signal Time (s): '))
signal = snn.signal_value([[time]])
print(f'Signal Value at t = {time} s: {signal}')