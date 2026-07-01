from sinusoidalnn import SNN
from sinusoidalnn import zeroing_baseline
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# Load Signal
# ==========================================

print("Loading signal...")

df = pd.read_csv("examples/signal_original.csv")

t = df["Time"]
y = df["Signal"]
y = zeroing_baseline(y) # Zeroing Baseline

# ==========================================
# Build Model
# ==========================================

print("Building SNN model...")

snn = SNN(
    max_modes=10000,
    optimizer="adam",
    learning_rate=1e-5,
    verbose=1
)

# ==========================================
# Train Model
# ==========================================

print("Training model...")

snn.fit_signal(
    t,
    y,
    epochs=256
)

# ==========================================
# Save Model
# ==========================================

print("Saving model...")

snn.save_model("examples/model_demo.h5")

# ==========================================
# Extract Spectrum
# ==========================================

print("Extracting spectrum...")

spectrum = snn.return_spectrum(
    positive_freqs_only=True,
    abs_amplitudes=True
)

spectrum.to_csv(
    "examples/spectrum.csv",
    index=False
)

# ==========================================
# Plot Spectrum
# ==========================================

print("Plotting spectrum...")

plt.figure(figsize=(10, 5))

plt.stem(
    spectrum["Frequencies"],
    spectrum["Amplitudes"]
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("SinusoidalNN Example Spectrum")

plt.tight_layout()

plt.savefig(
    "examples/spectrum.png",
    dpi=300
)

plt.close()

# ==========================================
# Reconstruct Signal
# ==========================================

print("Reconstructing signal...")

duration = float(t.max())

sample_rate = int(
    round(
        1.0 / (t.iloc[1] - t.iloc[0])
    )
)

reconstructed = snn.reconstruct_signal(
    duration=duration,
    sample_rate=sample_rate
)

reconstructed.to_csv(
    "examples/signal_reconstructed.csv",
    index=False
)

# Signal Visualization
plt.figure(figsize=(10,5))

plt.plot(t, y, label="Original")

plt.plot(
    reconstructed["Time"],
    reconstructed["Signal"],
    label="Reconstructed"
)

plt.legend()

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

plt.tight_layout()

plt.savefig(
    "examples/signal_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# Done
# ==========================================

print("Done!")
print("Generated files:")
print("- model_demo.h5")
print("- spectrum.csv")
print("- spectrum.png")
print("- signal_reconstructed.csv")