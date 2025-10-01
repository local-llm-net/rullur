//! Audio Encoder Operations (CPU implementation)

use ndarray::{Array2, Array3, Array4, ArrayView3, s};
use rullur_core::{Result, RullurError};
use std::f32::consts::PI;

/// Mel-Spectrogram: Convert waveform to mel-spectrogram
///
/// # Arguments
/// * `waveform` - Input audio [batch, channels, samples]
/// * `sample_rate` - Sample rate (e.g., 16000)
/// * `n_fft` - FFT size (e.g., 400)
/// * `hop_length` - Hop length between frames (e.g., 160)
/// * `n_mels` - Number of mel filterbanks (e.g., 80)
///
/// # Returns
/// Mel-spectrogram [batch, n_mels, time_frames]
pub fn mel_spectrogram(
    waveform: ArrayView3<f32>,
    sample_rate: usize,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
) -> Result<Array3<f32>> {
    let (batch, channels, samples) = waveform.dim();

    if samples < n_fft {
        return Err(RullurError::InvalidRequest(format!(
            "Waveform too short: {} samples < n_fft {}",
            samples, n_fft
        )));
    }

    // Calculate number of time frames
    let n_frames = (samples - n_fft) / hop_length + 1;

    // Output: [batch, n_mels, n_frames]
    // For multi-channel, we'll average across channels
    let mut output = Array3::zeros((batch, n_mels, n_frames));

    // Generate mel filterbank
    let mel_filters = create_mel_filterbank(n_fft, n_mels, sample_rate);

    for b in 0..batch {
        // Average across channels
        let mut mono = vec![0.0; samples];
        for s in 0..samples {
            let mut sum = 0.0;
            for c in 0..channels {
                sum += waveform[[b, c, s]];
            }
            mono[s] = sum / channels as f32;
        }

        // Process each frame
        for frame_idx in 0..n_frames {
            let start = frame_idx * hop_length;
            let end = start + n_fft;

            // Extract frame
            let frame = &mono[start..end];

            // Apply Hann window
            let windowed: Vec<f32> = frame
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    let window = 0.5 * (1.0 - ((2.0 * PI * i as f32) / (n_fft - 1) as f32).cos());
                    x * window
                })
                .collect();

            // Compute magnitude spectrum via DFT (simplified)
            // In practice, use FFT library
            let mut magnitude = vec![0.0; n_fft / 2 + 1];
            for k in 0..=n_fft / 2 {
                let mut real = 0.0;
                let mut imag = 0.0;

                for (n, &x) in windowed.iter().enumerate() {
                    let angle = -2.0 * PI * k as f32 * n as f32 / n_fft as f32;
                    real += x * angle.cos();
                    imag += x * angle.sin();
                }

                magnitude[k] = (real * real + imag * imag).sqrt();
            }

            // Apply mel filterbank
            for m in 0..n_mels {
                let mut mel_energy = 0.0;
                for (k, &mag) in magnitude.iter().enumerate() {
                    mel_energy += mag * mel_filters[[m, k]];
                }

                // Convert to log scale (with small epsilon to avoid log(0))
                output[[b, m, frame_idx]] = (mel_energy + 1e-10).ln();
            }
        }
    }

    Ok(output)
}

/// Create mel filterbank
fn create_mel_filterbank(n_fft: usize, n_mels: usize, sample_rate: usize) -> Array2<f32> {
    let n_freqs = n_fft / 2 + 1;

    // Convert Hz to Mel and back
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(sample_rate as f32 / 2.0);

    // Create mel points
    let mel_points: Vec<f32> = (0..=n_mels + 1)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32)
        .collect();

    // Convert mel points to Hz
    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz(m)).collect();

    // Convert Hz to FFT bin
    let bin_points: Vec<f32> = hz_points
        .iter()
        .map(|&hz| hz * n_fft as f32 / sample_rate as f32)
        .collect();

    // Create triangular filters
    let mut filterbank = Array2::zeros((n_mels, n_freqs));

    for m in 0..n_mels {
        let left = bin_points[m];
        let center = bin_points[m + 1];
        let right = bin_points[m + 2];

        for k in 0..n_freqs {
            let freq = k as f32;

            if freq >= left && freq <= center {
                filterbank[[m, k]] = (freq - left) / (center - left);
            } else if freq > center && freq <= right {
                filterbank[[m, k]] = (right - freq) / (right - center);
            }
        }
    }

    filterbank
}

/// Convert Hz to Mel scale
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// Convert Mel to Hz scale
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// 1D Convolution (for audio processing)
///
/// # Arguments
/// * `input` - Input tensor [batch, in_channels, length]
/// * `weight` - Conv weights [out_channels, in_channels, kernel_size]
/// * `bias` - Optional bias [out_channels]
/// * `stride` - Stride
/// * `padding` - Padding
///
/// # Returns
/// Output tensor [batch, out_channels, out_length]
pub fn conv1d(
    input: ArrayView3<f32>,
    weight: ArrayView3<f32>,
    bias: Option<&[f32]>,
    stride: usize,
    padding: usize,
) -> Result<Array3<f32>> {
    let (batch, in_channels, length_in) = input.dim();
    let (out_channels, weight_in_channels, kernel_size) = weight.dim();

    if in_channels != weight_in_channels {
        return Err(RullurError::InvalidRequest(format!(
            "Input channels {} doesn't match weight channels {}",
            in_channels, weight_in_channels
        )));
    }

    if let Some(b) = bias {
        if b.len() != out_channels {
            return Err(RullurError::InvalidRequest(format!(
                "Bias length {} doesn't match out_channels {}",
                b.len(),
                out_channels
            )));
        }
    }

    // Calculate output length
    let length_out = (length_in + 2 * padding - kernel_size) / stride + 1;

    let mut output = Array3::zeros((batch, out_channels, length_out));

    // Pad input if needed
    let padded_input = if padding > 0 {
        let mut padded = Array3::zeros((batch, in_channels, length_in + 2 * padding));

        for b in 0..batch {
            for c in 0..in_channels {
                for l in 0..length_in {
                    padded[[b, c, l + padding]] = input[[b, c, l]];
                }
            }
        }
        padded
    } else {
        input.to_owned()
    };

    // Perform convolution
    for b in 0..batch {
        for oc in 0..out_channels {
            for ol in 0..length_out {
                let mut sum = 0.0;

                // Convolve over input channels and kernel
                for ic in 0..in_channels {
                    for k in 0..kernel_size {
                        let l_idx = ol * stride + k;
                        sum += padded_input[[b, ic, l_idx]] * weight[[oc, ic, k]];
                    }
                }

                // Add bias if present
                if let Some(b_arr) = bias {
                    sum += b_arr[oc];
                }

                output[[b, oc, ol]] = sum;
            }
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn test_hz_mel_conversion() {
        let hz = 1000.0;
        let mel = hz_to_mel(hz);
        let hz_back = mel_to_hz(mel);

        assert!((hz - hz_back).abs() < 1e-3);
    }

    #[test]
    fn test_mel_spectrogram_shape() {
        let batch = 2;
        let channels = 1;
        let samples = 16000; // 1 second at 16kHz
        let sample_rate = 16000;
        let n_fft = 400;
        let hop_length = 160;
        let n_mels = 80;

        let waveform = Array3::zeros((batch, channels, samples));

        let spec = mel_spectrogram(
            waveform.view(),
            sample_rate,
            n_fft,
            hop_length,
            n_mels,
        )
        .unwrap();

        let n_frames = (samples - n_fft) / hop_length + 1;
        assert_eq!(spec.shape(), &[batch, n_mels, n_frames]);
    }

    #[test]
    fn test_mel_spectrogram_too_short() {
        let waveform = Array3::zeros((1, 1, 100)); // Too short
        let result = mel_spectrogram(waveform.view(), 16000, 400, 160, 80);

        assert!(result.is_err());
    }

    #[test]
    fn test_conv1d_shape() {
        let batch = 2;
        let in_channels = 64;
        let out_channels = 128;
        let length_in = 100;
        let kernel_size = 3;

        let input = Array3::zeros((batch, in_channels, length_in));
        let weight = Array3::zeros((out_channels, in_channels, kernel_size));

        let output = conv1d(input.view(), weight.view(), None, 1, 0).unwrap();

        let length_out = length_in - kernel_size + 1;
        assert_eq!(output.shape(), &[batch, out_channels, length_out]);
    }

    #[test]
    fn test_conv1d_with_padding() {
        let batch = 1;
        let in_channels = 1;
        let out_channels = 1;
        let length_in = 10;

        let input = Array3::from_shape_fn((batch, in_channels, length_in), |(_, _, l)| {
            l as f32
        });

        let weight = Array3::ones((out_channels, in_channels, 3));

        let output = conv1d(input.view(), weight.view(), None, 1, 1).unwrap();

        // With padding=1, output should have same length as input
        assert_eq!(output.shape(), &[batch, out_channels, length_in]);
    }
}
