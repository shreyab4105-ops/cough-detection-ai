
let audioContext = null;
let processor = null;
let input = null;
let audioSamples = [];
let audioBlob = null;
let myChart = null;
let mediaStream = null;
let playbackUrl = null;

const TARGET_SAMPLE_RATE = 22050;

// ==========================================
// START / STOP RECORDING
// ==========================================

async function toggleRecording() {
    const btn = document.getElementById('record-btn');
    const status = document.getElementById('status');

    if (!audioContext) {
        try {
            audioSamples = [];
            audioBlob = null;

            mediaStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    echoCancellation: false,
                    noiseSuppression: false,
                    autoGainControl: false
                }
            });

            audioContext = new (window.AudioContext ||
                window.webkitAudioContext)();

            await audioContext.resume();

            console.log("Microphone rate:", audioContext.sampleRate);

            input = audioContext.createMediaStreamSource(mediaStream);

            processor = audioContext.createScriptProcessor(4096, 1, 1);

            processor.onaudioprocess = function(event) {
                const samples = event.inputBuffer.getChannelData(0);
                audioSamples.push(new Float32Array(samples));
            };

            input.connect(processor);
            processor.connect(audioContext.destination);

            btn.classList.add('recording');
            btn.classList.replace('btn-danger', 'btn-warning');
            btn.innerHTML = '<span>Stop Recording</span>';

            status.innerText = "Recording... Please cough clearly.";

        } catch (error) {
            console.error(error);
            status.innerText = "Microphone error: " + error.message;

            if (mediaStream) {
                mediaStream.getTracks().forEach(track => track.stop());
                mediaStream = null;
            }

            if (audioContext) {
                await audioContext.close();
                audioContext = null;
            }
        }

    } else {
        await stopAndEncode();

        btn.classList.remove('recording');
        btn.classList.replace('btn-warning', 'btn-danger');
        btn.innerHTML = '<span>Record Live Cough</span>';
    }
}

// ==========================================
// RESAMPLE AUDIO
// ==========================================

function resampleAudio(samples, originalRate, targetRate) {
    if (originalRate === targetRate) return samples;

    const newLength = Math.round(
        samples.length * targetRate / originalRate
    );

    const result = new Float32Array(newLength);
    const ratio = originalRate / targetRate;

    for (let i = 0; i < newLength; i++) {
        const position = i * ratio;
        const index = Math.floor(position);
        const fraction = position - index;

        const sample1 = samples[index] || 0;
        const sample2 = samples[index + 1] || 0;

        result[i] = sample1 +
            (sample2 - sample1) * fraction;
    }

    return result;
}

// ==========================================
// STOP RECORDING AND CREATE WAV
// ==========================================

async function stopAndEncode() {
    if (!audioContext) return;

    const originalRate = audioContext.sampleRate;

    if (processor) {
        processor.onaudioprocess = null;
        processor.disconnect();
        processor = null;
    }

    if (input) {
        input.disconnect();
        input = null;
    }

    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }

    const totalLength = audioSamples.reduce(
        (sum, chunk) => sum + chunk.length, 0
    );

    if (totalLength === 0) {
        document.getElementById('status').innerText =
            "No audio recorded. Try again.";

        await audioContext.close();
        audioContext = null;
        return;
    }

    const combined = new Float32Array(totalLength);
    let offset = 0;

    for (const chunk of audioSamples) {
        combined.set(chunk, offset);
        offset += chunk.length;
    }

    const result = resampleAudio(
        combined,
        originalRate,
        TARGET_SAMPLE_RATE
    );

    console.log("Recorded duration:", result.length / TARGET_SAMPLE_RATE);
    console.log("Final sample rate:", TARGET_SAMPLE_RATE);

    audioBlob = encodeWAV(result, TARGET_SAMPLE_RATE);

    displayAudio(audioBlob);

    document.getElementById('analyze-btn')
        .classList.remove('d-none');

    document.getElementById('status').innerText =
        "Recording completed. Ready for analysis.";

    await audioContext.close();
    audioContext = null;
}

// ==========================================
// DISPLAY AUDIO
// ==========================================

function displayAudio(blob) {
    if (playbackUrl) {
        URL.revokeObjectURL(playbackUrl);
    }

    playbackUrl = URL.createObjectURL(blob);

    const player = document.getElementById('audio-playback');
    player.src = playbackUrl;
    player.classList.remove('d-none');
}

// ==========================================
// WAV ENCODING
// ==========================================

function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);

    floatTo16BitPCM(view, 44, samples);

    return new Blob([buffer], { type: 'audio/wav' });
}

function floatTo16BitPCM(view, offset, samples) {
    for (let i = 0; i < samples.length; i++, offset += 2) {
        const s = Math.max(-1, Math.min(1, samples[i]));

        view.setInt16(
            offset,
            s < 0 ? s * 0x8000 : s * 0x7FFF,
            true
        );
    }
}

function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
    }
}

// ==========================================
// UPLOAD AUDIO FILE
// ==========================================

function loadFile(event) {
    const file = event.target.files[0];

    if (!file) return;

    audioBlob = file;

    displayAudio(file);

    document.getElementById('analyze-btn')
        .classList.remove('d-none');

    document.getElementById('status').innerText =
        "File selected: " + file.name;
}

// ==========================================
// SEND AUDIO TO FLASK
// ==========================================

async function analyzeAudio() {
    if (!audioBlob) {
        alert("Please record or upload audio first.");
        return;
    }

    const loading = document.getElementById('loading-overlay');
    const status = document.getElementById('status');

    loading.classList.remove('d-none');

    const formData = new FormData();
    formData.append('audio', audioBlob, 'upload.wav');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.error || response.statusText);
        }

        console.log("Prediction result:", data);

        showResult(data);

        status.innerText = "Analysis completed.";

    } catch (error) {
        console.error("Analysis error:", error);

        status.innerText = "Error: " + error.message;
        alert("Analysis failed: " + error.message);

    } finally {
        loading.classList.add('d-none');
    }
}

// ==========================================
// DISPLAY RESULT
// ==========================================

function showResult(data) {
    document.getElementById('result-section')
        .classList.remove('d-none');

    document.getElementById('prediction-label').innerText =
        data.label;

    if (data.probabilities) {
        updateChart(data.probabilities);
    }

    document.getElementById('result-section')
        .scrollIntoView({ behavior: 'smooth' });
}

// ==========================================
// CONFIDENCE CHART
// ==========================================

function updateChart(probs) {
    const labels = Object.keys(probs);

    // Flask currently returns percentages (0–100).
    const values = Object.values(probs).map(Number);

    const ctx = document.getElementById('analysis-chart')
        .getContext('2d');

    if (myChart) {
        myChart.destroy();
    }

    myChart = new Chart(ctx, {
        type: 'bar',

        data: {
            labels: labels,

            datasets: [{
                label: 'Confidence (%)',
                data: values,
                backgroundColor: [
                    '#6366f199',
                    '#10b98199',
                    '#f43f5e99',
                    '#f59e0b99',
                    '#8b5cf699',
                    '#94a3b899'
                ],
                borderWidth: 1
            }]
        },

        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}
