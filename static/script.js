
let audioContext = null;
let processor = null;
let input = null;
let audioSamples = [];
let audioBlob = null;
let myChart = null;
let mediaStream = null;

// Target sample rate used during model training
const TARGET_SAMPLE_RATE = 22050;


// ==========================================
// START / STOP MICROPHONE RECORDING
// ==========================================

async function toggleRecording() {
    const btn = document.getElementById('record-btn');
    const status = document.getElementById('status');

    if (btn.innerText.includes('Record')) {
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

            audioContext = new (
                window.AudioContext || window.webkitAudioContext
            )();

            if (audioContext.state === 'suspended') {
                await audioContext.resume();
            }

            console.log(
                "Actual microphone sample rate:",
                audioContext.sampleRate
            );

            input = audioContext.createMediaStreamSource(mediaStream);

            processor = audioContext.createScriptProcessor(
                4096, 1, 1
            );

            processor.onaudioprocess = function (event) {
                const channelData =
                    event.inputBuffer.getChannelData(0);

                audioSamples.push(
                    new Float32Array(channelData)
                );
            };

            input.connect(processor);
            processor.connect(audioContext.destination);

            btn.classList.add('recording');
            btn.classList.replace('btn-danger', 'btn-warning');
            btn.innerHTML = '<span>Stop Analysis</span>';

            status.innerText =
                "Listening... maintain consistent distance.";

        } catch (err) {
            console.error("Microphone error:", err);

            status.innerText =
                "Microphone error: " + err.message;

            if (mediaStream) {
                mediaStream.getTracks().forEach(
                    track => track.stop()
                );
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
// RESAMPLE AUDIO TO 22050 Hz
// ==========================================

function resampleAudio(samples, originalRate, targetRate) {

    if (originalRate === targetRate) {
        return samples;
    }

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

        result[i] =
            sample1 + (sample2 - sample1) * fraction;
    }

    return result;
}


// ==========================================
// STOP RECORDING AND CREATE WAV
// ==========================================

async function stopAndEncode() {

    if (!audioContext) {
        console.error("Audio context not available.");
        return;
    }

    const originalRate = audioContext.sampleRate;

    // Disconnect audio processor
    if (processor) {
        processor.onaudioprocess = null;
        processor.disconnect();
        processor = null;
    }

    if (input) {
        input.disconnect();
        input = null;
    }

    // Stop microphone
    if (mediaStream) {
        mediaStream.getTracks().forEach(
            track => track.stop()
        );
        mediaStream = null;
    }

    // Combine all recorded audio chunks
    const totalLength = audioSamples.reduce(
        (sum, chunk) => sum + chunk.length, 0
    );

    if (totalLength === 0) {
        document.getElementById('status').innerText =
            "No audio recorded. Please try again.";

        await audioContext.close();
        audioContext = null;
        return;
    }

    let result = new Float32Array(totalLength);

    let offset = 0;

    for (const chunk of audioSamples) {
        result.set(chunk, offset);
        offset += chunk.length;
    }

    // Resample to 22050 Hz
    result = resampleAudio(
        result,
        originalRate,
        TARGET_SAMPLE_RATE
    );

    // Audio information
    console.log("Original sample rate:", originalRate);
    console.log("Final sample rate:", TARGET_SAMPLE_RATE);
    console.log("Recording duration:", result.length / TARGET_SAMPLE_RATE);
    console.log("Audio samples:", result.length);

    // Create WAV file
    audioBlob = encodeWAV(
        result,
        TARGET_SAMPLE_RATE
    );

    const audioUrl = URL.createObjectURL(audioBlob);

    const audioPlayback =
        document.getElementById('audio-playback');

    audioPlayback.src = audioUrl;
    audioPlayback.classList.remove('d-none');

    document.getElementById('analyze-btn')
        .classList.remove('d-none');

    document.getElementById('status').innerText =
        "Recording finished. Analysis ready.";

    await audioContext.close();
    audioContext = null;
}


// ==========================================
// ENCODE AUDIO AS WAV
// ==========================================

function encodeWAV(samples, sampleRate) {

    const buffer = new ArrayBuffer(
        44 + samples.length * 2
    );

    const view = new DataView(buffer);

    writeString(view, 0, 'RIFF');

    view.setUint32(
        4,
        36 + samples.length * 2,
        true
    );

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

    view.setUint32(
        40,
        samples.length * 2,
        true
    );

    floatTo16BitPCM(view, 44, samples);

    return new Blob(
        [view],
        { type: 'audio/wav' }
    );
}


// ==========================================
// FLOAT TO 16-BIT PCM
// ==========================================

function floatTo16BitPCM(output, offset, input) {

    for (let i = 0; i < input.length; i++, offset += 2) {

        let s = Math.max(-1, Math.min(1, input[i]));

        output.setInt16(
            offset,
            s < 0 ? s * 0x8000 : s * 0x7FFF,
            true
        );
    }
}


// ==========================================
// WRITE WAV HEADER
// ==========================================

function writeString(view, offset, string) {

    for (let i = 0; i < string.length; i++) {
        view.setUint8(
            offset + i,
            string.charCodeAt(i)
        );
    }
}


// ==========================================
// UPLOAD AUDIO FILE
// ==========================================

function loadFile(event) {

    const file = event.target.files[0];

    if (file) {

        audioBlob = file;

        const audioUrl = URL.createObjectURL(file);

        const audioPlayback =
            document.getElementById('audio-playback');

        audioPlayback.src = audioUrl;
        audioPlayback.classList.remove('d-none');

        document.getElementById('analyze-btn')
            .classList.remove('d-none');

        document.getElementById('status').innerText =
            "File uploaded: " + file.name;
    }
}


// ==========================================
// SEND AUDIO TO FLASK
// ==========================================

async function analyzeAudio() {

    if (!audioBlob) {
        alert("Please record or upload audio first.");
        return;
    }

    document.getElementById('loading-overlay')
        .classList.remove('d-none');

    const formData = new FormData();

    formData.append(
        'audio',
        audioBlob,
        'upload.wav'
    );

    try {

        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(
                `Server responded with ${response.status}`
            );
        }

        const data = await response.json();

        if (data.error) {
            alert("Analysis failed: " + data.error);
        } else {
            console.log("Prediction result:", data);
            showResult(data);
        }

    } catch (err) {

        console.error("Analysis error:", err);

        alert(
            "Server error occurred. Details: " + err.message
        );

    } finally {

        document.getElementById('loading-overlay')
            .classList.add('d-none');
    }
}


// ==========================================
// DISPLAY PREDICTION
// ==========================================

function showResult(data) {

    document.getElementById('result-section')
        .classList.remove('d-none');

    const labelEl =
        document.getElementById('prediction-label');

    labelEl.innerText = data.label;

    labelEl.style.transform = "scale(0.5)";

    setTimeout(() => {

        labelEl.style.transition =
            "transform 0.5s cubic-bezier(0.175, 0.885, 0.32, 1.275)";

        labelEl.style.transform = "scale(1)";

    }, 50);

    if (data.probabilities) {
        updateChart(data.probabilities);
    }

    document.getElementById('result-section')
        .scrollIntoView({ behavior: 'smooth' });
}


// ==========================================
// DISPLAY PROBABILITY CHART
// ==========================================

function updateChart(probs) {

    const labels = Object.keys(probs);

    const values = Object.values(probs).map(
        value => value * 100
    );

    const ctx = document
        .getElementById('analysis-chart')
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

                borderColor: [
                    '#6366f1',
                    '#10b981',
                    '#f43f5e',
                    '#f59e0b',
                    '#8b5cf6',
                    '#94a3b8'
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
