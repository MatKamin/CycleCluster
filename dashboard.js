const API_URL = "http://localhost:5001";

let clusterData = {};
let userCounts = {};

// Simulator State
let isRecording = false;
let simInterval = null;
let tripData = [];
let secondsElapsed = 0;
let activeAction = null;
let currentSimSpeed = 0.0;
const BASE_ACCEL_RATE = 4.0;
const BRAKE_RATE = 8.0;
let simStartTimeObj = null;

document.addEventListener("DOMContentLoaded", () => {
    checkHealth();
    fetchStats();
    document.getElementById("simTime").value = new Date().toISOString().slice(0, 16);
    document.getElementById("btnRetrain").addEventListener("click", triggerRetrain);
    document.getElementById("speedRange").addEventListener("input", (e) => {
        document.getElementById("speedVal").innerText = e.target.value;
    });
    initLiveChart();
});

async function checkHealth() {
    try {
        const res = await fetch(`${API_URL}/health`);
        if (res.ok) {
            document.getElementById("apiStatus").className = "badge bg-success me-3";
            document.getElementById("apiStatus").innerText = "API Connected";
        }
    } catch (e) { }
}

async function fetchStats() {
    try {
        const res = await fetch(`${API_URL}/stats`);
        const data = await res.json();
        clusterData = { rawData: data.rawData };
        userCounts = data.userCounts;
        updateStatsUI();
        renderBarChart();
        renderAdvancedGraph();
    } catch (e) { }
}

async function triggerRetrain() {
    try { await fetch(`${API_URL}/retrain`, { method: 'POST' }); alert("Retraining started."); } catch (e) { }
}

function startSimulation() {
    isRecording = true;
    tripData = [];
    secondsElapsed = 0;
    currentSimSpeed = 0.0;
    simStartTimeObj = new Date(document.getElementById("simTime").value);
    document.getElementById("btnStartSim").disabled = true;
    document.getElementById("btnStopSim").disabled = false;
    document.getElementById("recordingIndicator").classList.add("led-on");
    simInterval = setInterval(recordWaypoint, 1000);
}

async function stopSimulation() {
    isRecording = false;
    clearInterval(simInterval);
    document.getElementById("btnStartSim").disabled = false;
    document.getElementById("btnStopSim").disabled = true;
    document.getElementById("recordingIndicator").classList.remove("led-on");

    const payload = {
        userId: "sim-user-" + Date.now().toString().slice(-4),
        trips: [{
            tripId: "sim_trip_01",
            startTime: simStartTimeObj.toISOString(),
            waypoints: tripData
        }]
    };

    document.getElementById("jsonRequestOutput").innerText = JSON.stringify(payload, null, 2);
    const res = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });
    const json = await res.json();
    document.getElementById("jsonResponseOutput").innerText = JSON.stringify(json, null, 2);

    // UI Update
    const primary = json.primaryProfile;
    const conf = (json.primaryProfileConfidence * 100).toFixed(1);
    let color = "text-primary";
    if (primary.includes("Commuter")) color = "text-success";
    if (primary.includes("Sport")) color = "text-danger";
    if (primary.includes("E-Bike")) color = "text-info";

    document.getElementById("aiResult").innerHTML = `
        <h5 class="text-muted">Identified Persona</h5>
        <h2 class="${color}">${primary}</h2>
        <h4>Confidence: ${conf}%</h4>
    `;
}

function recordWaypoint() {
    secondsElapsed++;
    document.getElementById("simTimer").innerText = secondsElapsed;

    let targetSpeed = parseInt(document.getElementById("speedRange").value);
    const isEbike = document.getElementById("ebikeMode").checked;
    if (activeAction === 'stop') targetSpeed = 0;

    let appliedAccel = BASE_ACCEL_RATE;
    if (!isEbike) appliedAccel = BASE_ACCEL_RATE * (0.5 + Math.random() * 0.7);

    const diff = targetSpeed - currentSimSpeed;
    if (Math.abs(diff) < 1.0) currentSimSpeed = targetSpeed;
    else if (diff > 0) currentSimSpeed += Math.min(diff, appliedAccel);
    else currentSimSpeed += Math.max(diff, -BRAKE_RATE);

    let finalSpeed = currentSimSpeed;
    let accZ = 1.0;
    let gyroX = 0.03, gyroY = 0.03, gyroZ = 0.03;

    if (activeAction === 'cobble') {
        accZ = 1.0 + (Math.random() * 0.8);
    } else if (activeAction === 'corner') {
        gyroX = 2.0 + (Math.random() * 1.5);
        finalSpeed = finalSpeed * 0.9;
    }

    if (finalSpeed > 0) {
        let variance = isEbike ? ((Math.random() * 1.0) - 0.5) : ((Math.random() * 18.0) - 9.0);
        finalSpeed += variance;
        if (finalSpeed < 0) finalSpeed = 0;
    }

    const wp = {
        timestamp: new Date(simStartTimeObj.getTime() + secondsElapsed * 1000).toISOString(),
        gpsSpeedKmh: parseFloat(finalSpeed.toFixed(1)),
        accelerometerZ: parseFloat(accZ.toFixed(2)),
        gyroX: parseFloat(gyroX.toFixed(2)),
        gyroY: parseFloat(gyroY.toFixed(2)),
        gyroZ: parseFloat(gyroZ.toFixed(2))
    };
    tripData.push(wp);

    Plotly.extendTraces('liveChart', { y: [[wp.gpsSpeedKmh], [wp.accelerometerZ]] }, [0, 1]);
}

function renderAdvancedGraph() {
    if (!clusterData.rawData || clusterData.rawData.length === 0) return;

    // UPDATE HTML INSTRUCTIONS
    const subtitle = document.querySelector("#stats-pane .text-muted");
    if (subtitle) {
        subtitle.innerText = "Select axis ranges to filter | Drag axis labels to reorder";
    }

    // 1. Prepare Colors & Legend
    const uniquePersonas = [...new Set(clusterData.rawData.map(d => d.primary_profile))].sort();
    const colorMap = {};
    uniquePersonas.forEach((p, i) => colorMap[p] = i);

    const personaTickVals = uniquePersonas.map((_, i) => i);
    const personaTickText = uniquePersonas;

    // --- HELPER: GET DYNAMIC MAX ---
    // Calculates the max value in the dataset for a given key, adds 10% buffer
    const getMax = (key, defaultMax = 1) => {
        const maxVal = Math.max(...clusterData.rawData.map(d => d[key] || 0));
        return Math.max(defaultMax, maxVal * 1.1);
    };

    // 2. Define ALL Dimensions with DYNAMIC SCALING
    const dimensions = [
        {
            label: 'Persona Filter',
            values: clusterData.rawData.map(d => colorMap[d.primary_profile]),
            tickvals: personaTickVals,
            ticktext: personaTickText,
            range: [0, uniquePersonas.length - 1]
        },
        {
            label: 'Avg Speed',
            values: clusterData.rawData.map(d => d.avg_speed),
            range: [0, getMax('avg_speed', 30)]
        },
        {
            label: 'Max Speed',
            values: clusterData.rawData.map(d => d.max_speed),
            range: [0, getMax('max_speed', 50)]
        },
        {
            label: 'Speed Var',
            values: clusterData.rawData.map(d => d.std_speed_var),
            range: [0, getMax('std_speed_var', 10)]
        },
        {
            label: 'Vibration',
            values: clusterData.rawData.map(d => d.vibration_index),
            range: [0, getMax('vibration_index', 2)]
        },
        {
            label: 'Gyro Intensity',
            values: clusterData.rawData.map(d => d.cornering_intensity),
            range: [0, getMax('cornering_intensity', 2)]
        },
        {
            label: 'Stop %',
            values: clusterData.rawData.map(d => d.stop_ratio),
            range: [0, getMax('stop_ratio', 0.5)]
        },
        {
            label: 'Weekend %',
            values: clusterData.rawData.map(d => d.weekend_ratio),
            range: [0, getMax('weekend_ratio', 1)]
        },
        {
            label: 'Night %',
            values: clusterData.rawData.map(d => d.night_ride_ratio),
            range: [0, getMax('night_ride_ratio', 1)]
        },
        {
            label: 'Peak Hour %',
            values: clusterData.rawData.map(d => d.peak_hour_ratio),
            range: [0, getMax('peak_hour_ratio', 1)]
        }
    ];

    const trace = {
        type: 'parcoords',
        line: {
            color: clusterData.rawData.map(d => colorMap[d.primary_profile]),
            colorscale: 'Jet',
            showscale: true,
            colorbar: {
                title: 'Persona ID',
                tickvals: personaTickVals,
                ticktext: personaTickText,
                ticklen: 10
            },
            width: 1.5,
            opacity: 0.5
        },
        dimensions: dimensions
    };

    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        margin: { l: 80, r: 80, b: 20, t: 80 },
        title: { text: 'Multidimensional Cluster DNA', font: { color: '#333', size: 20 } },
        font: { family: 'Segoe UI', size: 11, color: '#555' }
    };

    const config = {
        responsive: true,
        scrollZoom: true,
        displayModeBar: true
    };

    Plotly.newPlot('mainGraph', [trace], layout, config);
}

function updateStatsUI() {
    const total = Object.values(userCounts).reduce((a, b) => a + b, 0);
    document.getElementById("totalUsers").innerText = total;
    document.getElementById("activeClusters").innerText = Object.keys(userCounts).length;
}

function renderBarChart() {
    const sorted = Object.keys(userCounts).map(k => ({ k, v: userCounts[k] })).sort((a, b) => b.v - a.v);
    Plotly.newPlot('barChart', [{
        x: sorted.map(d => d.v), y: sorted.map(d => d.k),
        type: 'bar', orientation: 'h', marker: { color: '#0d6efd', opacity: 0.7 }
    }], { margin: { t: 10, b: 20, l: 140, r: 10 }, yaxis: { automargin: true } });
}

function initLiveChart() {
    Plotly.newPlot('liveChart', [
        { y: [], type: 'line', name: 'Speed', line: { color: '#0d6efd' } },
        { y: [], type: 'line', name: 'Vib (Z)', line: { color: '#ffc107' }, yaxis: 'y2' }
    ], { margin: { t: 20, b: 30, l: 30, r: 30 }, yaxis: { range: [0, 60] }, yaxis2: { overlaying: 'y', side: 'right', range: [0, 4] } });
}

function setAction(act) { activeAction = act; }
function clearAction() { activeAction = null; }