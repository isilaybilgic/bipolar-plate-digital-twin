// Mathematical Models
const t_exponent = 2.0;

let chartInstance = null;
let currentMode = 'electrical'; // 'electrical' or 'thermal'

function estimateThreshold(aspectRatio) {
    // Küresel dolgular (Aspect=1) için perkolasyon Python'da 0.3046 (30.46%) olarak sabitlendi (Makale ile senkron)
    let V_c = 0.3046 / Math.sqrt(aspectRatio);
    if(V_c < 0.05) V_c = 0.05;
    return V_c;
}

function calculateElectConductivity(v, v_c, sigm_f, sigm_m) {
    // Simmons mathematically derived quantum tunneling leakage limit (Makale: 1.72 x 10^-8 S/cm)
    let SIMMONS_LIMIT = 1.72e-8; 

    if (v <= v_c) {
        // Kuantum tünelleme rampası (Log-Linear) - Python modeliyle %100 eşlendi
        let log_sm = Math.log10(sigm_m);
        let log_target = Math.log10(SIMMONS_LIMIT); // Sıçrama öncesi tam sızıntı
        let log_sig = log_sm + (v / v_c) * (log_target - log_sm);
        return Math.pow(10, log_sig);
    } else {
        // Gerçek Sürekli Ağ (Infinite Cluster) Power Law
        let term = (v - v_c) / (1.0 - v_c);
        if(term < 1e-10) term = 1e-10;
        return (sigm_f * Math.pow(term, t_exponent)) + SIMMONS_LIMIT;
    }
}

function calculateThermalConductivity(v, k_f, k_m, aspect_ratio) {
    // Agari Modeli ve Faz Tersinimi Asimptotu (Python ile senkronize Sigmoid C2 Katsayısı)
    let C1 = 1.0; 
    let V_c = estimateThreshold(aspect_ratio);
    
    // C2 mathematically defined as a sigmoidal phase transition anchored at V_c
    let C2_dynamic = 0.5 + 0.5 * (1.0 / (1.0 + Math.exp(-15.0 * (v - V_c))));
    
    let log_km = Math.log10(C1 * k_m);
    let log_kf = Math.log10(k_f);
    
    let log_ke = v * C2_dynamic * log_kf + (1 - v) * log_km;
    return Math.pow(10, log_ke);
}

function updateSimulation() {
    // Read DOM elements
    const sigm_m_input = document.getElementById('sigm_m');
    const sigm_f_input = document.getElementById('sigm_f');
    const aspect_r = parseFloat(document.getElementById('aspect_ratio').value);
    const v_max = parseFloat(document.getElementById('v_max').value) / 100.0;

    const p_sigm_m = parseFloat(sigm_m_input.value);
    const p_sigm_f = parseFloat(sigm_f_input.value);

    let mat_val, fil_val;
    if(currentMode === 'electrical') {
        mat_val = Math.pow(10, p_sigm_m);
        fil_val = Math.pow(10, p_sigm_f);
        document.getElementById('val_sigm_m').textContent = `1e${p_sigm_m}`;
        document.getElementById('val_sigm_f').textContent = `10^${p_sigm_f}`;
    } else {
        mat_val = p_sigm_m;
        fil_val = p_sigm_f;
        document.getElementById('val_sigm_m').textContent = `${p_sigm_m.toFixed(2)}`;
        document.getElementById('val_sigm_f').textContent = `${p_sigm_f.toFixed(0)}`;
    }

    document.getElementById('val_aspect').textContent = aspect_r;
    document.getElementById('val_v_max').textContent = document.getElementById('v_max').value;
    
    const v_c = estimateThreshold(aspect_r);
    
    if(currentMode === 'electrical') {
        document.getElementById('calc_vc').textContent = `${(v_c * 100).toFixed(2)} %`;
        document.getElementById('box_title').innerHTML = 'Calculated Threshold (V<sub>c</sub>)';
        document.getElementById('box_desc').textContent = 'Lower threshold = better continuous network formation, critical for >100 S/cm DOE targets.';
    } else {
        document.getElementById('calc_vc').textContent = 'Agari Model';
        document.getElementById('box_title').textContent = 'Thermal Transfer Logic';
        document.getElementById('box_desc').textContent = 'Heat does not jump like electrons. Kapitza thermal resistance dominates the composite.';
    }

    // Generate Array
    let labels = [];
    let dataPts = [];

    const steps = 40;
    for (let i = 0; i <= steps; i++) {
        let v = (i / steps) * v_max;
        labels.push((v * 100).toFixed(1));
        
        let cond;
        if(currentMode === 'electrical') {
            cond = calculateElectConductivity(v, v_c, fil_val, mat_val);
            if(cond <= 1e-14) cond = 1e-14;
        } else {
            cond = calculateThermalConductivity(v, fil_val, mat_val, aspect_r);
        }
        dataPts.push(cond);
    }

    renderChart(labels, dataPts);
}

function renderChart(labels, dataPts) {
    const ctx = document.getElementById('percolationChart').getContext('2d');
    
    if (chartInstance) {
        chartInstance.destroy();
    }

    let yAxisType = currentMode === 'electrical' ? 'logarithmic' : 'linear';
    let labelText = currentMode === 'electrical' ? 'Effective Electrical Conductivity (S/cm)' : 'Effective Thermal Conductivity (W/mK)';
    let yAxisText = currentMode === 'electrical' ? 'Conductivity (S/cm)' : 'Conductivity (W/mK)';
    let pointColor = currentMode === 'electrical' ? '#58a6ff' : '#ff7b72';
    let bgColor = currentMode === 'electrical' ? 'rgba(88, 166, 255, 0.1)' : 'rgba(255, 123, 114, 0.1)';

    chartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: labelText,
                data: dataPts,
                borderColor: pointColor,
                backgroundColor: bgColor,
                borderWidth: 3,
                pointRadius: 0,
                pointHoverRadius: 6,
                fill: true,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'Volume Fraction V (%)',
                        color: '#8b949e'
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#8b949e' }
                },
                y: {
                    type: yAxisType,
                    title: {
                        display: true,
                        text: yAxisText,
                        color: '#8b949e'
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { 
                        color: '#8b949e',
                        callback: function(value, index, ticks) {
                            if (currentMode === 'electrical') {
                                if (value === 0) return "0";
                                return value.toExponential(1); 
                            } else {
                                return value.toFixed(1);
                            }
                        }
                    }
                }
            },
            plugins: {
                legend: { labels: { color: '#e6edf3' } }
            }
        }
    });
}

// Mode Toggle Handlers
document.getElementById('btn_elec').addEventListener('click', () => {
    currentMode = 'electrical';
    document.getElementById('btn_elec').classList.add('active');
    document.getElementById('btn_therm').classList.remove('active');
    
    let u = document.querySelectorAll('.unit');
    u[0].textContent = 'S/cm'; u[1].textContent = 'S/cm';
    
    const slider1 = document.getElementById('sigm_m');
    slider1.min = -14; slider1.max = -8; slider1.step = 1; slider1.value = -12;
    
    const slider2 = document.getElementById('sigm_f');
    slider2.min = 0; slider2.max = 5; slider2.step = 0.5; slider2.value = 3;

    updateSimulation();
});

document.getElementById('btn_therm').addEventListener('click', () => {
    currentMode = 'thermal';
    document.getElementById('btn_therm').classList.add('active');
    document.getElementById('btn_elec').classList.remove('active');
    
    let u = document.querySelectorAll('.unit');
    u[0].textContent = 'W/mK'; u[1].textContent = 'W/mK';
    
    const slider1 = document.getElementById('sigm_m');
    slider1.min = 0.1; slider1.max = 0.5; slider1.step = 0.05; slider1.value = 0.25;
    
    const slider2 = document.getElementById('sigm_f');
    slider2.min = 50; slider2.max = 3000; slider2.step = 50; slider2.value = 300;

    updateSimulation();
});

// Attach Event Listeners
document.querySelectorAll('input').forEach(el => {
    el.addEventListener('input', updateSimulation);
});

// Init
window.addEventListener('DOMContentLoaded', updateSimulation);
