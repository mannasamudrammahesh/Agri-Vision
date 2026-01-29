const API_URL = 'http://localhost:5000';

// DOM Elements
const uploadBox = document.getElementById('uploadBox');
const imageInput = document.getElementById('imageInput');
const previewSection = document.getElementById('previewSection');
const previewImage = document.getElementById('previewImage');
const changeImageBtn = document.getElementById('changeImageBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const btnText = document.getElementById('btnText');
const btnLoader = document.getElementById('btnLoader');
const resultsSection = document.getElementById('resultsSection');

let selectedFile = null;

// Upload box click
uploadBox.addEventListener('click', () => {
    imageInput.click();
});

// File input change
imageInput.addEventListener('change', (e) => {
    handleFileSelect(e.target.files[0]);
});

// Drag and drop
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('dragover');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    handleFileSelect(e.dataTransfer.files[0]);
});

// Change image button
changeImageBtn.addEventListener('click', () => {
    imageInput.click();
});

// Analyze button
analyzeBtn.addEventListener('click', analyzeCrop);

function handleFileSelect(file) {
    if (!file || !file.type.startsWith('image/')) {
        alert('Please select a valid image file');
        return;
    }
    
    selectedFile = file;
    
    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadBox.style.display = 'none';
        previewSection.style.display = 'block';
        analyzeBtn.disabled = false;
        resultsSection.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

async function analyzeCrop() {
    if (!selectedFile) return;
    
    // Show loading state
    analyzeBtn.disabled = true;
    btnText.style.display = 'none';
    btnLoader.style.display = 'inline-block';
    
    try {
        // Prepare form data
        const formData = new FormData();
        formData.append('image', selectedFile);
        
        // Make API request
        const response = await fetch(`${API_URL}/analyze`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Analysis failed');
        }
        
        const data = await response.json();
        displayResults(data);
        
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to analyze image. Make sure the backend server is running on port 5000.');
    } finally {
        // Reset button state
        analyzeBtn.disabled = false;
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
    }
}

function displayResults(data) {
    // Show results section
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
    
    // Stage result
    document.getElementById('stageResult').textContent = data.stage;
    document.getElementById('stageConfidence').textContent = 
        `Confidence: ${data.stage_confidence}%`;
    
    // Health score
    document.getElementById('healthScore').textContent = 
        `${Math.round(data.health_score)}%`;
    document.getElementById('healthBarFill').style.width = 
        `${data.health_score}%`;
    
    // Status indicators
    const rippedBadge = document.getElementById('rippedStatus');
    rippedBadge.textContent = data.is_ripped ? 'Yes' : 'No';
    rippedBadge.className = `status-badge ${data.is_ripped ? 'yes' : 'no'}`;
    
    const anomalyBadge = document.getElementById('anomalyStatus');
    anomalyBadge.textContent = data.has_anomaly ? 'Yes' : 'No';
    anomalyBadge.className = `status-badge ${data.has_anomaly ? 'yes' : 'no'}`;
    
    document.getElementById('anomalyProb').textContent = 
        `${data.anomaly_probability}%`;
    
    // Probability bars
    displayProbabilityBars(data.all_stage_probabilities);
    
    // Grad-CAM
    if (data.gradcam_image) {
        const gradcamSection = document.getElementById('gradcamSection');
        const gradcamImage = document.getElementById('gradcamImage');
        gradcamImage.src = `data:image/jpeg;base64,${data.gradcam_image}`;
        gradcamSection.style.display = 'block';
    }
    
    // Recommendations
    displayRecommendations(data);
}

function displayProbabilityBars(probabilities) {
    const container = document.getElementById('probabilityBars');
    container.innerHTML = '';
    
    for (const [stage, probability] of Object.entries(probabilities)) {
        const barDiv = document.createElement('div');
        barDiv.className = 'probability-bar';
        
        barDiv.innerHTML = `
            <div class="probability-label">
                <span>${stage}</span>
                <span>${probability}%</span>
            </div>
            <div class="probability-fill-container">
                <div class="probability-fill" style="width: ${probability}%">
                    ${probability > 10 ? probability + '%' : ''}
                </div>
            </div>
        `;
        
        container.appendChild(barDiv);
    }
}

function displayRecommendations(data) {
    const recommendationText = document.getElementById('recommendationText');
    let recommendations = [];
    
    // Stage-based recommendations
    if (data.stage.includes('Phase 1')) {
        recommendations.push('🌱 Vegetative stage detected. Continue regular watering and fertilization.');
        recommendations.push('Monitor for early pest signs.');
    } else if (data.stage.includes('Phase 2')) {
        recommendations.push('🌸 Flowering stage detected. Ensure adequate pollination conditions.');
        recommendations.push('Maintain consistent moisture levels.');
    } else if (data.stage.includes('Phase 3')) {
        recommendations.push('💥 Bursting stage detected. Cotton bolls are opening.');
        recommendations.push('Prepare for harvest within 1-2 weeks.');
    } else if (data.stage.includes('Phase 4')) {
        recommendations.push('✅ Harvest ready! Cotton is at optimal maturity.');
        recommendations.push('Begin harvesting to maximize quality and yield.');
    }
    
    // Health-based recommendations
    if (data.health_score < 60) {
        recommendations.push('⚠️ Low health score detected. Inspect for diseases or nutrient deficiencies.');
    } else if (data.health_score < 80) {
        recommendations.push('⚡ Moderate health. Consider targeted interventions.');
    } else {
        recommendations.push('✨ Excellent health! Continue current management practices.');
    }
    
    // Anomaly recommendations
    if (data.has_anomaly) {
        recommendations.push('🔍 Anomaly detected! Check for pink bollworm damage or discoloration.');
        recommendations.push('Consider pest control measures if infestation is confirmed.');
    }
    
    recommendationText.innerHTML = recommendations.map(r => `<p>• ${r}</p>`).join('');
}

// Check API health on load
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        
        if (!data.model_loaded) {
            console.warn('Model not loaded. Please train the model first.');
        }
    } catch (error) {
        console.warn('Backend server not reachable. Make sure it is running on port 5000.');
    }
});
