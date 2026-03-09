// Navigation Toggle
document.addEventListener('DOMContentLoaded', function() {
    const navToggle = document.querySelector('.nav-toggle');
    const navMenu = document.querySelector('.nav-menu');
    
    if (navToggle) {
        navToggle.addEventListener('click', function() {
            navMenu.classList.toggle('active');
        });
    }
    
    // Auto-hide flash messages
    const flashMessages = document.querySelectorAll('.flash-message');
    flashMessages.forEach(message => {
        setTimeout(() => {
            message.style.animation = 'slideOut 0.3s ease forwards';
            setTimeout(() => message.remove(), 300);
        }, 5000);
    });
});

// Input Page Features
function generateFeatureInputs() {
    const container = document.getElementById('featureInputs');
    const featureCount = parseInt(container.dataset.featureCount);
    
    for (let i = 0; i < featureCount; i++) {
        const inputGroup = document.createElement('div');
        inputGroup.className = 'form-group';
        inputGroup.innerHTML = `
            <label class="form-label">Feature ${i + 1}</label>
            <input type="number" class="form-input feature-input" step="any" 
                   placeholder="Enter value for feature ${i + 1}" 
                   value="${(Math.random() * 2 - 1).toFixed(4)}">
        `;
        container.appendChild(inputGroup);
    }
}

// Prediction Handler
async function makePrediction() {
    const featureInputs = document.querySelectorAll('.feature-input');
    const features = Array.from(featureInputs).map(input => parseFloat(input.value));
    
    // Validate inputs
    if (features.some(isNaN)) {
        alert('Please fill all feature values with valid numbers');
        return;
    }
    
    const button = document.querySelector('#predictBtn');
    const originalText = button.innerHTML;
    button.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing EEG Data...';
    button.disabled = true;
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ features: features })
        });
        
        const result = await response.json();
        
        if (result.success) {
            // Store result in sessionStorage and redirect
            sessionStorage.setItem('predictionResult', JSON.stringify(result));
            window.location.href = '/result';
        } else {
            alert('Prediction failed: ' + result.error);
        }
    } catch (error) {
        alert('Error making prediction: ' + error.message);
    } finally {
        button.innerHTML = originalText;
        button.disabled = false;
    }
}

// Result Page Display
function displayResult() {
    const result = JSON.parse(sessionStorage.getItem('predictionResult'));
    if (!result) {
        window.location.href = '/input';
        return;
    }
    
    const container = document.getElementById('resultContainer');
    const emotion = result.prediction.toLowerCase();
    
    const emotionIcons = {
        'happy': 'fas fa-laugh-beam',
        'sad': 'fas fa-sad-tear',
        'neutral': 'fas fa-meh',
        'angry': 'fas fa-angry',
        'fear': 'fas fa-surprise',
        'surprise': 'fas fa-surprise'
    };
    
    const emotionColors = {
        'happy': 'emotion-happy',
        'sad': 'emotion-sad',
        'neutral': 'emotion-neutral',
        'angry': 'emotion-angry',
        'fear': 'emotion-sad',
        'surprise': 'emotion-happy'
    };
    
    const icon = emotionIcons[emotion] || 'fas fa-brain';
    const colorClass = emotionColors[emotion] || 'emotion-neutral';
    
    container.innerHTML = `
        <div class="emotion-display ${colorClass}">
            <div class="emotion-icon">
                <i class="${icon}"></i>
            </div>
            <h2>Detected Emotion: ${result.prediction}</h2>
            <div class="confidence-meter">
                <div class="confidence-fill" style="width: ${result.confidence * 100}%"></div>
            </div>
            <p>Confidence: ${(result.confidence * 100).toFixed(2)}%</p>
        </div>
        
        <div class="card">
            <h3>Probability Distribution</h3>
            <div class="probabilities-grid">
                ${Object.entries(result.probabilities).map(([emotion, prob]) => `
                    <div class="probability-item">
                        <span class="emotion-label">${emotion}</span>
                        <div class="probability-bar">
                            <div class="probability-fill" style="width: ${prob * 100}%"></div>
                        </div>
                        <span class="probability-value">${(prob * 100).toFixed(1)}%</span>
                    </div>
                `).join('')}
            </div>
        </div>
        
        <div class="card">
            <h3>Base Model Analysis</h3>
            <div class="models-grid">
                ${Object.entries(result.base_model_probs).map(([model, probs]) => {
                    const maxProb = Math.max(...probs);
                    const predictedIndex = probs.indexOf(maxProb);
                    const emotions = Object.keys(result.probabilities);
                    return `
                        <div class="model-card">
                            <h4>${model.toUpperCase()}</h4>
                            <p>Prediction: ${emotions[predictedIndex]}</p>
                            <p>Confidence: ${(maxProb * 100).toFixed(1)}%</p>
                        </div>
                    `;
                }).join('')}
            </div>
        </div>
        
        <div class="text-center">
            <a href="/input" class="btn btn-primary">
                <i class="fas fa-redo"></i> Analyze Another Sample
            </a>
        </div>
    `;
    
    // Add CSS for dynamic elements
    const style = document.createElement('style');
    style.textContent = `
        .probabilities-grid {
            display: grid;
            gap: 1rem;
            margin-top: 1rem;
        }
        
        .probability-item {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        
        .emotion-label {
            min-width: 80px;
            font-weight: 600;
        }
        
        .probability-bar {
            flex: 1;
            height: 20px;
            background: var(--gray-light);
            border-radius: 10px;
            overflow: hidden;
        }
        
        .probability-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--primary), var(--accent));
            transition: width 1s ease;
        }
        
        .probability-value {
            min-width: 50px;
            text-align: right;
            font-weight: 600;
        }
        
        .models-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-top: 1rem;
        }
        
        .model-card {
            background: var(--gray-light);
            padding: 1rem;
            border-radius: 10px;
            text-align: center;
        }
        
        .text-center {
            text-align: center;
            margin-top: 2rem;
        }
    `;
    document.head.appendChild(style);
}

// Initialize pages
document.addEventListener('DOMContentLoaded', function() {
    // Input page
    if (document.getElementById('featureInputs')) {
        generateFeatureInputs();
    }
    
    // Result page
    if (document.getElementById('resultContainer')) {
        displayResult();
    }
});