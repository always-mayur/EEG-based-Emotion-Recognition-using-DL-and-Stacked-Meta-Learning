from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model
from datetime import datetime
import os
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = 'eeg_emotion_detection_secret_key_2024'


# Add the visualization functions to your app.py
def plot_eeg_signal(sample_values, feature_names, prediction_result, save_path=None):
    """Plot EEG signal features in a comprehensive visualization"""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.style.use('default')
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Main EEG Signal Plot
    ax1 = plt.subplot(3, 2, 1)
    time_points = np.arange(len(sample_values))
    ax1.plot(time_points, sample_values, 'b-', linewidth=1, alpha=0.7)
    ax1.set_title(f'EEG Signal Features\nPredicted Emotion: {prediction_result["class_name"]} (Confidence: {prediction_result["confidence"]:.3f})', 
                  fontsize=14, fontweight='bold', pad=20)
    ax1.set_xlabel('Feature Index')
    ax1.set_ylabel('Normalized Value')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-1, 1)
    
    # Add statistics
    mean_val = np.mean(sample_values)
    std_val = np.std(sample_values)
    ax1.axhline(y=mean_val, color='r', linestyle='--', alpha=0.8, label=f'Mean: {mean_val:.3f}')
    ax1.axhline(y=mean_val + std_val, color='orange', linestyle='--', alpha=0.6, label=f'±1 STD')
    ax1.axhline(y=mean_val - std_val, color='orange', linestyle='--', alpha=0.6)
    ax1.legend()
    
    # 2. Feature Distribution Histogram
    ax2 = plt.subplot(3, 2, 2)
    ax2.hist(sample_values, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.set_title('Feature Value Distribution', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Feature Value')
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)
    
    # 3. Probability Distribution
    ax3 = plt.subplot(3, 2, 3)
    emotions = list(prediction_result['probabilities'].keys())
    probabilities = list(prediction_result['probabilities'].values())
    colors = ['lightcoral' if i != prediction_result['prediction'] else 'gold' for i in range(len(emotions))]
    bars = ax3.bar(emotions, probabilities, color=colors, alpha=0.8, edgecolor='black')
    ax3.set_title('Emotion Probability Distribution', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Probability')
    ax3.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{prob:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Base Model Comparison
    ax4 = plt.subplot(3, 2, 4)
    base_models = list(prediction_result['base_model_probs'].keys())
    base_confidences = [max(probs) for probs in prediction_result['base_model_probs'].values()]
    base_predictions = [np.argmax(probs) for probs in prediction_result['base_model_probs'].values()]
    base_colors = ['lightblue', 'lightgreen', 'lightcoral']
    
    bars = ax4.bar(base_models, base_confidences, color=base_colors, alpha=0.8, edgecolor='black')
    ax4.set_title('Base Model Confidences', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Confidence')
    ax4.set_ylim(0, 1)
    
    # Add value labels and predictions
    for bar, conf, pred_idx in zip(bars, base_confidences, base_predictions):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{conf:.3f}\n({emotions[pred_idx]})', 
                ha='center', va='bottom', fontsize=9)
    
    # 5. Top Feature Importance (using first 10 features for demo)
    ax5 = plt.subplot(3, 2, 5)
    top_features = feature_names[:10]
    feature_importance = np.abs(sample_values[:10])
    
    bars = ax5.barh(top_features, feature_importance, color='lightseagreen', alpha=0.7)
    ax5.set_title('Top 10 Feature Magnitudes', fontsize=12, fontweight='bold')
    ax5.set_xlabel('Absolute Value')
    ax5.grid(True, alpha=0.3, axis='x')
    
    # 6. Signal Characteristics
    ax6 = plt.subplot(3, 2, 6)
    
    # Calculate signal characteristics
    characteristics = {
        'Mean': np.mean(sample_values),
        'Std Dev': np.std(sample_values),
        'Variance': np.var(sample_values),
        'Max': np.max(sample_values),
        'Min': np.min(sample_values),
        'Range': np.ptp(sample_values)
    }
    
    chars_names = list(characteristics.keys())
    chars_values = list(characteristics.values())
    
    bars = ax6.bar(chars_names, chars_values, color='lightseagreen', alpha=0.7, edgecolor='black')
    ax6.set_title('Signal Characteristics', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Value')
    ax6.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, val in zip(bars, chars_values):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout(pad=3.0)
    
    if save_path:
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"📊 Comprehensive EEG visualization saved to: {save_path}")
    else:
        plt.show()

def plot_simple_eeg(sample_values, prediction_result, save_path=None):
    """Create a simpler, more focused EEG visualization"""
    import matplotlib.pyplot as plt
    
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    # 1. EEG Signal Plot
    time_points = np.arange(len(sample_values))
    ax1.plot(time_points, sample_values, 'b-', linewidth=1, alpha=0.8)
    ax1.fill_between(time_points, sample_values, alpha=0.3)
    ax1.set_title(f'EEG Signal Features - Predicted: {prediction_result["class_name"]} (Confidence: {prediction_result["confidence"]:.3f})', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('Feature Index')
    ax1.set_ylabel('Normalized Value')
    ax1.grid(True, alpha=0.3)
    
    # Add statistical lines
    mean_val = np.mean(sample_values)
    std_val = np.std(sample_values)
    ax1.axhline(y=mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
    ax1.axhline(y=mean_val + std_val, color='orange', linestyle=':', alpha=0.7, label=f'±1 STD')
    ax1.axhline(y=mean_val - std_val, color='orange', linestyle=':', alpha=0.7)
    ax1.legend()
    
    # 2. Emotion Probability Radar Chart (simplified as bar chart)
    emotions = list(prediction_result['probabilities'].keys())
    probabilities = list(prediction_result['probabilities'].values())
    
    # Create gradient colors based on probability
    colors = plt.cm.RdYlBu_r(np.array(probabilities))
    bars = ax2.bar(emotions, probabilities, color=colors, edgecolor='black', alpha=0.8)
    
    ax2.set_title('Emotion Probability Distribution', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Probability')
    ax2.set_ylim(0, 1)
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, prob, emotion in zip(bars, probabilities, emotions):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{prob:.3f}', ha='center', va='bottom', fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow' if emotion == prediction_result['class_name'] else 'white', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"📊 Simple EEG visualization saved to: {save_path}")
    else:
        plt.show()
# Initialize database
def init_db():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    
    # Users table
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    
    # Predictions history table
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER,
                  input_data TEXT,
                  predicted_emotion TEXT,
                  confidence REAL,
                  probabilities TEXT,
                  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    
    conn.commit()
    conn.close()

init_db()

# EEG Emotion Detection Predictor Class
class EmotionDetectionPredictor:
    def __init__(self):
        try:
            # Load the main pipeline
            self.pipeline = joblib.load('models/complete_pipeline.pkl')
            
            # Load individual models
            self.scaler = joblib.load('models/scaler.pkl')
            self.svm_model = joblib.load('models/svm_model.pkl')
            self.rf_model = joblib.load('models/rf_model.pkl')
            self.cnn_model = load_model('models/cnn_emotion_model.h5')
            
            # Load the appropriate meta-learner
            meta_learner_name = self.pipeline.get('final_meta_learner_type', 'LogisticRegression')
            if meta_learner_name == 'LogisticRegression':
                self.meta_learner = joblib.load('models/lr_meta_learner.pkl')
            else:
                self.meta_learner = joblib.load('models/xgb_meta_learner.pkl')
            
            # Load other pipeline information
            self.feature_names = self.pipeline['feature_names']
            self.class_names = self.pipeline['class_names']
            self.input_shape = self.pipeline['input_shape']
            self.num_classes = self.pipeline.get('num_classes', len(self.class_names))
            
            print("✅ Predictor loaded successfully")
            
        except Exception as e:
            print(f"❌ Error loading model pipeline: {e}")
            raise
    
    def preprocess_sample(self, sample):
        """Preprocess a single sample for prediction"""
        if isinstance(sample, list):
            sample = np.array(sample)
        
        if len(sample) != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {len(sample)}")
        
        sample_reshaped = sample.reshape(1, -1)
        sample_scaled = self.scaler.transform(sample_reshaped)
        sample_cnn = sample_scaled.reshape(1, sample_scaled.shape[1], 1)
        
        return sample_scaled, sample_cnn
    
    def predict(self, sample):
        """Predict emotion for a single sample"""
        try:
            sample_scaled, sample_cnn = self.preprocess_sample(sample)
            
            # Get base model predictions
            cnn_probs = self.cnn_model.predict(sample_cnn, verbose=0)
            svm_probs = self.svm_model.predict_proba(sample_scaled)
            rf_probs = self.rf_model.predict_proba(sample_scaled)
            
            # Create stacked features
            stacked_features = np.column_stack([cnn_probs, svm_probs, rf_probs])
            
            # Get final prediction
            final_probs = self.meta_learner.predict_proba(stacked_features)
            prediction = np.argmax(final_probs)
            confidence = np.max(final_probs)
            
            class_name = self.class_names[prediction]
            
            result = {
                'prediction': int(prediction),
                'class_name': class_name,
                'confidence': float(confidence),
                'probabilities': {
                    self.class_names[i]: float(prob) for i, prob in enumerate(final_probs[0])
                },
                'base_model_probs': {
                    'cnn': cnn_probs[0].tolist(),
                    'svm': svm_probs[0].tolist(),
                    'rf': rf_probs[0].tolist()
                }
            }
            
            return result
            
        except Exception as e:
            print(f"❌ Error during prediction: {str(e)}")
            return None

# Initialize predictor
try:
    predictor = EmotionDetectionPredictor()
except Exception as e:
    print(f"Failed to initialize predictor: {e}")
    predictor = None

# Routes
@app.route('/')
def index():
    """Home page with information and slideshow"""
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect('database.db')
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        user = c.fetchone()
        conn.close()
        
        if user and check_password_hash(user[3], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration"""
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
            return render_template('register.html')
        
        hashed_password = generate_password_hash(password)
        
        conn = sqlite3.connect('database.db')
        c = conn.cursor()
        
        try:
            c.execute('INSERT INTO users (username, email, password) VALUES (?, ?, ?)',
                     (username, email, hashed_password))
            conn.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists!', 'error')
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    """User logout"""
    session.clear()
    flash('You have been logged out successfully!', 'success')
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    """User dashboard with prediction history"""
    if 'user_id' not in session:
        flash('Please login to access dashboard', 'error')
        return redirect(url_for('login'))
    
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('''SELECT * FROM predictions 
                 WHERE user_id = ? ORDER BY created_at DESC''', 
              (session['user_id'],))
    predictions = c.fetchall()
    conn.close()
    
    return render_template('dashboard.html', predictions=predictions)

@app.route('/delete_prediction/<int:prediction_id>')
def delete_prediction(prediction_id):
    """Delete a prediction from history"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Not logged in'})
    
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('DELETE FROM predictions WHERE id = ? AND user_id = ?', 
              (prediction_id, session['user_id']))
    conn.commit()
    conn.close()
    
    flash('Prediction deleted successfully!', 'success')
    return redirect(url_for('dashboard'))

@app.route('/input')
def input_page():
    """Input page for EEG data"""
    if 'user_id' not in session:
        flash('Please login to make predictions', 'error')
        return redirect(url_for('login'))
    
    return render_template('input.html', feature_count=len(predictor.feature_names))

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request from form upload"""
    if 'user_id' not in session:
        flash('Please login first', 'error')
        return redirect(url_for('login'))
    
    if predictor is None:
        flash('Prediction service unavailable', 'error')
        return redirect(url_for('input_page'))
    
    try:
        # Check if the post request has the file part
        if 'csv_file' not in request.files:
            flash('No file selected', 'error')
            return redirect(url_for('input_page'))
        
        file = request.files['csv_file']
        
        # If user does not select file, browser also submit an empty part without filename
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(url_for('input_page'))
        
        if file and file.filename.endswith('.csv'):
            # Read CSV file
            csv_data = file.read().decode('utf-8')
            lines = csv_data.split('\n')
            
            # Find first data row (skip header if present)
            first_row = None
            for line in lines:
                if line.strip():  # Skip empty lines
                    values = line.strip().split(',')
                    # Check if this is a data row (all values are numbers)
                    try:
                        features = [float(x) for x in values]
                        first_row = features
                        break
                    except ValueError:
                        # This might be a header row, continue to next line
                        continue
            
            if first_row is None:
                flash('No valid data found in CSV file', 'error')
                return redirect(url_for('input_page'))
            
            # Validate feature count
            if len(first_row) != len(predictor.feature_names):
                flash(f'Expected {len(predictor.feature_names)} features, but found {len(first_row)}', 'error')
                return redirect(url_for('input_page'))
            
            # Make prediction
            result = predictor.predict(first_row)
            
            if result:
                # Generate EEG visualizations
                import matplotlib
                matplotlib.use('Agg')  # Use non-GUI backend
                import matplotlib.pyplot as plt
                
                # Create comprehensive visualization
                comprehensive_plot_path = 'static/images/eeg_comprehensive_plot.png'
                plot_eeg_signal(first_row, predictor.feature_names, result, save_path=comprehensive_plot_path)
                
                # Create simpler visualization
                simple_plot_path = 'static/images/eeg_simple_plot.png'
                plot_simple_eeg(first_row, result, save_path=simple_plot_path)
                
                # Save prediction to database
                conn = sqlite3.connect('database.db')
                c = conn.cursor()
                c.execute('''INSERT INTO predictions 
                             (user_id, input_data, predicted_emotion, confidence, probabilities)
                             VALUES (?, ?, ?, ?, ?)''',
                         (session['user_id'], str(first_row[:10]),  # Store first 10 features for display
                          result['class_name'], result['confidence'],
                          str(result['probabilities'])))
                conn.commit()
                conn.close()
                
                # Render result template directly with prediction data and plot paths
                return render_template('result.html', 
                                    prediction_result=result,
                                    features=first_row,
                                    comprehensive_plot_url=url_for('static', filename='images/eeg_comprehensive_plot.png'),
                                    simple_plot_url=url_for('static', filename='images/eeg_simple_plot.png'))
            else:
                flash('Prediction failed', 'error')
                return redirect(url_for('input_page'))
        else:
            flash('Please upload a valid CSV file', 'error')
            return redirect(url_for('input_page'))
            
    except Exception as e:
        flash(f'Error processing file: {str(e)}', 'error')
        return redirect(url_for('input_page'))

@app.route('/result')
def result_page():
    """Result display page"""
    if 'user_id' not in session:
        flash('Please login to view results', 'error')
        return redirect(url_for('login'))
    
    return render_template('result.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)