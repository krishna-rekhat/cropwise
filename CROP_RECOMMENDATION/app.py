# app.py
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Load ML models at startup
print("Loading ML models...")
try:
    model = joblib.load('crop_model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoder = joblib.load('label_encoder.pkl')
    crop_requirements = joblib.load('crop_requirements.pkl')
    print("✅ ML models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    print("Please run train.py first to train the models.")
    model = None
    scaler = None
    label_encoder = None
    crop_requirements = None

# Load price data
def load_price_data():
    """Load and process crop price data from CSV"""
    try:
        df = pd.read_csv('crop_price_dataset.csv')
        df['month'] = pd.to_datetime(df['month'])
        df = df.sort_values('month', ascending=False)
        
        price_data = {}
        crops = df['commodity_name'].unique()
        
        for crop in crops:
            crop_df = df[df['commodity_name'] == crop].copy()
            
            if len(crop_df) == 0:
                continue
            
            recent = crop_df.head(6)
            
            # Calculate trend direction
            if len(recent) >= 2:
                if recent['avg_modal_price'].iloc[0] > recent['avg_modal_price'].iloc[-1]:
                    trend_direction = 'increasing'
                elif recent['avg_modal_price'].iloc[0] < recent['avg_modal_price'].iloc[-1]:
                    trend_direction = 'decreasing'
                else:
                    trend_direction = 'stable'
            else:
                trend_direction = 'stable'
            
            # Calculate profitability
            current_price = float(recent['avg_modal_price'].iloc[0]) if len(recent) > 0 else 0
            if current_price > 10000:
                profitability = 'high'
            elif current_price > 3000:
                profitability = 'medium'
            else:
                profitability = 'low'
            
            months = [d.strftime('%b %Y') for d in recent['month']]
            
            price_data[crop] = {
                'current_price': current_price,
                'price_trend': [float(x) for x in recent['avg_modal_price'].tolist()],
                'trend_months': months,
                'avg_6months': float(recent['avg_modal_price'].mean()) if len(recent) > 0 else 0,
                'min_price_6months': float(recent['avg_modal_price'].min()) if len(recent) > 0 else 0,
                'max_price_6months': float(recent['avg_modal_price'].max()) if len(recent) > 0 else 0,
                'trend_direction': trend_direction,
                'profitability': profitability,
                'latest_month': months[0] if months else 'N/A'
            }
        
        return price_data
    
    except Exception as e:
        print(f"Error loading price data: {e}")
        return {}

def predict_crops(features):
    """
    Predict crops using ML model
    Returns top 5 crop recommendations with confidence scores
    """
    if model is None or scaler is None or label_encoder is None:
        return fallback_prediction(features)
    
    try:
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Get prediction probabilities
        probabilities = model.predict_proba(features_scaled)[0]
        
        # Get top 5 predictions
        top5_idx = np.argsort(probabilities)[-5:][::-1]
        top5_crops = label_encoder.inverse_transform(top5_idx)
        top5_probs = probabilities[top5_idx]
        
        recommendations = []
        for crop, prob in zip(top5_crops, top5_probs):
            # Calculate match tags based on optimal ranges
            matches = []
            req = get_crop_requirements(crop)
            
            if req:
                if req['n_min'] <= features[0] <= req['n_max']:
                    matches.append("Nitrogen ✓")
                if req['p_min'] <= features[1] <= req['p_max']:
                    matches.append("Phosphorus ✓")
                if req['k_min'] <= features[2] <= req['k_max']:
                    matches.append("Potassium ✓")
                if req['temp_min'] <= features[3] <= req['temp_max']:
                    matches.append("Temperature ✓")
                if req['humidity_min'] <= features[4] <= req['humidity_max']:
                    matches.append("Humidity ✓")
                if req['ph_min'] <= features[5] <= req['ph_max']:
                    matches.append("pH ✓")
                if req['rainfall_min'] <= features[6] <= req['rainfall_max']:
                    matches.append("Rainfall ✓")
            
            recommendations.append({
                'name': crop,
                'suitability': round(prob * 100, 1),
                'confidence': round(prob * 100, 1),
                'matches': matches,
                'description': get_crop_description(crop)
            })
        
        return recommendations
    
    except Exception as e:
        print(f"ML prediction error: {e}")
        return fallback_prediction(features)

def fallback_prediction(features):
    """
    Fallback rule-based prediction if ML model fails
    """
    nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall = features
    
    crops = [
        {"name": "Rice", "n_range": (80, 120), "p_range": (40, 60), "k_range": (40, 60),
         "temp_range": (20, 35), "humidity_range": (70, 90), "ph_range": (5.5, 7.0), "rainfall_range": (100, 200),
         "desc": "Staple food crop, requires high humidity and moderate temperature"},
        
        {"name": "Wheat", "n_range": (60, 100), "p_range": (30, 50), "k_range": (30, 50),
         "temp_range": (15, 25), "humidity_range": (40, 70), "ph_range": (6.0, 7.5), "rainfall_range": (50, 100),
         "desc": "Cool season crop, requires moderate rainfall"},
        
        {"name": "Maize", "n_range": (80, 120), "p_range": (40, 70), "k_range": (30, 60),
         "temp_range": (18, 30), "humidity_range": (50, 80), "ph_range": (5.5, 7.5), "rainfall_range": (60, 120),
         "desc": "Versatile crop, grows well in various conditions"},
        
        {"name": "Cotton", "n_range": (60, 100), "p_range": (30, 50), "k_range": (30, 50),
         "temp_range": (20, 35), "humidity_range": (40, 70), "ph_range": (6.0, 8.0), "rainfall_range": (50, 100),
         "desc": "Fiber crop, requires warm climate with moderate rainfall"},
        
        {"name": "Sugarcane", "n_range": (100, 150), "p_range": (50, 80), "k_range": (60, 100),
         "temp_range": (20, 35), "humidity_range": (60, 85), "ph_range": (6.0, 7.5), "rainfall_range": (100, 200),
         "desc": "Cash crop, requires high nutrient and water content"},
        
        {"name": "Groundnut", "n_range": (20, 40), "p_range": (30, 60), "k_range": (20, 40),
         "temp_range": (20, 30), "humidity_range": (50, 70), "ph_range": (6.0, 7.0), "rainfall_range": (40, 80),
         "desc": "Oilseed crop, requires well-drained soil"},
        
        {"name": "Jowar", "n_range": (40, 80), "p_range": (20, 40), "k_range": (20, 40),
         "temp_range": (20, 35), "humidity_range": (30, 60), "ph_range": (6.0, 7.5), "rainfall_range": (30, 80),
         "desc": "Drought-tolerant cereal crop"},
        
        {"name": "Millets", "n_range": (20, 50), "p_range": (10, 30), "k_range": (10, 30),
         "temp_range": (18, 35), "humidity_range": (30, 60), "ph_range": (5.5, 7.5), "rainfall_range": (20, 60),
         "desc": "Drought-resistant, grows in poor soil conditions"}
    ]
    
    recommendations = []
    for crop in crops:
        score = 0
        matches = []
        
        if crop["n_range"][0] <= nitrogen <= crop["n_range"][1]:
            score += 15
            matches.append("Nitrogen ✓")
        if crop["p_range"][0] <= phosphorus <= crop["p_range"][1]:
            score += 15
            matches.append("Phosphorus ✓")
        if crop["k_range"][0] <= potassium <= crop["k_range"][1]:
            score += 15
            matches.append("Potassium ✓")
        if crop["temp_range"][0] <= temperature <= crop["temp_range"][1]:
            score += 15
            matches.append("Temperature ✓")
        if crop["humidity_range"][0] <= humidity <= crop["humidity_range"][1]:
            score += 15
            matches.append("Humidity ✓")
        if crop["ph_range"][0] <= ph <= crop["ph_range"][1]:
            score += 15
            matches.append("pH ✓")
        if crop["rainfall_range"][0] <= rainfall <= crop["rainfall_range"][1]:
            score += 10
            matches.append("Rainfall ✓")
        
        percentage = (score / 100) * 100
        
        if percentage > 30:  # Lower threshold for fallback
            recommendations.append({
                'name': crop['name'],
                'suitability': round(percentage, 1),
                'confidence': round(percentage, 1),
                'matches': matches,
                'description': crop['desc']
            })
    
    recommendations.sort(key=lambda x: x['suitability'], reverse=True)
    return recommendations[:5]

def get_crop_requirements(crop_name):
    """Get optimal ranges for a crop"""
    requirements = {
        "Rice": {"n_min": 80, "n_max": 120, "p_min": 40, "p_max": 60, "k_min": 40, "k_max": 60,
                 "temp_min": 20, "temp_max": 35, "humidity_min": 70, "humidity_max": 90,
                 "ph_min": 5.5, "ph_max": 7.0, "rainfall_min": 100, "rainfall_max": 200},
        
        "Wheat": {"n_min": 60, "n_max": 100, "p_min": 30, "p_max": 50, "k_min": 30, "k_max": 50,
                  "temp_min": 15, "temp_max": 25, "humidity_min": 40, "humidity_max": 70,
                  "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 50, "rainfall_max": 100},
        
        "Maize": {"n_min": 80, "n_max": 120, "p_min": 40, "p_max": 70, "k_min": 30, "k_max": 60,
                  "temp_min": 18, "temp_max": 30, "humidity_min": 50, "humidity_max": 80,
                  "ph_min": 5.5, "ph_max": 7.5, "rainfall_min": 60, "rainfall_max": 120},
        
        "Cotton": {"n_min": 60, "n_max": 100, "p_min": 30, "p_max": 50, "k_min": 30, "k_max": 50,
                   "temp_min": 20, "temp_max": 35, "humidity_min": 40, "humidity_max": 70,
                   "ph_min": 6.0, "ph_max": 8.0, "rainfall_min": 50, "rainfall_max": 100},
        
        "Sugarcane": {"n_min": 100, "n_max": 150, "p_min": 50, "p_max": 80, "k_min": 60, "k_max": 100,
                      "temp_min": 20, "temp_max": 35, "humidity_min": 60, "humidity_max": 85,
                      "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 100, "rainfall_max": 200},
        
        "Groundnut": {"n_min": 20, "n_max": 40, "p_min": 30, "p_max": 60, "k_min": 20, "k_max": 40,
                      "temp_min": 20, "temp_max": 30, "humidity_min": 50, "humidity_max": 70,
                      "ph_min": 6.0, "ph_max": 7.0, "rainfall_min": 40, "rainfall_max": 80},
        
        "Jowar": {"n_min": 40, "n_max": 80, "p_min": 20, "p_max": 40, "k_min": 20, "k_max": 40,
                  "temp_min": 20, "temp_max": 35, "humidity_min": 30, "humidity_max": 60,
                  "ph_min": 6.0, "ph_max": 7.5, "rainfall_min": 30, "rainfall_max": 80},
        
        "Millets": {"n_min": 20, "n_max": 50, "p_min": 10, "p_max": 30, "k_min": 10, "k_max": 30,
                    "temp_min": 18, "temp_max": 35, "humidity_min": 30, "humidity_max": 60,
                    "ph_min": 5.5, "ph_max": 7.5, "rainfall_min": 20, "rainfall_max": 60}
    }
    
    return requirements.get(crop_name)

def get_crop_description(crop_name):
    """Get description for a crop"""
    descriptions = {
        "Rice": "Staple food crop, requires high humidity and moderate temperature",
        "Wheat": "Cool season crop, requires moderate rainfall",
        "Maize": "Versatile crop, grows well in various conditions",
        "Cotton": "Fiber crop, requires warm climate with moderate rainfall",
        "Sugarcane": "Cash crop, requires high nutrient and water content",
        "Groundnut": "Oilseed crop, requires well-drained soil",
        "Jowar": "Drought-tolerant cereal crop",
        "Millets": "Drought-resistant, grows in poor soil conditions"
    }
    return descriptions.get(crop_name, "Suitable crop for given conditions")

@app.route('/')
def index():
    """Home page with input form"""
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    """Process user input and recommend crops using ML"""
    try:
        # Get form data
        nitrogen = float(request.form['nitrogen'])
        phosphorus = float(request.form['phosphorus'])
        potassium = float(request.form['potassium'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])
        
        # Store input data
        input_data = {
            'nitrogen': nitrogen,
            'phosphorus': phosphorus,
            'potassium': potassium,
            'temperature': temperature,
            'humidity': humidity,
            'ph': ph,
            'rainfall': rainfall
        }
        
        # Validate input ranges
        if not (0 <= nitrogen <= 200):
            raise ValueError("Nitrogen must be between 0 and 200 kg/ha")
        if not (0 <= phosphorus <= 200):
            raise ValueError("Phosphorus must be between 0 and 200 kg/ha")
        if not (0 <= potassium <= 200):
            raise ValueError("Potassium must be between 0 and 200 kg/ha")
        if not (0 <= temperature <= 50):
            raise ValueError("Temperature must be between 0 and 50°C")
        if not (0 <= humidity <= 100):
            raise ValueError("Humidity must be between 0 and 100%")
        if not (0 <= ph <= 14):
            raise ValueError("pH must be between 0 and 14")
        if not (0 <= rainfall <= 500):
            raise ValueError("Rainfall must be between 0 and 500mm")
        
        # Get predictions using ML
        features = [nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]
        recommendations = predict_crops(features)
        
        # Load price data
        price_data = load_price_data()
        
        # Add requirements and price information to recommendations
        for crop in recommendations:
            # Get crop requirements
            req = get_crop_requirements(crop['name'])
            if req:
                crop['requirements'] = {
                    'N': f"{req['n_min']}-{req['n_max']}",
                    'P': f"{req['p_min']}-{req['p_max']}",
                    'K': f"{req['k_min']}-{req['k_max']}",
                    'Temp': f"{req['temp_min']}-{req['temp_max']}°C",
                    'Humidity': f"{req['humidity_min']}-{req['humidity_max']}%",
                    'pH': f"{req['ph_min']:.1f}-{req['ph_max']:.1f}",
                    'Rainfall': f"{req['rainfall_min']}-{req['rainfall_max']}mm"
                }
            else:
                # Default requirements if not found
                crop['requirements'] = {
                    'N': '40-120',
                    'P': '20-60',
                    'K': '20-60',
                    'Temp': '15-35°C',
                    'Humidity': '40-80%',
                    'pH': '5.5-7.5',
                    'Rainfall': '50-150mm'
                }
            
            # Add price data
            crop_price = price_data.get(crop['name'], {})
            crop['price'] = {
                'current': crop_price.get('current_price', 'N/A'),
                'trend': crop_price.get('price_trend', []),
                'months': crop_price.get('trend_months', []),
                'avg_6months': crop_price.get('avg_6months', 'N/A')
            } if crop_price else None
        
        # Get top recommendation
        top_recommendation = recommendations[0] if recommendations else None
        
        return render_template('result.html', 
                             recommendations=recommendations,
                             top_recommendation=top_recommendation,
                             input_data=input_data)
    
    except ValueError as e:
        return render_template('result.html', 
                             error=str(e),
                             input_data=request.form.to_dict())
    except Exception as e:
        return render_template('result.html', 
                             error=f"An error occurred: {str(e)}",
                             input_data=request.form.to_dict())
    
    except ValueError as e:
        return render_template('result.html', 
                             error=str(e),
                             input_data=request.form.to_dict())
    except Exception as e:
        return render_template('result.html', 
                             error=f"An error occurred: {str(e)}",
                             input_data=request.form.to_dict())

@app.route('/price/<crop_name>')
def get_price(crop_name):
    """Get price data for a specific crop"""
    try:
        price_data = load_price_data()
        
        # Try exact match
        crop_data = price_data.get(crop_name)
        
        # Try case-insensitive match
        if not crop_data:
            for key in price_data.keys():
                if key.lower() == crop_name.lower():
                    crop_data = price_data[key]
                    break
        
        if not crop_data:
            return jsonify({'error': f'No price data available for {crop_name}'})
        
        return jsonify({
            'crop': crop_name,
            'current_price': crop_data['current_price'],
            'avg_price_6months': round(crop_data['avg_6months'], 2),
            'trend': crop_data['price_trend'],
            'trend_months': crop_data['trend_months'],
            'max_price_6months': crop_data['max_price_6months'],
            'min_price_6months': crop_data['min_price_6months'],
            'trend_direction': crop_data['trend_direction'],
            'profitability': crop_data['profitability'],
            'latest_month': crop_data['latest_month']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/price-analysis')
def price_analysis():
    """Display price analysis page"""
    return render_template('price.html')

@app.route('/about')
def about():
    """About page with project information"""
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        features = [
            float(data['nitrogen']),
            float(data['phosphorus']),
            float(data['potassium']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['ph']),
            float(data['rainfall'])
        ]
        
        recommendations = predict_crops(features)
        
        return jsonify({
            'success': True,
            'recommendations': recommendations
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)