# train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

def create_training_data():
    """
    Create synthetic training data based on crop requirements
    This will be used to train the ML model
    """
    np.random.seed(42)
    
    # Define crops and their optimal conditions
    crops_data = [
        {"name": "Rice", "n_range": (80, 120), "p_range": (40, 60), "k_range": (40, 60),
         "temp_range": (20, 35), "humidity_range": (70, 90), "ph_range": (5.5, 7.0), "rainfall_range": (100, 200)},
        
        {"name": "Wheat", "n_range": (60, 100), "p_range": (30, 50), "k_range": (30, 50),
         "temp_range": (15, 25), "humidity_range": (40, 70), "ph_range": (6.0, 7.5), "rainfall_range": (50, 100)},
        
        {"name": "Maize", "n_range": (80, 120), "p_range": (40, 70), "k_range": (30, 60),
         "temp_range": (18, 30), "humidity_range": (50, 80), "ph_range": (5.5, 7.5), "rainfall_range": (60, 120)},
        
        {"name": "Cotton", "n_range": (60, 100), "p_range": (30, 50), "k_range": (30, 50),
         "temp_range": (20, 35), "humidity_range": (40, 70), "ph_range": (6.0, 8.0), "rainfall_range": (50, 100)},
        
        {"name": "Sugarcane", "n_range": (100, 150), "p_range": (50, 80), "k_range": (60, 100),
         "temp_range": (20, 35), "humidity_range": (60, 85), "ph_range": (6.0, 7.5), "rainfall_range": (100, 200)},
        
        {"name": "Groundnut", "n_range": (20, 40), "p_range": (30, 60), "k_range": (20, 40),
         "temp_range": (20, 30), "humidity_range": (50, 70), "ph_range": (6.0, 7.0), "rainfall_range": (40, 80)},
        
        {"name": "Jowar", "n_range": (40, 80), "p_range": (20, 40), "k_range": (20, 40),
         "temp_range": (20, 35), "humidity_range": (30, 60), "ph_range": (6.0, 7.5), "rainfall_range": (30, 80)},
        
        {"name": "Barley", "n_range": (40, 80), "p_range": (20, 40), "k_range": (20, 40),
         "temp_range": (12, 22), "humidity_range": (40, 65), "ph_range": (6.0, 7.5), "rainfall_range": (30, 70)},
        
        {"name": "Turmeric", "n_range": (60, 100), "p_range": (30, 50), "k_range": (40, 70),
         "temp_range": (20, 35), "humidity_range": (70, 90), "ph_range": (5.5, 7.0), "rainfall_range": (80, 150)},
        
        {"name": "Ginger", "n_range": (60, 100), "p_range": (20, 40), "k_range": (40, 70),
         "temp_range": (20, 32), "humidity_range": (70, 90), "ph_range": (5.5, 7.0), "rainfall_range": (100, 200)},
        
        {"name": "Sunflower", "n_range": (40, 80), "p_range": (30, 50), "k_range": (20, 40),
         "temp_range": (15, 30), "humidity_range": (40, 70), "ph_range": (6.0, 7.5), "rainfall_range": (30, 70)},
        
        {"name": "Coffee", "n_range": (80, 120), "p_range": (30, 50), "k_range": (40, 70),
         "temp_range": (15, 28), "humidity_range": (70, 90), "ph_range": (5.0, 6.5), "rainfall_range": (100, 200)},
        
        {"name": "Tea", "n_range": (80, 120), "p_range": (20, 40), "k_range": (30, 50),
         "temp_range": (15, 28), "humidity_range": (70, 90), "ph_range": (4.5, 5.5), "rainfall_range": (150, 250)},
        
        {"name": "Coconut", "n_range": (40, 80), "p_range": (20, 40), "k_range": (40, 80),
         "temp_range": (20, 35), "humidity_range": (60, 90), "ph_range": (5.5, 7.5), "rainfall_range": (100, 200)},
        
        {"name": "Millets", "n_range": (20, 50), "p_range": (10, 30), "k_range": (10, 30),
         "temp_range": (18, 35), "humidity_range": (30, 60), "ph_range": (5.5, 7.5), "rainfall_range": (20, 60)}
    ]
    
    # Generate synthetic training data
    n_samples = 10000
    data = []
    
    for _ in range(n_samples):
        # Randomly select a crop
        crop_idx = np.random.randint(0, len(crops_data))
        crop = crops_data[crop_idx]
        
        # Generate random feature values within reasonable ranges
        nitrogen = np.random.uniform(0, 200)
        phosphorus = np.random.uniform(0, 200)
        potassium = np.random.uniform(0, 200)
        temperature = np.random.uniform(0, 50)
        humidity = np.random.uniform(0, 100)
        ph = np.random.uniform(0, 14)
        rainfall = np.random.uniform(0, 500)
        
        # Calculate suitability based on optimal ranges
        suitability = 0
        
        if crop["n_range"][0] <= nitrogen <= crop["n_range"][1]:
            suitability += 1
        if crop["p_range"][0] <= phosphorus <= crop["p_range"][1]:
            suitability += 1
        if crop["k_range"][0] <= potassium <= crop["k_range"][1]:
            suitability += 1
        if crop["temp_range"][0] <= temperature <= crop["temp_range"][1]:
            suitability += 1
        if crop["humidity_range"][0] <= humidity <= crop["humidity_range"][1]:
            suitability += 1
        if crop["ph_range"][0] <= ph <= crop["ph_range"][1]:
            suitability += 1
        if crop["rainfall_range"][0] <= rainfall <= crop["rainfall_range"][1]:
            suitability += 1
        
        # Only add if at least 4 conditions are met (to ensure quality data)
        if suitability >= 4:
            data.append([
                nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall,
                crop["name"]
            ])
    
    # Create DataFrame
    df = pd.DataFrame(data, columns=[
        'Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall', 'Crop'
    ])
    
    return df

def load_price_data_for_training():
    """
    Load and process price data for additional features
    """
    try:
        df = pd.read_csv('crop_price_dataset.csv')
        
        # Calculate average prices by crop
        price_summary = df.groupby('commodity_name').agg({
            'avg_modal_price': 'mean',
            'avg_min_price': 'mean',
            'avg_max_price': 'mean'
        }).round(2)
        
        price_summary = price_summary.reset_index()
        price_summary.columns = ['Crop', 'avg_price', 'avg_min_price', 'avg_max_price']
        
        return price_summary
    except Exception as e:
        print(f"Warning: Could not load price data: {e}")
        return None

def train_models():
    """
    Train multiple ML models for crop recommendation
    """
    print("=" * 50)
    print("Training Crop Recommendation Models")
    print("=" * 50)
    
    # Generate training data
    print("\n1. Generating training data...")
    df = create_training_data()
    print(f"   Generated {len(df)} training samples")
    
    # Prepare features and target
    X = df[['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']]
    y = df['Crop']
    
    # Encode target labels
    print("\n2. Encoding crop labels...")
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    print("\n3. Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Scale features
    print("\n4. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    print("\n5. Training Random Forest model...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    print(f"   Random Forest Accuracy: {rf_accuracy:.4f}")
    
    # Train Gradient Boosting
    print("\n6. Training Gradient Boosting model...")
    gb_model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    gb_model.fit(X_train_scaled, y_train)
    gb_pred = gb_model.predict(X_test_scaled)
    gb_accuracy = accuracy_score(y_test, gb_pred)
    print(f"   Gradient Boosting Accuracy: {gb_accuracy:.4f}")
    
    # Choose best model
    if rf_accuracy >= gb_accuracy:
        best_model = rf_model
        best_accuracy = rf_accuracy
        model_name = "Random Forest"
    else:
        best_model = gb_model
        best_accuracy = gb_accuracy
        model_name = "Gradient Boosting"
    
    print(f"\n7. Best model: {model_name} (Accuracy: {best_accuracy:.4f})")
    
    # Print classification report
    print("\n8. Classification Report:")
    y_pred_labels = label_encoder.inverse_transform(best_model.predict(X_test_scaled))
    y_test_labels = label_encoder.inverse_transform(y_test)
    print(classification_report(y_test_labels, y_pred_labels))
    
    # Save models and encoders
    print("\n9. Saving models...")
    joblib.dump(best_model, 'crop_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    
    # Save crop requirements for fallback
    crop_requirements = []
    unique_crops = df['Crop'].unique()
    for crop in unique_crops:
        crop_data = df[df['Crop'] == crop]
        crop_requirements.append({
            'name': crop,
            'samples': len(crop_data),
            'avg_n': float(crop_data['Nitrogen'].mean()),
            'avg_p': float(crop_data['Phosphorus'].mean()),
            'avg_k': float(crop_data['Potassium'].mean()),
            'avg_temp': float(crop_data['Temperature'].mean()),
            'avg_humidity': float(crop_data['Humidity'].mean()),
            'avg_ph': float(crop_data['pH'].mean()),
            'avg_rainfall': float(crop_data['Rainfall'].mean())
        })
    
    joblib.dump(crop_requirements, 'crop_requirements.pkl')
    
    # Load and save price data
    print("\n10. Loading price data...")
    price_data = load_price_data_for_training()
    if price_data is not None:
        joblib.dump(price_data, 'price_data.pkl')
        print(f"    Loaded price data for {len(price_data)} crops")
    
    print("\n" + "=" * 50)
    print("Training Complete! Models saved successfully.")
    print("=" * 50)
    
    return {
        'model': best_model,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'accuracy': best_accuracy,
        'model_name': model_name
    }

def test_prediction(model, scaler, label_encoder):
    """
    Test the model with sample predictions
    """
    print("\n" + "=" * 50)
    print("Testing Model with Sample Predictions")
    print("=" * 50)
    
    # Test cases
    test_cases = [
        [90, 45, 40, 25, 65, 6.5, 100],  # Rice/Wheat conditions
        [120, 60, 50, 30, 80, 6.0, 150],  # Rice/Sugarcane conditions
        [40, 30, 20, 28, 40, 7.0, 50],    # Dryland crops
        [150, 70, 80, 32, 75, 6.5, 180],  # Sugarcane conditions
        [30, 20, 15, 30, 35, 7.2, 40]      # Millets conditions
    ]
    
    feature_names = ['N', 'P', 'K', 'Temp', 'Humidity', 'pH', 'Rainfall']
    
    for i, test in enumerate(test_cases, 1):
        # Scale the test data
        test_scaled = scaler.transform([test])
        
        # Get prediction and probabilities
        pred = model.predict(test_scaled)[0]
        pred_crop = label_encoder.inverse_transform([pred])[0]
        probabilities = model.predict_proba(test_scaled)[0]
        
        # Get top 3 predictions
        top3_idx = np.argsort(probabilities)[-3:][::-1]
        top3_crops = label_encoder.inverse_transform(top3_idx)
        top3_probs = probabilities[top3_idx]
        
        print(f"\nTest Case {i}:")
        print("Input Features:")
        for j, name in enumerate(feature_names):
            print(f"  {name}: {test[j]}")
        
        print(f"\nPredicted Crop: {pred_crop}")
        print("Top 3 Recommendations:")
        for j, (crop, prob) in enumerate(zip(top3_crops, top3_probs), 1):
            print(f"  {j}. {crop}: {prob*100:.1f}% confidence")

if __name__ == "__main__":
    # Train models
    result = train_models()
    
    # Test predictions
    test_prediction(result['model'], result['scaler'], result['label_encoder'])