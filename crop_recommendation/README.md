# 🌱 Crop Recommendation System

A beautiful modern web application that recommends crops based on soil and weather conditions using Machine Learning.

---

## 📋 Features

✨ **Modern, Beautiful UI**
- Gradient background with glass-morphic cards
- Responsive layout with intuitive navigation
- Emoji-rich interface for better UX
- Smooth animations and transitions

🤖 **Machine Learning**
- Random Forest Classifier for accurate predictions
- Trained on Indian crop dataset
- Multiple crop recommendations with confidence scores

📊 **Comprehensive Analysis**
- Dataset overview and statistics
- Crop distribution visualization
- Feature importance analysis
- Model performance metrics

🚜 **Farmer-Friendly**
- Easy-to-use input interface
- Crop-specific guidance and tips
- Ideal condition recommendations
- Best practices for farming

---

## 🎯 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone or Download the Project**
   ```bash
   cd crop_recommendation
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Model** (First time only)
   ```bash
   python train_model.py
   ```
   
   This will:
   - Load the dataset
   - Preprocess and clean data
   - Train RandomForestClassifier
   - Save model artifacts to `model/` directory

4. **Run the Streamlit App**
   ```bash
   streamlit run app.py
   ```

5. **Open in Browser**
   - The app will open at `http://localhost:8501`
   - If not, manually navigate to that URL

---

## 📁 Project Structure

```
crop_recommendation/
│
├── app.py                          # Main Streamlit application
├── train_model.py                  # Model training script
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── model/
│   ├── model.pkl                   # Trained Random Forest model
│   ├── scaler.pkl                  # Feature scaler
│   └── label_encoder.pkl           # Label encoder
│
├── data/
│   └── indian_crop_dataset.csv     # Training dataset
│
└── utils/
    └── preprocessing.py            # Data preprocessing utilities
```

---

## 🧠 How It Works

### 1. **Data Preprocessing**
   - Loads Indian crop dataset with soil and weather parameters
   - Cleans missing values and removes outliers
   - Normalizes features using StandardScaler
   - Encodes crop labels for model training

### 2. **Model Training**
   - Algorithm: Random Forest Classifier
   - Trees: 200
   - Max Depth: 20
   - Training-Test Split: 80-20
   - Saves artifacts for production use

### 3. **Prediction Process**
   - User provides soil nutrients (N, P, K)
   - User provides weather data (temperature, humidity, pH, rainfall)
   - Model normalizes input using trained scaler
   - Random Forest predicts most suitable crop
   - Returns prediction with confidence score

---

## 📊 Dataset

**File:** `data/indian_crop_dataset.csv`

**Columns:**
| Column | Description | Unit |
|--------|-------------|------|
| N | Nitrogen content | ppm |
| P | Phosphorus content | ppm |
| K | Potassium content | ppm |
| temperature | Air temperature | °C |
| humidity | Relative humidity | % |
| ph | Soil pH level | - |
| rainfall | Annual rainfall | mm |
| label | Recommended crop | - |

**Sample Data:**
```
N,P,K,temperature,humidity,ph,rainfall,label
90,42,43,20.87,82.00,6.50,202.9,maize
85,58,41,21.77,81.80,6.90,226.4,cotton
60,55,44,23.00,82.32,7.97,263.9,chickpea
```

---

## 🎨 UI Features

### 1. **Gradient Background**
   - Soft green to blue gradient
   - Glass-morphic card components
   - Smooth transitions and hover effects

### 2. **Navigation Tabs**
   - 🏠 **Home** - Input parameters and get recommendations
   - 📊 **Dataset Info** - Explore dataset statistics
   - 🧠 **Model Working** - Understand how the model works
   - 💡 **Tips for Farmers** - Get farming best practices

### 3. **Input Controls**
   - Sliders for all parameters
   - Real-time value display
   - Metrics summary section

### 4. **Prediction Display**
   - Large crop emoji
   - Crop name in bold
   - Confidence score
   - Ideal conditions
   - Alternative crop recommendations

---

## 🚀 Usage Guide

### Getting Recommendations

1. **Go to Home Tab**
   - Adjust sliders for your soil conditions
   - Set environmental parameters
   
2. **Click "Recommend Crop"**
   - Model processes your input
   - Top recommendation appears with confidence
   
3. **View Results**
   - Primary crop recommendation
   - Ideal conditions for the crop
   - Alternative crop options
   - Confidence percentages

### Exploring Dataset

1. **Go to Dataset Info Tab**
   - View dataset statistics
   - See crop distribution
   - Check data correlations

### Understanding the Model

1. **Go to Model Working Tab**
   - Learn about model architecture
   - Understand prediction workflow
   - See feature importance

### Learning Best Practices

1. **Go to Tips for Farmers Tab**
   - Soil management tips
   - Climate considerations
   - General farming best practices

---

## 📈 Model Training Details

### Input Features
- **N (Nitrogen):** 0-150 ppm
- **P (Phosphorus):** 0-100 ppm
- **K (Potassium):** 0-100 ppm
- **Temperature:** 5-45°C
- **Humidity:** 0-100%
- **pH:** 3-10
- **Rainfall:** 0-400 mm

### Output
- **Crop Name:** Recommended crop type
- **Confidence:** Prediction probability (0-100%)

### Performance Metrics
- Uses cross-validation for robust evaluation
- Feature scaling for better model performance
- Handles class imbalance with stratified split

---

## 🔧 Customization

### Adding New Crops
1. Add samples to `data/indian_crop_dataset.csv`
2. Retrain model: `python train_model.py`
3. Restart Streamlit app

### Adjusting Model Parameters
Edit `train_model.py`:
```python
model = RandomForestClassifier(
    n_estimators=200,      # Number of trees
    max_depth=20,          # Maximum tree depth
    min_samples_split=5,   # Minimum samples to split
    min_samples_leaf=2,    # Minimum samples in leaf
    random_state=42
)
```

### Modifying UI
Edit custom CSS in `app.py` under `custom_css` variable:
```python
custom_css = """
<style>
    /* Modify gradient colors */
    background: linear-gradient(135deg, #d4fc79 0%, #96e6a1 100%);
</style>
"""
```

---

## 🐛 Troubleshooting

### Issue: Model files not found
**Solution:** Run `python train_model.py` in the project directory

### Issue: Import errors
**Solution:** Install dependencies with `pip install -r requirements.txt`

### Issue: App crashes on startup
**Solution:** Ensure all model files exist in `model/` directory

### Issue: Slow predictions
**Solution:** Model is loading every time, this is normal for first prediction

---

## 📚 Technologies Used

- **Python 3.x** - Programming language
- **Streamlit** - Web app framework
- **Scikit-learn** - Machine learning library
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Joblib** - Model persistence

---

## 📝 License

This project is open source and available for educational and commercial use.

---

## 👨‍💻 Author

Created with ❤️ for farmers and agricultural technology enthusiasts.

---

## 🙏 Acknowledgments

- Indian crop data based on agricultural research
- Streamlit for the amazing framework
- Scikit-learn for ML algorithms

---

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review code comments for clarification
3. Ensure all dependencies are installed

---

**Happy Farming! 🌾🚜**
