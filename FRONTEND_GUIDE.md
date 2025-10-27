# 🧠 NeuroGNN Frontend Guide

## 🎯 Overview

This guide covers the frontend applications for your NeuroGNN seizure detection system. We've created **two different frontend options** to suit different needs:

1. **Streamlit App** (`frontend_app.py`) - Quick, Python-based interface
2. **Flask Web App** (`web_app.py`) - Professional web application

## 🚀 Quick Start

### Option 1: Streamlit Frontend (Recommended for Quick Testing)

```bash
# Install dependencies
pip install streamlit plotly

# Run the Streamlit app
streamlit run frontend_app.py
```

**Features:**
- ✅ Quick setup and testing
- ✅ Interactive pages and navigation
- ✅ Real-time EEG visualization
- ✅ File upload and analysis
- ✅ Model information display

### Option 2: Flask Web App (Professional Interface)

```bash
# Install dependencies
pip install flask werkzeug

# Run the Flask web app
python web_app.py
```

**Features:**
- ✅ Professional web interface
- ✅ Drag & drop file upload
- ✅ Real-time model status checking
- ✅ Interactive results display
- ✅ Responsive design
- ✅ API endpoints for integration

## 📁 File Structure

```
NeuroGNN-main/
├── frontend_app.py          # Streamlit application
├── web_app.py              # Flask web application
├── templates/
│   └── index.html          # HTML template for Flask app
├── create_demo_data.py     # Demo data generator
├── frontend_requirements.txt # Frontend dependencies
└── FRONTEND_GUIDE.md       # This guide
```

## 🧪 Testing with Demo Data

### Generate Sample EEG Files

```bash
python create_demo_data.py
```

This creates 3 test files in the `demo_data/` directory:
- `normal_eeg.h5` - Normal EEG pattern
- `seizure_eeg.h5` - Seizure-like pattern  
- `borderline_eeg.h5` - Uncertain pattern

### Test the Frontend

1. **Start the frontend** (Streamlit or Flask)
2. **Upload a demo file** from the `demo_data/` directory
3. **View the analysis results** and seizure probability
4. **Test different file types** to see various outcomes

## 🔧 Configuration

### Model Path

Both frontends expect your trained model at:
```
./results/chbmit_detection/neurognn/train/train-16/best.pth.tar
```

If your model is in a different location, update the `load_trained_model()` function in both files.

### File Upload Limits

- **Flask App**: 16MB maximum file size
- **Streamlit App**: No explicit limit (depends on system memory)

### Supported Formats

- **Primary**: HDF5 (.h5) files with 'clip' dataset
- **Data Shape**: Should be compatible with (19, 60, 100) or (19, 12000)

## 📊 Understanding Results

### Seizure Probability

- **0.0 - 0.3**: Normal EEG (low seizure risk)
- **0.3 - 0.7**: Borderline/uncertain
- **0.7 - 1.0**: High seizure probability

### Confidence Level

- **High Confidence**: Clear, unambiguous signal
- **Low Confidence**: Noisy or unclear data

### Data Information

- **Channels**: Number of EEG electrodes (should be 19)
- **Time**: Duration in seconds (should be 60)
- **Features**: Features per second (should be 100)

## 🎨 Customization

### Styling (Flask App)

Edit `templates/index.html`:
- Colors: Modify CSS variables in `:root`
- Layout: Adjust Bootstrap classes
- Icons: Change Font Awesome icons

### Functionality (Both Apps)

- **Model Integration**: Replace `simulate_inference()` with actual model calls
- **Data Processing**: Modify `process_eeg_data()` for different formats
- **Visualization**: Add more charts and graphs

## 🔌 API Integration (Flask App)

The Flask app provides REST API endpoints:

```bash
# Check model status
GET /api/model-info

# Analyze EEG file
POST /api/analyze

# Health check
GET /api/health
```

### Example API Usage

```python
import requests

# Upload and analyze file
with open('demo_data/normal_eeg.h5', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/api/analyze', files=files)
    result = response.json()
    print(f"Seizure probability: {result['seizure_probability']}")
```

## 🚨 Troubleshooting

### Common Issues

1. **Model Not Found**
   - Check model path in `load_trained_model()`
   - Ensure model file exists and is accessible

2. **Import Errors**
   - Install missing dependencies: `pip install -r frontend_requirements.txt`
   - Check Python version compatibility

3. **File Upload Issues**
   - Verify file format (.h5 or .hdf5)
   - Check file size limits
   - Ensure 'clip' dataset exists in HDF5 file

4. **Port Already in Use**
   - Change port in Flask app: `app.run(port=5001)`
   - Kill existing processes: `netstat -ano | findstr :5000`

### Debug Mode

**Flask App:**
```python
app.run(debug=True, host='0.0.0.0', port=5000)
```

**Streamlit App:**
```bash
streamlit run frontend_app.py --logger.level debug
```

## 🚀 Deployment

### Local Development

```bash
# Development mode
python web_app.py
# or
streamlit run frontend_app.py
```

### Production Deployment

**Flask App:**
```bash
# Use production WSGI server
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 web_app:app
```

**Streamlit App:**
```bash
# Streamlit Cloud or custom deployment
streamlit run frontend_app.py --server.port 8501 --server.address 0.0.0.0
```

## 📈 Next Steps

1. **Integrate Real Model**: Replace simulation with actual NeuroGNN inference
2. **Add Authentication**: Implement user login and access control
3. **Database Integration**: Store analysis results and patient data
4. **Real-time Processing**: Add live EEG stream processing
5. **Mobile App**: Create React Native or Flutter mobile interface
6. **Clinical Integration**: Add DICOM support and medical record integration

## 🆘 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review error logs in the terminal
3. Verify all dependencies are installed
4. Ensure model files are in the correct location

---

**🎉 Congratulations!** You now have a professional frontend for your NeuroGNN seizure detection system. Choose the option that best fits your needs and start analyzing EEG data!
