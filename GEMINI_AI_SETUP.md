# 🧠 NeuroGNN Gemini AI Integration Setup Guide

This guide will help you set up and use the advanced Gemini AI features in the NeuroGNN seizure detection system.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install additional AI dependencies
pip install -r requirements_gemini.txt

# Or install individually
pip install google-generativeai psutil matplotlib seaborn pandas
```

### 2. Get Gemini API Key

1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Create a new API key
4. Copy the API key

### 3. Set Environment Variable

**Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

**Windows (Command Prompt):**
```cmd
set GEMINI_API_KEY=your_api_key_here
```

**Linux/Mac:**
```bash
export GEMINI_API_KEY="your_api_key_here"
```

### 4. Run the Application

```bash
python web_app.py
```

## 🎯 AI Features Overview

### 1. **AI Chat Assistant** 💬
- Interactive conversation with AI EEG specialist
- Ask questions about EEG patterns, seizure types, clinical insights
- Context-aware responses based on current analysis

### 2. **Smart Insights** 🔍
- AI-powered pattern analysis
- Visualization recommendations
- Anomaly detection and pattern recognition

### 3. **Clinical Reports** 📋
- AI-generated comprehensive clinical reports
- Patient-specific analysis
- Downloadable reports in text format

### 4. **Trend Analysis** 📈
- Historical data analysis across multiple EEG recordings
- Pattern evolution tracking
- Treatment response monitoring

### 5. **Treatment AI** 💊
- AI-powered medication recommendations
- Dosage optimization suggestions
- Side effect monitoring and drug interactions

## 🔧 Configuration Options

### AI Service Settings

The AI service can be configured through environment variables:

```bash
# Required
GEMINI_API_KEY="your_api_key_here"

# Optional
GEMINI_MODEL="gemini-1.5-pro"  # Default model
GEMINI_MAX_TOKENS=8192         # Max response length
GEMINI_TEMPERATURE=0.7         # Response creativity (0-1)
```

### Advanced Configuration

Edit `gemini_ai_service.py` to customize:

- **EEG Context**: Modify the `_load_eeg_context()` method
- **Analysis Prompts**: Customize analysis prompts in `_create_analysis_prompt()`
- **Response Parsing**: Adjust parsing logic in `_parse_ai_response()`

## 📊 Usage Examples

### 1. AI Chat Assistant

```javascript
// Ask about seizure patterns
"What does a focal seizure look like on EEG?"

// Get clinical insights
"Explain the significance of spike-wave complexes"

// Educational questions
"What are the different types of epilepsy?"
```

### 2. Smart Insights

1. Upload and analyze an EEG file
2. Go to AI Assistant → Smart Insights
3. Click "Analyze Patterns" or "Get Suggestions"
4. Review AI-generated insights and recommendations

### 3. Clinical Reports

1. Analyze an EEG file
2. Go to AI Assistant → Clinical Reports
3. Fill in patient information
4. Select report options
5. Click "Generate Report"
6. Download the comprehensive report

### 4. Trend Analysis

1. Go to AI Assistant → Trend Analysis
2. Select time period and analysis type
3. Click "Analyze Trends"
4. Review trend statistics and AI insights

### 5. Treatment Recommendations

1. Analyze an EEG file
2. Go to AI Assistant → Treatment AI
3. Add patient context (medications, history)
4. Click "Get Treatment Suggestions"
5. Review AI-powered recommendations

## 🛠️ Troubleshooting

### Common Issues

**1. "AI service not available" error**
- Check if GEMINI_API_KEY is set correctly
- Verify internet connection
- Ensure API key has proper permissions

**2. "AI analysis temporarily unavailable"**
- Check API quota limits
- Verify API key is valid
- Check Google AI Studio for service status

**3. Slow AI responses**
- Normal for complex analysis
- Check internet connection speed
- Consider reducing analysis complexity

### Debug Mode

Enable debug logging by setting:

```bash
export GEMINI_DEBUG=true
```

This will show detailed logs of AI service interactions.

## 🔒 Security & Privacy

### Data Handling

- **Local Processing**: EEG data is processed locally
- **API Calls**: Only analysis results and context sent to Gemini
- **No Storage**: Raw EEG data is not stored by Google
- **Encryption**: All API communications are encrypted

### Privacy Settings

Configure privacy options in Settings → Advanced:

- **Encrypt Data**: Enable local data encryption
- **Anonymize Data**: Remove identifying information
- **Data Retention**: Set automatic cleanup policies

## 📈 Performance Optimization

### API Usage Optimization

1. **Batch Requests**: Group multiple analyses
2. **Cache Results**: Store frequently accessed insights
3. **Rate Limiting**: Respect API quotas
4. **Error Handling**: Implement retry logic

### Local Processing

1. **Data Preprocessing**: Optimize EEG data before AI analysis
2. **Feature Extraction**: Pre-compute relevant features
3. **Caching**: Store intermediate results locally

## 🎓 Educational Resources

### AI Capabilities

The AI assistant is trained on:
- EEG interpretation principles
- Seizure classification systems
- Clinical guidelines and protocols
- Pediatric epilepsy patterns
- Treatment recommendations

### Learning Opportunities

Use the AI assistant to learn about:
- EEG pattern recognition
- Seizure types and classifications
- Clinical decision-making
- Treatment protocols
- Patient management

## 🔄 Updates & Maintenance

### Regular Updates

1. **API Updates**: Monitor Google AI Studio for updates
2. **Model Improvements**: Check for new Gemini models
3. **Feature Enhancements**: Update analysis prompts
4. **Security Patches**: Keep dependencies updated

### Monitoring

Track AI service performance:
- Response times
- Success rates
- Error patterns
- Usage statistics

## 📞 Support

### Getting Help

1. **Documentation**: Check this guide and code comments
2. **Logs**: Review application logs for errors
3. **API Status**: Check Google AI Studio status
4. **Community**: Join NeuroGNN community discussions

### Reporting Issues

When reporting issues, include:
- Error messages
- Steps to reproduce
- System configuration
- API key status (without revealing the key)

## 🎉 Advanced Features

### Custom Prompts

Create custom analysis prompts for specific use cases:

```python
# In gemini_ai_service.py
def create_custom_prompt(self, eeg_result, custom_context):
    # Your custom prompt logic here
    pass
```

### Integration with External Systems

The AI service can be integrated with:
- Electronic Health Records (EHR)
- Hospital information systems
- Research databases
- Clinical decision support systems

### Batch Processing

Process multiple EEG files with AI analysis:

```python
# Example batch processing
for eeg_file in eeg_files:
    result = ai_service.analyze_eeg_with_ai(eeg_data)
    # Process results
```

---

## 🚀 Ready to Use!

Your NeuroGNN system is now enhanced with powerful Gemini AI capabilities. Start by uploading an EEG file and exploring the AI Assistant features!

For more information, visit the [NeuroGNN Documentation](README.md) or check the [API Reference](API_REFERENCE.md).
