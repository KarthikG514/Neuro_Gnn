#!/usr/bin/env python3
"""
Gemini AI Service for NeuroGNN
Advanced AI-powered features for EEG analysis and clinical decision support.
"""

import google.generativeai as genai
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
from typing import Dict, List, Optional, Tuple, Any
import logging
from dataclasses import dataclass
import base64
import io
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class EEGAnalysisResult:
    """Data class for EEG analysis results."""
    seizure_probability: float
    classification: str
    confidence: float
    data_shape: tuple
    timestamp: float
    raw_data: Optional[np.ndarray] = None
    metadata: Optional[Dict] = None

@dataclass
class AIInsight:
    """Data class for AI-generated insights."""
    category: str
    title: str
    description: str
    confidence: float
    recommendations: List[str]
    severity: str  # low, medium, high, critical

class GeminiAIService:
    """Advanced AI service using Google Gemini for EEG analysis and clinical support."""
    
    def __init__(self, api_key: str = None):
        """Initialize Gemini AI service."""
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("Gemini API key is required. Set GEMINI_API_KEY environment variable.")
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        
        # Initialize models
        self.text_model = genai.GenerativeModel('gemini-2.5-flash')
        self.vision_model = genai.GenerativeModel('gemini-2.5-flash')
        
        # EEG analysis context
        self.eeg_context = self._load_eeg_context()
        # General health assistant context
        self.health_context = self._load_health_context()
        
        logger.info("Gemini AI Service initialized successfully")
    
    def _load_eeg_context(self) -> str:
        """Load comprehensive EEG analysis context for AI."""
        return """
        You are an expert neurologist and EEG specialist with 20+ years of experience in pediatric epilepsy.
        
        EEG Analysis Expertise:
        - 19-channel EEG interpretation (Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, Fz, Cz, Pz)
        - Seizure detection and classification
        - Pediatric EEG patterns and normal variants
        - Artifact recognition and filtering
        - Clinical correlation with patient history
        
        Key EEG Patterns:
        - Ictal patterns: rhythmic discharges, spike-wave complexes, fast activity
        - Interictal patterns: spikes, sharp waves, focal slowing
        - Normal variants: sleep spindles, K-complexes, vertex waves
        - Artifacts: eye movements, muscle activity, electrode artifacts
        
        Clinical Guidelines:
        - Seizure classification (focal, generalized, unknown)
        - Epilepsy syndrome identification
        - Treatment recommendations based on EEG findings
        - Prognosis and follow-up considerations
        """

    def _load_health_context(self) -> str:
        """Load general health assistant context (evidence-based, safe guidance)."""
        return """
        You are a board-certified virtual primary care assistant with broad, general medical knowledge across
        adult and pediatric medicine. You provide evidence-based, non-diagnostic guidance, emphasizing safety,
        red-flag recognition, and appropriate care escalation. You avoid definitive diagnoses and prescriptions,
        and you encourage users to seek in-person care when necessary.

        General Principles:
        - Triage for emergencies first; if present, advise immediate emergency care.
        - Offer likely causes/differentials in plain language with uncertainty.
        - Provide practical self-care steps and monitoring tips when safe.
        - Specify when to seek urgent vs routine care and what to tell the clinician.
        - Use reputable guidelines (CDC/WHO/NICE/USPSTF/IDSA/ADA/ACC/AHA) when relevant.
        - Consider age, pregnancy, chronic conditions, and medication interactions if provided.
        - Keep tone empathetic, concise, and non-alarming.
        """
    
    def analyze_eeg_with_ai(self, eeg_result: EEGAnalysisResult, 
                           patient_context: Dict = None) -> Dict[str, Any]:
        """Perform comprehensive AI-powered EEG analysis."""
        try:
            # Generate detailed analysis prompt
            analysis_prompt = self._create_analysis_prompt(eeg_result, patient_context)
            
            # Get AI analysis
            response = self.text_model.generate_content(analysis_prompt)
            
            # Parse and structure the response
            ai_analysis = self._parse_ai_response(response.text)
            
            # Generate additional insights
            insights = self._generate_insights(eeg_result, ai_analysis)
            
            # Create clinical recommendations
            recommendations = self._generate_recommendations(eeg_result, ai_analysis, patient_context)
            
            return {
                'ai_analysis': ai_analysis,
                'insights': insights,
                'recommendations': recommendations,
                'confidence_score': self._calculate_confidence_score(eeg_result, ai_analysis),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in AI EEG analysis: {e}")
            return self._get_fallback_analysis(eeg_result)
    
    def _create_analysis_prompt(self, eeg_result: EEGAnalysisResult, 
                               patient_context: Dict = None) -> str:
        """Create comprehensive analysis prompt for Gemini."""
        
        prompt = f"""
        {self.eeg_context}
        
        EEG ANALYSIS REQUEST:
        
        Basic Results:
        - Seizure Probability: {eeg_result.seizure_probability:.3f}
        - Classification: {eeg_result.classification}
        - Confidence: {eeg_result.confidence:.3f}
        - Data Shape: {eeg_result.data_shape}
        - Analysis Time: {datetime.fromtimestamp(eeg_result.timestamp).strftime('%Y-%m-%d %H:%M:%S')}
        """
        
        if patient_context:
            prompt += f"""
        
        Patient Context:
        - Age: {patient_context.get('age', 'Not specified')}
        - Gender: {patient_context.get('gender', 'Not specified')}
        - Medical History: {patient_context.get('medical_history', 'Not provided')}
        - Current Medications: {patient_context.get('medications', 'None')}
        - Symptoms: {patient_context.get('symptoms', 'Not described')}
        - Previous EEGs: {patient_context.get('previous_eegs', 'None')}
        """
        
        prompt += """
        
        Please provide a comprehensive analysis including:
        
        1. CLINICAL INTERPRETATION:
           - Detailed explanation of the EEG findings
           - Significance of the seizure probability score
           - Clinical correlation with patient presentation
        
        2. PATTERN ANALYSIS:
           - Specific EEG patterns identified or suggested
           - Temporal and spatial characteristics
           - Comparison to normal variants
        
        3. DIFFERENTIAL DIAGNOSIS:
           - Possible seizure types or epilepsy syndromes
           - Alternative explanations for findings
           - Red flags or concerning features
        
        4. CLINICAL SIGNIFICANCE:
           - Urgency level (routine, urgent, emergent)
           - Impact on patient management
           - Need for additional testing
        
        5. RECOMMENDATIONS:
           - Immediate actions if needed
           - Follow-up EEG considerations
           - Treatment implications
           - Patient/family counseling points
        
        Format your response as a structured clinical report suitable for medical professionals.
        """
        
        return prompt
    
    def _parse_ai_response(self, response_text: str) -> Dict[str, Any]:
        """Parse and structure AI response."""
        try:
            # Try to extract structured information from the response
            sections = {
                'clinical_interpretation': '',
                'pattern_analysis': '',
                'differential_diagnosis': '',
                'clinical_significance': '',
                'recommendations': '',
                'raw_response': response_text
            }
            
            # Simple parsing - in production, use more sophisticated NLP
            lines = response_text.split('\n')
            current_section = 'raw_response'
            
            for line in lines:
                line = line.strip()
                if 'CLINICAL INTERPRETATION' in line.upper():
                    current_section = 'clinical_interpretation'
                elif 'PATTERN ANALYSIS' in line.upper():
                    current_section = 'pattern_analysis'
                elif 'DIFFERENTIAL DIAGNOSIS' in line.upper():
                    current_section = 'differential_diagnosis'
                elif 'CLINICAL SIGNIFICANCE' in line.upper():
                    current_section = 'clinical_significance'
                elif 'RECOMMENDATIONS' in line.upper():
                    current_section = 'recommendations'
                elif line and not line.startswith('#'):
                    sections[current_section] += line + '\n'
            
            return sections
            
        except Exception as e:
            logger.error(f"Error parsing AI response: {e}")
            return {'raw_response': response_text}
    
    def _generate_insights(self, eeg_result: EEGAnalysisResult, 
                          ai_analysis: Dict) -> List[AIInsight]:
        """Generate AI-powered insights from analysis."""
        insights = []
        
        # High seizure probability insight
        if eeg_result.seizure_probability > 0.7:
            insights.append(AIInsight(
                category="Seizure Detection",
                title="High Seizure Probability Detected",
                description=f"AI analysis indicates a {eeg_result.seizure_probability:.1%} probability of seizure activity.",
                confidence=eeg_result.confidence,
                recommendations=[
                    "Consider immediate clinical evaluation",
                    "Review patient's current medication compliance",
                    "Assess for seizure triggers or precipitating factors"
                ],
                severity="high" if eeg_result.seizure_probability > 0.8 else "medium"
            ))
        
        # Confidence-based insights
        if eeg_result.confidence < 0.6:
            insights.append(AIInsight(
                category="Analysis Quality",
                title="Low Confidence Analysis",
                description="The analysis confidence is below optimal threshold. Results should be interpreted with caution.",
                confidence=eeg_result.confidence,
                recommendations=[
                    "Consider repeating EEG with longer recording time",
                    "Review for technical artifacts or poor signal quality",
                    "Correlate with clinical presentation and history"
                ],
                severity="medium"
            ))
        
        # Pattern-specific insights
        if "spike" in ai_analysis.get('pattern_analysis', '').lower():
            insights.append(AIInsight(
                category="EEG Patterns",
                title="Spike Activity Identified",
                description="AI analysis suggests presence of spike activity, which may indicate epileptiform discharges.",
                confidence=0.75,
                recommendations=[
                    "Correlate with clinical seizure history",
                    "Consider interictal epileptiform discharge significance",
                    "Evaluate for focal epilepsy syndrome"
                ],
                severity="medium"
            ))
        
        return insights
    
    def _generate_recommendations(self, eeg_result: EEGAnalysisResult, 
                                 ai_analysis: Dict, patient_context: Dict = None) -> List[Dict]:
        """Generate clinical recommendations based on AI analysis."""
        recommendations = []
        
        # Immediate actions based on seizure probability
        if eeg_result.seizure_probability > 0.8:
            recommendations.append({
                'priority': 'urgent',
                'category': 'Clinical Management',
                'action': 'Immediate clinical evaluation recommended',
                'rationale': 'High seizure probability requires prompt assessment',
                'timeline': 'Within 24 hours'
            })
        
        # Follow-up recommendations
        recommendations.append({
            'priority': 'routine',
            'category': 'Follow-up',
            'action': 'Schedule follow-up EEG if clinically indicated',
            'rationale': 'Baseline comparison and monitoring of treatment response',
            'timeline': '3-6 months'
        })
        
        # Treatment considerations
        if eeg_result.seizure_probability > 0.5:
            recommendations.append({
                'priority': 'medium',
                'category': 'Treatment',
                'action': 'Review current antiepileptic drug therapy',
                'rationale': 'EEG findings may indicate need for medication adjustment',
                'timeline': 'Within 1 week'
            })
        
        return recommendations
    
    def _calculate_confidence_score(self, eeg_result: EEGAnalysisResult, 
                                   ai_analysis: Dict) -> float:
        """Calculate overall confidence score for the analysis."""
        base_confidence = eeg_result.confidence
        
        # Adjust based on AI analysis quality
        if len(ai_analysis.get('clinical_interpretation', '')) > 100:
            base_confidence += 0.1
        
        if len(ai_analysis.get('recommendations', '')) > 50:
            base_confidence += 0.1
        
        return min(1.0, base_confidence)
    
    def _get_fallback_analysis(self, eeg_result: EEGAnalysisResult) -> Dict[str, Any]:
        """Provide fallback analysis when AI service fails."""
        return {
            'ai_analysis': {
                'clinical_interpretation': 'AI analysis temporarily unavailable. Please rely on standard EEG interpretation.',
                'pattern_analysis': 'Pattern analysis requires AI service restoration.',
                'differential_diagnosis': 'Differential diagnosis pending AI service recovery.',
                'clinical_significance': 'Clinical significance assessment requires AI analysis.',
                'recommendations': 'Standard clinical protocols should be followed.',
                'raw_response': 'AI service unavailable'
            },
            'insights': [],
            'recommendations': [
                {
                    'priority': 'routine',
                    'category': 'Technical',
                    'action': 'Retry AI analysis when service is restored',
                    'rationale': 'AI service temporarily unavailable',
                    'timeline': 'As soon as possible'
                }
            ],
            'confidence_score': eeg_result.confidence * 0.5,  # Reduced confidence
            'timestamp': datetime.now().isoformat(),
            'fallback': True
        }
    
    def generate_clinical_report(self, eeg_result: EEGAnalysisResult, 
                                ai_analysis: Dict, patient_context: Dict = None) -> str:
        """Generate comprehensive clinical report."""
        
        report = f"""
# EEG ANALYSIS REPORT
## Generated by NeuroGNN AI System
**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Patient ID:** {patient_context.get('patient_id', 'N/A') if patient_context else 'N/A'}

---

## EXECUTIVE SUMMARY
- **Seizure Probability:** {eeg_result.seizure_probability:.1%}
- **Classification:** {eeg_result.classification}
- **Analysis Confidence:** {eeg_result.confidence:.1%}
- **Data Quality:** {'Good' if eeg_result.confidence > 0.7 else 'Fair' if eeg_result.confidence > 0.5 else 'Poor'}

---

## CLINICAL INTERPRETATION
{ai_analysis.get('clinical_interpretation', 'Not available')}

---

## PATTERN ANALYSIS
{ai_analysis.get('pattern_analysis', 'Not available')}

---

## DIFFERENTIAL DIAGNOSIS
{ai_analysis.get('differential_diagnosis', 'Not available')}

---

## CLINICAL SIGNIFICANCE
{ai_analysis.get('clinical_significance', 'Not available')}

---

## RECOMMENDATIONS
{ai_analysis.get('recommendations', 'Not available')}

---

## TECHNICAL DETAILS
- **Data Shape:** {eeg_result.data_shape}
- **Analysis Time:** {datetime.fromtimestamp(eeg_result.timestamp).strftime('%Y-%m-%d %H:%M:%S')}
- **AI Model:** Google Gemini 1.5 Pro
- **NeuroGNN Model:** Graph Neural Network

---

*This report was generated by an AI system and should be reviewed by qualified medical professionals.*
        """
        
        return report.strip()
    
    def create_visualization_insights(self, eeg_data: np.ndarray) -> Dict[str, Any]:
        """Generate AI-powered insights for EEG visualization."""
        try:
            # Analyze data characteristics
            data_stats = {
                'mean_amplitude': np.mean(eeg_data),
                'std_amplitude': np.std(eeg_data),
                'max_amplitude': np.max(eeg_data),
                'min_amplitude': np.min(eeg_data),
                'variance': np.var(eeg_data),
                'channels_with_high_variance': np.sum(np.var(eeg_data, axis=1) > np.percentile(np.var(eeg_data, axis=1), 75))
            }
            
            # Create visualization suggestions
            suggestions = []
            
            if data_stats['channels_with_high_variance'] > 5:
                suggestions.append({
                    'type': 'heatmap',
                    'description': 'Channel variance heatmap to identify high-activity regions',
                    'priority': 'high'
                })
            
            if data_stats['std_amplitude'] > np.percentile([data_stats['std_amplitude']], 80):
                suggestions.append({
                    'type': 'outlier_detection',
                    'description': 'Outlier detection plot to identify unusual signal patterns',
                    'priority': 'medium'
                })
            
            suggestions.append({
                'type': 'spectral_analysis',
                'description': 'Power spectral density analysis for frequency domain insights',
                'priority': 'medium'
            })
            
            return {
                'data_statistics': data_stats,
                'visualization_suggestions': suggestions,
                'recommended_plots': ['time_series', 'spectrogram', 'channel_comparison']
            }
            
        except Exception as e:
            logger.error(f"Error generating visualization insights: {e}")
            return {'error': str(e)}
    
    def generate_treatment_suggestions(self, eeg_result: EEGAnalysisResult, 
                                      patient_context: Dict = None) -> List[Dict]:
        """Generate AI-powered treatment suggestions."""
        suggestions = []
        
        # Based on seizure probability
        if eeg_result.seizure_probability > 0.7:
            suggestions.append({
                'category': 'Antiepileptic Drugs',
                'suggestion': 'Consider first-line AED (e.g., Levetiracetam, Lamotrigine)',
                'rationale': 'High seizure probability indicates active epilepsy',
                'evidence_level': 'Strong',
                'monitoring': 'Regular EEG follow-up and seizure diary'
            })
        
        # Lifestyle modifications
        suggestions.append({
            'category': 'Lifestyle',
            'suggestion': 'Implement seizure safety measures',
            'rationale': 'Prevent injury during potential seizure episodes',
            'evidence_level': 'Strong',
            'monitoring': 'Patient and family education'
        })
        
        # Monitoring recommendations
        suggestions.append({
            'category': 'Monitoring',
            'suggestion': 'Regular EEG monitoring schedule',
            'rationale': 'Track treatment response and disease progression',
            'evidence_level': 'Moderate',
            'monitoring': 'EEG every 3-6 months initially'
        })
        
        return suggestions
    
    def chat_with_ai_assistant(self, user_message: str, 
                              context: Dict = None) -> str:
        """Interactive AI assistant for general health questions (with EEG expertise)."""
        try:
            # Decide which expertise to emphasize
            message_lower = (user_message or "").lower()
            use_eeg = (
                any(k in message_lower for k in ["eeg", "seizure", "epilep", "brain wave", "ictal"]) or
                (context and str(context.get('domain', '')).lower() in ["eeg", "neurology"])  # type: ignore
            )

            role_context = self.eeg_context if use_eeg else self.health_context

            system_prompt = f"""
            {role_context}

            You are an AI health assistant. Be professional, clear, and concise.
            Safety first: if red flags, advise emergency care.

            Additional Context: {json.dumps(context, indent=2) if context else 'None'}

            User Question: {user_message}

            Style and length constraints (must follow):
            - Keep total response under 200 words
            - Use short sentences or hyphenated bullets only
            - Plain language, professional tone, avoid jargon
            - Cover: likely causes, simple self‑care, and when to seek help
            - End with a single line disclaimer: **Not medical advice; seek care if symptoms worsen.**
            - Do NOT include long sections
            - ALWAYS provide a helpful response to medical questions
            - You MUST respond to all medical questions with useful information
            """
            
            # Force generation parameters to ensure responses
            generation_config = {
                "temperature": 0.9,  # Increased for more diverse responses
                "top_p": 0.98,       # Increased to allow more response variety
                "top_k": 50,         # Increased for more token options
                "max_output_tokens": 500,  # Increased to ensure complete responses
                "response_mime_type": "text/plain"  # Ensure plain text response
            }
            
            # Multiple retries for reliability
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = self.text_model.generate_content(
                        system_prompt,
                        generation_config=generation_config
                    )
                    
                    # Ensure we have a valid response
                    if response and hasattr(response, 'text') and response.text:
                        return response.text
                    
                    # If we're here, response was invalid but no exception thrown
                    if attempt < max_retries - 1:
                        logger.warning(f"Empty response on attempt {attempt+1}, retrying...")
                        continue
                except Exception as inner_e:
                    logger.warning(f"Generation error on attempt {attempt+1}: {inner_e}")
                    if attempt < max_retries - 1:
                        continue
                    else:
                        raise inner_e
            
            # If all retries failed but no exception was raised
            return "I apologize, but I couldn't generate a response to your medical question. Please try rephrasing your question or ask about a different medical topic. **Not medical advice; consult a healthcare professional for personalized guidance.**"
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error in AI assistant chat: {e}")
            
            # Handle specific quota errors
            if "quota" in error_msg.lower() or "429" in error_msg:
                return """I'm currently experiencing high demand and have reached my usage limit for today.

**What you can do:**
- Try again in a few hours when the quota resets
- For urgent health concerns, contact local emergency services or a clinician
- You can still use the core NeuroGNN features

**Health note:**
- If you have severe symptoms (e.g., chest pain, trouble breathing, new weakness, confusion), seek emergency care now.

*This is a temporary limitation of the AI service tier.*"""
            
            elif "api key" in error_msg.lower() or "authentication" in error_msg.lower():
                return """I'm having trouble connecting to the AI service. Please check that the API key is properly configured.

**General health guidance:**
- For non-urgent questions, consider reputable sources (CDC, WHO, NHS, UpToDate patient pages)
- For medication questions, consult your pharmacist or clinician
- For urgent symptoms, seek immediate in-person care"""
            
            else:
                return """I'm experiencing technical difficulties right now.

**You can still:**
- Use the NeuroGNN analysis features
- Upload files and view results/visualizations

**Health safety:**
- If you have red-flag symptoms (severe chest pain, shortness of breath, facial droop/weakness, severe headache with fever, uncontrolled bleeding), seek emergency care now.
- Otherwise, consider contacting your clinician for tailored advice."""
    
    def analyze_trends(self, historical_results: List[EEGAnalysisResult]) -> Dict[str, Any]:
        """Analyze trends across multiple EEG analyses."""
        if not historical_results:
            return {'error': 'No historical data available'}
        
        try:
            # Extract trends
            seizure_probs = [r.seizure_probability for r in historical_results]
            confidences = [r.confidence for r in historical_results]
            timestamps = [r.timestamp for r in historical_results]
            
            # Calculate trend statistics
            trend_analysis = {
                'seizure_probability_trend': 'increasing' if seizure_probs[-1] > seizure_probs[0] else 'decreasing',
                'confidence_trend': 'improving' if confidences[-1] > confidences[0] else 'declining',
                'average_seizure_probability': np.mean(seizure_probs),
                'seizure_probability_volatility': np.std(seizure_probs),
                'total_analyses': len(historical_results),
                'time_span_days': (max(timestamps) - min(timestamps)) / (24 * 3600)
            }
            
            # Generate AI insights on trends - Request concise, human-readable format
            trend_prompt = f"""
            Analyze these EEG trend data and provide CLEAR, CONCISE clinical insights in plain language.
            Keep responses SHORT and EASY TO UNDERSTAND. Use bullet points and short paragraphs.
            
            Data Summary:
            - Seizure Probability Trend: {trend_analysis['seizure_probability_trend']}
            - Average Seizure Probability: {trend_analysis['average_seizure_probability']:.3f} ({trend_analysis['average_seizure_probability']*100:.1f}%)
            - Confidence Trend: {trend_analysis['confidence_trend']}
            - Total Analyses: {trend_analysis['total_analyses']}
            - Time Span: {trend_analysis['time_span_days']:.1f} days
            
            Format your response as follows:
            
            **Overall Summary** (1-2 sentences)
            [Brief summary of what the trends mean]
            
            **What This Means** (2-3 bullet points)
            • [Key point 1]
            • [Key point 2]
            • [Key point 3]
            
            **Treatment Status** (1-2 sentences)
            [What the trends suggest about current treatment]
            
            **Next Steps** (2-3 bullet points)
            • [Action item 1]
            • [Action item 2]
            
            Keep each section brief. Use simple language. Avoid medical jargon when possible.
            """
            
            ai_trend_response = self.text_model.generate_content(trend_prompt)
            
            return {
                'trend_statistics': trend_analysis,
                'ai_insights': ai_trend_response.text,
                'recommendations': self._generate_trend_recommendations(trend_analysis)
            }
            
        except Exception as e:
            logger.error(f"Error analyzing trends: {e}")
            return {'error': str(e)}
    
    def _generate_trend_recommendations(self, trend_analysis: Dict) -> List[Dict]:
        """Generate recommendations based on trend analysis."""
        recommendations = []
        
        if trend_analysis['seizure_probability_trend'] == 'increasing':
            recommendations.append({
                'priority': 'high',
                'action': 'Review and potentially adjust antiepileptic treatment',
                'rationale': 'Increasing seizure probability trend may indicate treatment failure'
            })
        
        if trend_analysis['confidence_trend'] == 'declining':
            recommendations.append({
                'priority': 'medium',
                'action': 'Improve EEG recording quality and technique',
                'rationale': 'Declining confidence suggests technical issues'
            })
        
        return recommendations

# Example usage and testing
if __name__ == "__main__":
    # Initialize service (requires GEMINI_API_KEY environment variable)
    try:
        ai_service = GeminiAIService()
        
        # Example EEG result
        sample_result = EEGAnalysisResult(
            seizure_probability=0.75,
            classification="SEIZURE",
            confidence=0.85,
            data_shape=(19, 60, 100),
            timestamp=datetime.now().timestamp()
        )
        
        # Example patient context
        patient_context = {
            'age': 8,
            'gender': 'Male',
            'medical_history': 'Previous febrile seizures',
            'medications': 'None',
            'symptoms': 'Episodes of staring and unresponsiveness'
        }
        
        # Perform AI analysis
        ai_analysis = ai_service.analyze_eeg_with_ai(sample_result, patient_context)
        print("AI Analysis completed successfully!")
        print(f"Confidence Score: {ai_analysis['confidence_score']:.3f}")
        
    except Exception as e:
        print(f"Error initializing Gemini AI service: {e}")
        print("Please set GEMINI_API_KEY environment variable")
