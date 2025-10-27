#!/usr/bin/env python3
"""
Gemini AI Setup Script for NeuroGNN
This script helps you set up the Gemini API key for the NeuroGNN AI features.
"""

import os
import sys

def setup_gemini_api():
    """Interactive setup for Gemini API key."""
    print("🧠 NeuroGNN Gemini AI Setup")
    print("=" * 50)
    
    # Check if API key is already set
    existing_key = os.getenv('GEMINI_API_KEY')
    if existing_key:
        print(f"✅ GEMINI_API_KEY is already set: {existing_key[:10]}...")
        choice = input("Do you want to update it? (y/n): ").lower().strip()
        if choice != 'y':
            print("Keeping existing API key.")
            return True
    
    print("\n📋 To get your Gemini API key:")
    print("1. Visit: https://makersuite.google.com/app/apikey")
    print("2. Sign in with your Google account")
    print("3. Click 'Create API Key'")
    print("4. Copy the generated API key")
    
    print("\n🔑 Enter your Gemini API key:")
    api_key = input("API Key: ").strip()
    
    if not api_key:
        print("❌ No API key provided. Exiting.")
        return False
    
    # Validate API key format (basic check)
    if not api_key.startswith('AI') or len(api_key) < 20:
        print("⚠️  Warning: API key format doesn't look correct.")
        print("   Gemini API keys typically start with 'AI' and are longer.")
        choice = input("Continue anyway? (y/n): ").lower().strip()
        if choice != 'y':
            return False
    
    # Set environment variable for current session
    os.environ['GEMINI_API_KEY'] = api_key
    
    # Create .env file for persistence
    env_content = f"GEMINI_API_KEY={api_key}\n"
    
    try:
        with open('.env', 'w') as f:
            f.write(env_content)
        print("✅ API key saved to .env file")
    except Exception as e:
        print(f"⚠️  Could not save to .env file: {e}")
        print("   You'll need to set the environment variable manually each time.")
    
    # Test the API key
    print("\n🧪 Testing API key...")
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        
        # Try to list models (this will fail if API key is invalid)
        models = list(genai.list_models())
        print("✅ API key is valid!")
        print(f"   Available models: {len(models)} found")
        
        return True
        
    except Exception as e:
        print(f"❌ API key test failed: {e}")
        print("   Please check your API key and try again.")
        return False

def show_usage_instructions():
    """Show instructions for using the AI features."""
    print("\n🎯 How to Use Gemini AI Features:")
    print("=" * 50)
    print("1. Start the application: python web_app.py")
    print("2. Open your browser to: http://localhost:5000")
    print("3. Navigate to the 'AI Assistant' section")
    print("4. Explore the 5 AI-powered tabs:")
    print("   • AI Chat - Interactive conversation with EEG specialist")
    print("   • Smart Insights - AI-powered pattern analysis")
    print("   • Clinical Reports - AI-generated medical reports")
    print("   • Trend Analysis - Historical data analysis")
    print("   • Treatment AI - AI-powered treatment recommendations")
    print("\n💡 Pro Tips:")
    print("• Upload an EEG file first to get the most out of AI features")
    print("• The AI assistant can answer questions about EEG patterns")
    print("• Generate comprehensive clinical reports with patient context")
    print("• Analyze trends across multiple EEG recordings")

def main():
    """Main setup function."""
    print("Welcome to NeuroGNN Gemini AI Setup!")
    print("This will help you configure the AI features for your seizure detection system.\n")
    
    # Check if required packages are installed
    try:
        import google.generativeai
        print("✅ Google Generative AI package is installed")
    except ImportError:
        print("❌ Google Generative AI package not found")
        print("   Please run: pip install -r requirements_gemini.txt")
        return
    
    # Setup API key
    if setup_gemini_api():
        show_usage_instructions()
        print("\n🚀 Setup complete! You can now use all AI features.")
    else:
        print("\n❌ Setup incomplete. Please try again.")
        print("   Make sure you have a valid Gemini API key.")

if __name__ == "__main__":
    main()
