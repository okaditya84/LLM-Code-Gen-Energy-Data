# LLM-Based Code Generation for Energy Data Analysis

**Author:** Aditya  
**LLM Used:** Groq API with llama-3.3-70b-versatile  
**Date:** August 2025

## 🎯 Project Overview

This project demonstrates LLM-based code generation capabilities by converting natural language queries into executable pandas code for analyzing the UCI Household Power Consumption dataset. The system uses Groq's llama-3.3-70b-versatile model to generate Python code that performs comprehensive statistical analysis and creates professional visualizations.

## ✅ Tasks Completed

- [x] **Dataset Integration**: Downloaded and preprocessed UCI Household Power Consumption dataset (2M+ records)
- [x] **LLM System**: Implemented Groq API integration with advanced prompt engineering
- [x] **Query Implementation**: Successfully completed all 7 required natural language queries
- [x] **Statistical Analysis**: Added confidence intervals, hypothesis testing, and correlation analysis
- [x] **Visualizations**: Created professional charts using matplotlib, seaborn, and plotly
- [x] **Production Code**: Developed standalone analysis system and interactive Jupyter notebook
- [x] **Documentation**: Comprehensive technical documentation and codebase analysis

## 📊 Dataset

**UCI Household Power Consumption Dataset**
- **Source**: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption)
- **Size**: 2,049,280 records (2006-2010)
- **Frequency**: 1-minute intervals
- **Variables**: Global active/reactive power, voltage, intensity, sub-metering

## 🚀 Key Features

- **Groq LLM Integration**: Fast inference with llama-3.3-70b-versatile
- **Natural Language Queries**: Convert plain English to executable pandas code
- **Statistical Analysis**: Confidence intervals, hypothesis testing, correlation analysis
- **Professional Visualizations**: Publication-quality charts and plots
- **Production Ready**: Standalone scripts and interactive Jupyter notebook

## 📋 Implemented Queries

1. **March 2007 Average Power**: Statistical analysis of monthly consumption
2. **Christmas 2006 Peak Hour**: Time-of-day usage pattern analysis  
3. **Weekday vs Weekend**: Comparative lifestyle impact study
4. **High Consumption Days**: Identification of days >5 kWh
5. **January 2007 Trend**: Weekly energy usage visualization
6. **February 2007 Voltage**: Daily voltage stability analysis
7. **Power-Submetering Correlation**: Appliance usage correlation study

## 🛠️ Installation & Usage

### Prerequisites
- Python 3.11+
- Groq API key (free from [console.groq.com](https://console.groq.com))

### Setup
1. Clone repository and navigate to project folder
2. Create virtual environment: `python -m venv .venv`
3. Activate environment: `.venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Set API key: Create `.env` file with `GROQ_API_KEY=your_key_here`

### Run Analysis
- **Complete Analysis**: `python complete_analysis.py`
- **Interactive Notebook**: `jupyter notebook llm_queries.ipynb`
- **Download Dataset**: `python download_dataset_v2.py`

## 📁 Project Structure

```
LLM Code Gen for Energy Data/
├── data/                                   # Dataset storage
├── download_dataset_v2.py                 # Dataset downloader
├── llm_energy_analyzer.py                 # Core LLM integration system
├── complete_analysis.py                   # Standalone analysis implementation
├── llm_queries.ipynb                      # Interactive Jupyter notebook
├── requirements.txt                       # Python dependencies
├── .env.example                           # API configuration template
├── TECHNICAL_DOCUMENTATION.txt            # Comprehensive project documentation
└── README.md                              # Project overview
```

## 🎯 Key Results Summary

- **100% Query Success Rate**: All 7 natural language queries successfully implemented
- **Statistical Rigor**: 95% confidence intervals and hypothesis testing throughout
- **Large-Scale Processing**: Efficiently handles 2M+ records
- **Professional Visualizations**: Publication-quality charts and interactive plots
- **Production Ready**: Clean, documented, executable code for all components

## 🏆 Technical Achievements

- **Advanced LLM Integration**: Sophisticated prompt engineering for pandas code generation
- **Real Dataset Analysis**: Complete preprocessing and analysis of UCI energy dataset
- **Comprehensive Statistics**: Professional-grade statistical analysis with proper methodology
- **Clean Architecture**: Well-structured, maintainable codebase with proper documentation
- **Interactive Workflow**: Full Jupyter notebook with step-by-step analysis
