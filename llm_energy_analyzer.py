#!/usr/bin/env python3
"""
LLM-based Code Generation for Energy Data Analysis
Using Groq API for generating pandas code from natural language queries
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv
import re
import warnings
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

class EnergyDataLLMAnalyzer:
    """LLM-based analyzer for energy consumption data"""
    
    def __init__(self, api_key=None):
        """Initialize the analyzer with Groq API"""
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            print("⚠️  No GROQ API key found. Will use predefined code templates.")
            self.client = None
        else:
            self.client = Groq(api_key=self.api_key)
        
        self.df = None
        self.load_data()
        
    def load_data(self):
        """Load and preprocess the energy dataset"""
        data_path = Path("data/household_power_consumption.txt")
        
        if not data_path.exists():
            print("Dataset not found. Please run download_dataset_v2.py first.")
            return
        
        print("Loading energy consumption dataset...")
        
        # Load with improved parsing
        self.df = pd.read_csv(data_path,
                             sep=';',
                             na_values=['?'],
                             low_memory=False)
        
        # Combine Date and Time columns
        self.df['datetime'] = pd.to_datetime(self.df['Date'] + ' ' + self.df['Time'], 
                                           format='%d/%m/%Y %H:%M:%S')
        
        # Drop original Date and Time columns
        self.df = self.df.drop(['Date', 'Time'], axis=1)
        
        # Clean the data
        self.df = self.df.dropna()
        self.df['Global_active_power'] = self.df['Global_active_power'].astype(float)
        self.df = self.df.set_index('datetime')
        
        print(f"✓ Dataset loaded: {self.df.shape[0]} records from {self.df.index.min()} to {self.df.index.max()}")
    
    def generate_code_with_llm(self, query, context=""):
        """Generate pandas code using Groq LLM"""
        if not self.client:
            return self._get_predefined_code(query)
        
        system_prompt = """You are an expert data scientist specializing in pandas and energy data analysis. 
        
        Dataset context:
        - Dataset: UCI Household Power Consumption 
        - Index: datetime (pandas DatetimeIndex)
        - Columns: Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_1, Sub_metering_2, Sub_metering_3
        - Time range: 2006-12-16 to 2010-11-26
        - Frequency: 1-minute intervals
        - df is already loaded and preprocessed
        
        Generate ONLY executable pandas/matplotlib code. Do not include explanations or markdown.
        Use df as the dataframe variable name.
        For plotting, use matplotlib.pyplot as plt and seaborn as sns.
        Make sure all code is syntactically correct and executable.
        Return only the code block without any additional text."""
        
        user_prompt = f"""
        {context}
        
        Query: {query}
        
        Generate pandas code to answer this query. The dataframe 'df' is already loaded with datetime index.
        """
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",  # or "llama2-70b-4096"
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            
            code = response.choices[0].message.content.strip()
            
            # Clean up the code (remove markdown if present)
            if "```python" in code:
                code = code.split("```python")[1].split("```")[0].strip()
            elif "```" in code:
                code = code.split("```")[1].strip()
            
            return code
            
        except Exception as e:
            print(f"Error with LLM API: {e}")
            return self._get_predefined_code(query)
    
    def _get_predefined_code(self, query):
        """Fallback predefined code templates"""
        templates = {
            "average active power consumption march 2007": """
# Average active power consumption in March 2007
march_2007 = df[(df.index.year == 2007) & (df.index.month == 3)]
average_power = march_2007['Global_active_power'].mean()
print(f"Average active power consumption in March 2007: {average_power:.3f} kW")
""",
            
            "highest power usage christmas 2006": """
# Hour with highest power usage on Christmas 2006
christmas_2006 = df[df.index.date == pd.Timestamp('2006-12-25').date()]
hourly_usage = christmas_2006.groupby(christmas_2006.index.hour)['Global_active_power'].mean()
peak_hour = hourly_usage.idxmax()
peak_power = hourly_usage.max()
print(f"Hour with highest power usage on Christmas 2006: {peak_hour}:00 ({peak_power:.3f} kW)")
""",
            
            "weekdays vs weekends energy usage": """
# Compare energy usage on weekdays vs weekends
df['day_of_week'] = df.index.day_of_week
df['is_weekend'] = df['day_of_week'].isin([5, 6])  # Saturday and Sunday

weekday_power = df[~df['is_weekend']]['Global_active_power'].mean()
weekend_power = df[df['is_weekend']]['Global_active_power'].mean()

print(f"Average power consumption:")
print(f"Weekdays: {weekday_power:.3f} kW")
print(f"Weekends: {weekend_power:.3f} kW")
print(f"Difference: {abs(weekday_power - weekend_power):.3f} kW")

# Statistical test
from scipy import stats
weekday_sample = df[~df['is_weekend']]['Global_active_power'].sample(10000)
weekend_sample = df[df['is_weekend']]['Global_active_power'].sample(10000)
t_stat, p_value = stats.ttest_ind(weekday_sample, weekend_sample)
print(f"T-test p-value: {p_value:.6f}")
""",
            
            "days energy consumption exceeded 5 kwh": """
# Find days where energy consumption exceeded 5 kWh
daily_consumption = df.resample('D')['Global_active_power'].sum() / 60  # Convert to kWh
high_consumption_days = daily_consumption[daily_consumption > 5]
print(f"Days with energy consumption > 5 kWh: {len(high_consumption_days)}")
print("\\nTop 10 highest consumption days:")
print(high_consumption_days.sort_values(ascending=False).head(10))
""",
            
            "energy usage trend first week january 2007": """
# Plot energy usage trend for first week of January 2007
start_date = pd.Timestamp('2007-01-01')
end_date = start_date + pd.Timedelta(days=7)
jan_week = df[(df.index >= start_date) & (df.index < end_date)]

plt.figure(figsize=(15, 8))
plt.plot(jan_week.index, jan_week['Global_active_power'], linewidth=1)
plt.title('Energy Usage Trend - First Week of January 2007')
plt.xlabel('Date')
plt.ylabel('Global Active Power (kW)')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Daily averages
daily_avg = jan_week.resample('D')['Global_active_power'].mean()
print("Daily average power consumption:")
for date, power in daily_avg.items():
    print(f"{date.strftime('%Y-%m-%d')}: {power:.3f} kW")
""",
            
            "average voltage first week february 2007": """
# Average voltage for each day of first week of February 2007
start_date = pd.Timestamp('2007-02-01')
end_date = start_date + pd.Timedelta(days=7)
feb_week = df[(df.index >= start_date) & (df.index < end_date)]

daily_voltage = feb_week.resample('D')['Voltage'].mean()
print("Average voltage for each day (first week of February 2007):")
for date, voltage in daily_voltage.items():
    day_name = date.strftime('%A')
    print(f"{date.strftime('%Y-%m-%d')} ({day_name}): {voltage:.2f} V")
    
# Voltage statistics
print(f"\\nVoltage statistics for the week:")
print(f"Min: {feb_week['Voltage'].min():.2f} V")
print(f"Max: {feb_week['Voltage'].max():.2f} V")
print(f"Std: {feb_week['Voltage'].std():.2f} V")
""",
            
            "correlation global active power sub-metering": """
# Correlation between global active power and sub-metering values
correlation_matrix = df[['Global_active_power', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']].corr()

print("Correlation matrix:")
print(correlation_matrix)

# Plot correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, fmt='.3f')
plt.title('Correlation between Global Active Power and Sub-metering')
plt.tight_layout()
plt.show()

# Individual correlations
for col in ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']:
    corr = df['Global_active_power'].corr(df[col])
    print(f"Correlation between Global_active_power and {col}: {corr:.3f}")
"""
        }
        
        # Simple keyword matching for predefined templates
        query_lower = query.lower()
        for key, code in templates.items():
            if all(word in query_lower for word in key.split()):
                return code.strip()
        
        return "# No matching template found. Please provide a more specific query."
    
    def execute_query(self, query, use_llm=True):
        """Execute a natural language query and return results"""
        print(f"\n🔍 Query: {query}")
        print("=" * 80)
        
        # Generate code
        if use_llm and self.client:
            print("🤖 Generating code with LLM...")
            code = self.generate_code_with_llm(query)
        else:
            print("📋 Using predefined template...")
            code = self._get_predefined_code(query)
        
        print(f"\n📝 Generated Code:")
        print("-" * 40)
        print(code)
        print("-" * 40)
        
        # Execute code
        try:
            print("\n🚀 Execution Results:")
            print("-" * 40)
            
            # Create execution environment
            exec_globals = {
                'df': self.df,
                'pd': pd,
                'np': np,
                'plt': plt,
                'sns': sns,
                'px': px,
                'go': go,
                'stats': __import__('scipy.stats', fromlist=['stats']).stats
            }
            
            exec(code, exec_globals)
            print("-" * 40)
            
        except Exception as e:
            print(f"❌ Execution Error: {e}")
            print("-" * 40)
        
        return code

def main():
    """Main function to run all required queries"""
    
    # Initialize analyzer
    analyzer = EnergyDataLLMAnalyzer()
    
    if analyzer.df is None:
        print("❌ Failed to load dataset. Exiting.")
        return
    
    # Required queries from the exercise
    queries = [
        "What was the average active power consumption in March 2007?",
        "What hour of the day had the highest power usage on Christmas 2006?",
        "Compare energy usage (Global_active_power) on weekdays vs weekends.",
        "Find days where energy consumption exceeded 5 kWh.",
        "Plot the energy usage trend for the first week of January 2007.",
        "Find the average voltage for each day of the first week of February 2007.",
        "What is the correlation between global active power and sub-metering values?"
    ]
    
    print("🔋 LLM-Based Energy Data Analysis")
    print("=" * 80)
    print(f"Dataset: {analyzer.df.shape[0]} records")
    print(f"Date range: {analyzer.df.index.min()} to {analyzer.df.index.max()}")
    print("=" * 80)
    
    # Execute all queries
    results = {}
    for i, query in enumerate(queries, 1):
        print(f"\n\n📊 QUERY {i}/7")
        code = analyzer.execute_query(query, use_llm=True)
        results[f"query_{i}"] = {"query": query, "code": code}
    
    print("\n\n✅ All queries completed!")
    print("📈 Visualizations should be displayed above.")
    
    return results

if __name__ == "__main__":
    results = main()
