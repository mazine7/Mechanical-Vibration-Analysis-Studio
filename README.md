# Mechanical Vibration Analysis Studio

An interactive Python application for simulating and analyzing mechanical vibrations in a Single-Degree-of-Freedom (SDOF) mass-spring-damper system.

## Governing Equation

m x'' + c x' + k x = F(t)

## Features

- Free and forced vibration simulation
- Numerical integration using SciPy
- Calculation of natural frequency and damping ratio
- System damping classification
- Displacement, velocity, and acceleration plots
- Frequency response analysis
- Automated PDF engineering reports

## Technologies

- Python
- Streamlit
- NumPy
- SciPy
- Matplotlib
- ReportLab

## Installation

1. Clone the repository:

   ```bash
   git clone YOUR_GITHUB_REPOSITORY_URL
   ```

2. Navigate to the project folder:

   ```bash
   cd Mechanical_Vibration_Analysis
   ```

3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:

   ```bash
   streamlit run app.py
   ```

## Project Status

Currently under development. Future improvements include model validation and more advanced vibration analysis.

## Author

Mechanical Engineering Student