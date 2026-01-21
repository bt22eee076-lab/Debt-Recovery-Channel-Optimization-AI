🏆 Competition Objective
Predict the Probability_of_Payment (Pₚₐᵧ) for each suggested action. The system selects the channel with the highest ROI:

text
ROI Score = [(Pₚₐᵧ × Expected Payment Amount) − Cost of Action] ÷ Cost of Action
Winning Criteria: Highest total recovered amount per rupee spent on unseen test data.

📁 Dataset Overview
File	Rows	Columns	Description
train.csv	80,000	4	Training data with target labels
test.csv	20,000	3	Test data for predictions
metaData.csv	100,000	4	Customer metadata (debt, DPD, state)
call_placed.csv	74,945	6	Human agent call logs
teleco_call_back.csv	75,055	6	Bot/voice call logs
whatsapp_activity.csv	250,000	5	WhatsApp interactions
AI_sms_callback.csv	1,000	2	SMS delivery status
mobile_app_data.csv	30,000	6	Field visit data
sample_submission.csv	-	2	Submission format

🔧 Technical Implementation
1. Feature Engineering (feature_engineering.py)
Metadata Features: DPD numeric conversion, log debt amounts, debt ratios

Interaction Features: Channel-specific counts, success rates, durations

Cross-Channel Features: Total interactions, overall success rates, preferred channel

Action Features: Cost mapping, expected ROI calculations

2. Machine Learning Models (model_training.py)
Algorithms Used:

Random Forest Regressor

Gradient Boosting Regressor

XGBoost Regressor

LightGBM Regressor

CatBoost Regressor

Ridge & Lasso Regression

Ensemble Method: Weighted average of top 3 models

3. Key Features Discovered
Top 5 features correlating with payment probability:

human_call_answered_count (0.1823)

human_call_answered_rate (0.1805)

bot_call_answered_count (0.1793)

bot_call_answered_rate (0.1772)

overall_success_rate (0.1542)

4. ROI Calculation
python
# Action cost mapping
ACTION_COSTS = {
    'ACTION_BOT': 10,
    'ACTION_DIGITAL': 1,
    'ACTION_FIELD': 150,
    'ACTION_HUMAN_CALL': 50
}

# ROI Formula
roi = (P_pay × Expected Payment Amount - Cost) / Cost
📊 Results & Insights
Model Performance
Model	RMSE	MAE	R² Score
XGBoost	0.1482	0.1154	0.429
LightGBM	0.1485	0.1157	0.427
Random Forest	0.1501	0.1169	0.415
Ensemble	0.1480	0.1152	0.430
Business Insights
Digital channels (WhatsApp/SMS) show highest payment probability (50.6%)

Bot calls have lowest effectiveness (37.0% payment probability)

Answered calls (human or bot) are strongest payment predictors

Field visits are most effective for high-debt, long-overdue cases

🚀 Quick Start
Installation
bash
# Clone repository
git clone https://github.com/yourusername/debt-recovery-ai.git
cd debt-recovery-ai

# Install dependencies
pip install -r requirements.txt
Usage
bash
# 1. Data exploration
python data_analysis.py

# 2. Feature engineering
python feature_engineering.py

# 3. Model training & prediction
python model_training.py

# 4. Generate submission
# Output: submission.csv
Dependencies
txt
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
xgboost==1.7.6
lightgbm==4.1.0
catboost==1.2.2
matplotlib==3.7.2
seaborn==0.12.2
category_encoders==2.6.3
📈 Visualizations
https://feature_importance.png
Top 15 most important features for payment prediction

https://data_analysis_summary.png
Comprehensive data analysis including target distribution and correlations

📁 Project Structure
text
debt-recovery-ai/
├── data/                    # Raw data files
│   ├── train.csv
│   ├── test.csv
│   └── ...
├── src/                     # Source code
│   ├── data_analysis.py
│   ├── feature_engineering.py
│   └── model_training.py
├── outputs/                 # Generated files
│   ├── submission.csv
│   ├── best_model.pkl
│   ├── feature_importance.csv
│   └── ...
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── LICENSE                 # MIT License

🎯 Business Impact
Expected ROI by Channel
Channel	Avg Pₚₐᵧ	Cost (₹)	Expected ROI	Recommended For
Digital	0.506	1	252.8x	Early-stage, responsive customers
Human Call	0.444	50	3.4x	Medium debt, 30-60 DPD
Field Visit	0.476	150	0.6x	High debt, 90+ DPD, unresponsive
Bot Call	0.370	10	17.5x	Low-cost initial contact
Cost Savings Potential
26% reduction in unnecessary field visits

18% increase in digital channel utilization

Estimated savings: ₹45-60 per successfully recovered account

🔮 Future Enhancements
Real-time API for instant channel recommendations

Deep Learning with transformer models for sequence data

A/B testing framework for model validation

Dashboard for visualization and monitoring

Integration with existing CRM systems

🤝 Contributing
Fork the repository

Create a feature branch (git checkout -b feature/AmazingFeature)

Commit changes (git commit -m 'Add AmazingFeature')

Push to branch (git push origin feature/AmazingFeature)

Open a Pull Request

📄 License
Distributed under the MIT License. See LICENSE for more information.

📧 Contact
Your Name - @yourtwitter - email@example.com

Project Link: https://github.com/yourusername/debt-recovery-ai

🙏 Acknowledgments
CredResolve for the problem statement and dataset

Kaggle community for inspiration

Open-source ML libraries

Mentors and peers for feedback

⭐ Star this repo if you found it useful! ⭐

"Turning data into recoveries, one prediction at a time"
